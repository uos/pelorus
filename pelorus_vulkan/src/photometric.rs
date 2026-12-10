//! Brightness normalization of the raw scan intensity on the device. See
//! shaders/photometric.comp.
use crate::buffer::VulkanBuffer;
use crate::compute_session::{ComputeCommandResources, ComputeCommandSession};
use crate::context::VulkanContext;
use crate::map::vk_buffer_handle as handle;
use crate::pipelines::{
    PushConstants, VulkanComputePipelines, build_pipelines, compile_shader,
    create_compute_pipeline, create_shader_module,
};
use crate::shaders;
use crate::stream::{Stream, StreamBackend};
use ash::vk;
use pelorus_core::PointXYZIT;
use std::sync::{Arc, Mutex, OnceLock};

/// Header words of the parameter block, see
/// `pelorus_sync::photometric::device_params`.
const P_WIDTH: usize = 1;
const P_HEIGHT: usize = 2;
const P_HP_LEN: usize = 11;
const P_LP_LEN: usize = 12;
const P_N: usize = 14;
const P_HEADER: usize = 20;

#[derive(Clone, Copy)]
enum Kernel {
    Clear,
    Project,
    Scatter,
    FirVertical,
    FirHorizontal,
    BoxRows,
    BoxColumns,
    Gather,
}

const KERNELS: [&str; 8] = [
    "PM_CLEAR",
    "PM_PROJECT",
    "PM_SCATTER",
    "PM_FIR_V",
    "PM_FIR_H",
    "PM_BOX_ROWS",
    "PM_BOX_COLUMNS",
    "PM_GATHER",
];

/// Buffers in the binding order of shaders/photometric.comp.
struct Buffers {
    points: VulkanBuffer,
    pixel_of: VulkanBuffer,
    winner: VulkanBuffer,
    image: VulkanBuffer,
    high: VulkanBuffer,
    sums: VulkanBuffer,
    counts: VulkanBuffer,
    out: VulkanBuffer,
    params: VulkanBuffer,
}

impl Buffers {
    fn handles(&self) -> [vk::Buffer; 9] {
        [
            handle(&self.points),
            handle(&self.pixel_of),
            handle(&self.winner),
            handle(&self.image),
            handle(&self.high),
            handle(&self.sums),
            handle(&self.counts),
            handle(&self.out),
            handle(&self.params),
        ]
    }
}

struct State {
    context: Arc<VulkanContext>,
    compute: Arc<VulkanComputePipelines>,
    resources: Mutex<ComputeCommandResources>,
    pipelines: Vec<vk::Pipeline>,
    modules: Vec<vk::ShaderModule>,
    buffers: Buffers,
}

impl Drop for State {
    fn drop(&mut self) {
        if !self.context.is_alive() {
            return;
        }
        unsafe {
            let device = &self.context.device;
            for pipeline in self.pipelines.drain(..) {
                device.destroy_pipeline(pipeline, None);
            }
            for module in self.modules.drain(..) {
                device.destroy_shader_module(module, None);
            }
        }
    }
}

static STATE: OnceLock<Mutex<Option<State>>> = OnceLock::new();

/// Replaces `buffer` by a larger one when it holds fewer than `n` elements.
fn grow(
    buffer: &mut VulkanBuffer,
    stream: &Stream,
    n: usize,
    make: fn(&Stream, usize, usize) -> VulkanBuffer,
) {
    if buffer.capacity() < n.max(1) {
        *buffer = make(stream, buffer.element_size, n.max(1).next_power_of_two());
    }
}

impl State {
    fn new(stream: &Stream, context: &Arc<VulkanContext>) -> Self {
        let compute = build_pipelines(Arc::clone(context));
        let source = shaders::source_with_common(shaders::PHOTOMETRIC);
        let mut compiler = shaderc::Compiler::new().expect("failed creating shaderc compiler");
        let mut pipelines = Vec::new();
        let mut modules = Vec::new();
        for name in KERNELS {
            let spirv = compile_shader(&mut compiler, &source, name, &[(name, None)]);
            let module = create_shader_module(&context.device, &spirv);
            pipelines.push(create_compute_pipeline(
                &context.device,
                compute.pipeline_layout,
                module,
            ));
            modules.push(module);
        }
        let device = |element| VulkanBuffer::new(stream, element, 1);
        let buffers = Buffers {
            points: VulkanBuffer::new_host_visible(stream, size_of::<PointXYZIT>(), 1),
            pixel_of: device(4),
            winner: device(4),
            image: device(4),
            high: device(4),
            sums: device(4),
            counts: device(4),
            out: VulkanBuffer::new_host_readback(stream, 4, 1),
            params: VulkanBuffer::new_host_visible(stream, 4, 1),
        };
        let resources = Mutex::new(ComputeCommandResources::new(context, &compute));
        Self {
            context: Arc::clone(context),
            compute,
            resources,
            pipelines,
            modules,
            buffers,
        }
    }

    fn reserve(&mut self, stream: &Stream, points: usize, pixels: usize, params: usize) {
        let b = &mut self.buffers;
        grow(
            &mut b.points,
            stream,
            points,
            VulkanBuffer::new_host_visible,
        );
        grow(&mut b.pixel_of, stream, points, VulkanBuffer::new);
        grow(&mut b.out, stream, points, VulkanBuffer::new_host_readback);
        for buffer in [
            &mut b.winner,
            &mut b.image,
            &mut b.high,
            &mut b.sums,
            &mut b.counts,
        ] {
            grow(buffer, stream, pixels, VulkanBuffer::new);
        }
        grow(
            &mut b.params,
            stream,
            params,
            VulkanBuffer::new_host_visible,
        );
    }
}

/// Normalizes the intensity image of `points` on the device and writes one
/// intensity per point to `intensities`, -1 for points without a pixel.
/// `params` is the word block of `pelorus_sync::photometric::device_params`
/// for `points.len()` points. Returns false without a Vulkan device or when
/// the block does not fit.
pub fn photometric_normalize_vulkan(
    stream: &Stream,
    points: &[PointXYZIT],
    params: &[u32],
    intensities: &mut [f32],
) -> bool {
    assert_eq!(points.len(), intensities.len(), "one intensity per point");
    let StreamBackend::Vulkan(context) = &stream.backend else {
        return false;
    };
    if params.len() < P_HEADER || params[P_N] as usize != points.len() {
        return false;
    }
    if points.is_empty() {
        return true;
    }
    let (width, height) = (params[P_WIDTH], params[P_HEIGHT]);
    let pixels = width * height;
    let n = points.len() as u32;

    let mut guard = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .expect("vulkan photometric mutex poisoned");
    let state = guard.get_or_insert_with(|| State::new(stream, context));
    state.reserve(stream, points.len(), pixels as usize, params.len());
    state.buffers.points.upload(stream, points);
    state.buffers.params.upload(stream, params);

    let fir = params[P_HP_LEN] > 0 && params[P_LP_LEN] > 0;
    let mut kernels = vec![
        (Kernel::Clear, pixels),
        (Kernel::Project, n),
        (Kernel::Scatter, n),
    ];
    if fir {
        kernels.push((Kernel::FirVertical, pixels));
        kernels.push((Kernel::FirHorizontal, pixels));
    }
    kernels.extend([
        // One workgroup of 256 invocations per row.
        (Kernel::BoxRows, height * 256),
        (Kernel::BoxColumns, width),
        (Kernel::Gather, n),
    ]);

    let bindings = state.buffers.handles();
    let mut session = ComputeCommandSession::begin(&state.context, &state.resources, bindings[1]);
    for (i, &(kernel, work)) in kernels.iter().enumerate() {
        if i > 0 {
            session.barrier();
        }
        let constants = PushConstants {
            n: work,
            ..Default::default()
        };
        session.dispatch(
            &state.compute,
            state.pipelines[kernel as usize],
            &bindings,
            &constants,
            work,
        );
    }
    session.shader_to_readback_barrier();
    session.submit();

    state.buffers.out.n = points.len();
    state.buffers.out.download_into(stream, intensities);
    true
}
