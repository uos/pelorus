//! Brightness normalization of the raw scan intensity on the device. See
//! shaders/photometric.metal.
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLLibrary, MTLMathMode,
};
use pelorus_core::PointXYZIT;
use std::sync::{Mutex, OnceLock};

use crate::buffer::MetalBuffer;
use crate::pipeline::{grid1d, group1d};
use crate::shaders;
use crate::stream::Stream;

/// Header words of the parameter block, see
/// `pelorus_sync::photometric::device_params`.
const P_WIDTH: usize = 1;
const P_HEIGHT: usize = 2;
const P_HP_LEN: usize = 11;
const P_LP_LEN: usize = 12;
const P_N: usize = 14;
const P_HEADER: usize = 20;
/// Binding of the element count of a dispatch.
const COUNT_INDEX: usize = 9;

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
    "pm_clear",
    "pm_project",
    "pm_scatter",
    "pm_fir_vertical",
    "pm_fir_horizontal",
    "pm_box_rows",
    "pm_box_columns",
    "pm_gather",
];

type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

struct State {
    pipelines: Vec<Pipeline>,
    /// Buffers in the binding order of shaders/photometric.metal.
    buffers: [MetalBuffer; 9],
}

// Metal pipeline states are thread safe and the buffers change only under the
// state mutex.
unsafe impl Send for State {}

static STATE: OnceLock<Mutex<Option<State>>> = OnceLock::new();

/// Bindings of shaders/photometric.metal the host reads or writes.
const POINTS: usize = 0;
const OUT: usize = 7;
const PARAMS: usize = 8;

fn compile(stream: &Stream) -> Vec<Pipeline> {
    let options = MTLCompileOptions::new();
    options.setMathMode(MTLMathMode::Safe);
    let library = stream
        .device
        .newLibraryWithSource_options_error(
            &NSString::from_str(shaders::PHOTOMETRIC),
            Some(&options),
        )
        .unwrap_or_else(|e| panic!("Metal photometric shader compilation failed: {e:?}"));
    KERNELS
        .iter()
        .map(|name| {
            let function = library
                .newFunctionWithName(&NSString::from_str(name))
                .unwrap_or_else(|| panic!("missing Metal kernel {name}"));
            stream
                .device
                .newComputePipelineStateWithFunction_error(&function)
                .unwrap_or_else(|e| panic!("pipeline for {name} failed: {e:?}"))
        })
        .collect()
}

fn grow(buffer: &mut MetalBuffer, stream: &Stream, n: usize) {
    if buffer.capacity() < n.max(1) {
        *buffer = MetalBuffer::new(stream, buffer.element_size, n.max(1).next_power_of_two());
    }
}

/// Normalizes the intensity image of `points` on the device and writes one
/// intensity per point to `intensities`, -1 for points without a pixel.
/// `params` is the word block of `pelorus_sync::photometric::device_params`
/// for `points.len()` points. Returns false when the block does not fit.
pub fn photometric_normalize_metal(
    stream: &Stream,
    points: &[PointXYZIT],
    params: &[u32],
    intensities: &mut [f32],
) -> bool {
    assert_eq!(points.len(), intensities.len(), "one intensity per point");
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
        .expect("metal photometric mutex poisoned");
    let state = guard.get_or_insert_with(|| State {
        pipelines: compile(stream),
        buffers: [size_of::<PointXYZIT>(), 4, 4, 4, 4, 4, 4, 4, 4]
            .map(|element| MetalBuffer::new(stream, element, 1)),
    });
    let sizes = [
        points.len(),
        points.len(),
        pixels as usize,
        pixels as usize,
        pixels as usize,
        pixels as usize,
        pixels as usize,
        points.len(),
        params.len(),
    ];
    for (buffer, size) in state.buffers.iter_mut().zip(sizes) {
        grow(buffer, stream, size);
    }
    state.buffers[POINTS].upload(stream, points);
    state.buffers[PARAMS].upload(stream, params);

    let mut kernels = vec![
        (Kernel::Clear, pixels),
        (Kernel::Project, n),
        (Kernel::Scatter, n),
    ];
    if params[P_HP_LEN] > 0 && params[P_LP_LEN] > 0 {
        kernels.push((Kernel::FirVertical, pixels));
        kernels.push((Kernel::FirHorizontal, pixels));
    }
    kernels.extend([
        (Kernel::BoxRows, pixels),
        (Kernel::BoxColumns, pixels),
        (Kernel::Gather, n),
    ]);

    let cb = stream.queue.commandBuffer().expect("command buffer");
    let enc = cb.computeCommandEncoder().expect("compute encoder");
    for (index, buffer) in state.buffers.iter().enumerate() {
        unsafe {
            enc.setBuffer_offset_atIndex(Some(buffer.metal_buffer()), 0, index);
        }
    }
    for (i, &(kernel, count)) in kernels.iter().enumerate() {
        if i > 0 {
            enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
        enc.setComputePipelineState(&state.pipelines[kernel as usize]);
        unsafe {
            enc.setBytes_length_atIndex(
                std::ptr::NonNull::from(&count).cast(),
                size_of::<u32>(),
                COUNT_INDEX,
            );
        }
        enc.dispatchThreads_threadsPerThreadgroup(grid1d(count as usize), group1d());
    }
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();

    let out = &mut state.buffers[OUT];
    out.n = points.len();
    intensities.copy_from_slice(out.as_slice::<f32>());
    true
}
