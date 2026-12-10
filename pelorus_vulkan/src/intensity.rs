//! Intensity images in the cells of the device multiresolution map at its base
//! resolution. The images follow the CPU reference in pelorus_localmap and the
//! pool bookkeeping is the shared `ImagePool`, so all backends keep and evict
//! the same images and lay out the same pixels.
//!
//! The device groups and downsamples each scan, and one workgroup updates each
//! image. The host plans the pool and keeps the view of every image, read back
//! with each update, so selecting the photometric points needs no readback of
//! the images. The host does not wait for the update of the images after the
//! map update. It waits when it next uses the images.
use crate::buffer::VulkanBuffer;
use crate::compute_session::{ComputeCommandResources, ComputeCommandSession};
use crate::context::VulkanContext;
use crate::map::{MapBackendState, vk_buffer_handle as handle, with_state};
use crate::pipelines::{
    PushConstants, VulkanComputePipelines, compile_shader, create_compute_pipeline,
    create_shader_module,
};
use crate::shaders;
use crate::sorter::{
    VrdxSorter, VrdxSorterCreateInfo, VrdxSorterStorageRequirements, vrdxCmdSortKeyValue,
    vrdxCreateSorter, vrdxGetSorterKeyValueStorageRequirements,
};
use crate::stream::{Stream, StreamBackend};
use ash::vk;
use nalgebra::{Isometry3, Matrix2, Matrix3, Vector3};
use pelorus_core::PointXYZIT;
use pelorus_localmap::{
    ImagePool, ImageView, IntensityCandidates, IntensitySample, IntensitySettings,
    NORMALIZATION_COLUMNS, NORMALIZATION_ROWS, PhotometricResidual, PoolGroup, ScanNormalization,
};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Doubles per image header.
const HEADER: usize = 48;
/// Doubles per image view in the readback.
const VIEW: usize = 16;
/// Integers per scan group in the readback.
const GROUP: usize = 7;
/// Threads the compute session counts per workgroup, so a dispatch of
/// `n * THREADS` threads runs `n` workgroups.
const THREADS: u32 = 256;
/// Points per chunk of the workgroup integration.
const CHUNK: usize = 64;
/// A cleared scan table counts from zero or takes minima from the largest value.
const CLEAR_COUNT: u32 = 0;
const CLEAR_MIN: u32 = u32::MAX;

#[derive(Clone, Copy)]
enum Kernel {
    Freed,
    Slots,
    TableClear,
    TableInsert,
    Integrate,
    Views,
    Rows,
    Clear,
    GroupKeys,
    GroupInsert,
    GroupGather,
    GroupList,
    DownKeys,
    DownInsert,
    DownLo,
    DownIndex,
    DownEmit,
    OrderKeys,
    OrderEmit,
}

const KERNELS: [&str; 19] = [
    "IM_FREED",
    "IM_SLOTS",
    "IM_TABLE_CLEAR",
    "IM_TABLE_INSERT",
    "IM_INTEGRATE",
    "IM_VIEWS",
    "IM_ROWS",
    "SC_CLEAR",
    "SC_GROUP_KEYS",
    "SC_GROUP_INSERT",
    "SC_GROUP_GATHER",
    "SC_GROUP_LIST",
    "SC_DOWN_KEYS",
    "SC_DOWN_INSERT",
    "SC_DOWN_LO",
    "SC_DOWN_INDEX",
    "SC_DOWN_EMIT",
    "SC_ORDER_KEYS",
    "SC_ORDER_EMIT",
];

/// Kernels of the brightness normalization of the scan, in
/// shaders/photometric.comp.
#[derive(Clone, Copy)]
enum Normalize {
    Preprocessed,
    Clear,
    Cells,
    Means,
    Apply,
}

const NORMALIZE_KERNELS: [&str; 5] = [
    "SN_PREPROCESSED",
    "SN_CLEAR",
    "SN_CELLS",
    "SN_MEANS",
    "SN_APPLY",
];

/// Cells of the coarse sphere of the brightness normalization.
const NORMALIZATION_CELLS: usize = NORMALIZATION_COLUMNS * NORMALIZATION_ROWS;

impl Kernel {
    /// The scan kernels bind the scan buffers instead of the image pixels.
    fn scan(self) -> bool {
        self as usize >= Kernel::Clear as usize
    }
}

/// The images and their table.
struct ImageBuffers {
    slot_keys: VulkanBuffer,
    headers: VulkanBuffer,
    weights: VulkanBuffer,
    intensity_weights: VulkanBuffer,
    intensity: VulkanBuffer,
    smoothed: VulkanBuffer,
    image_table: VulkanBuffer,
}

/// What the host writes or reads.
struct HostBuffers {
    params: VulkanBuffer,
    groups: VulkanBuffer,
    updates: VulkanBuffer,
    samples: VulkanBuffer,
    out_d: VulkanBuffer,
    out_i: VulkanBuffer,
    dummy: VulkanBuffer,
}

/// One scan on the device, sized for `capacity` points.
struct ScanBuffers {
    points: VulkanBuffer,
    /// The normalization cell of each point.
    point_cells: VulkanBuffer,
    point_keys: VulkanBuffer,
    point_slot: VulkanBuffer,
    distances: VulkanBuffer,
    unsorted: VulkanBuffer,
    records: VulkanBuffer,
    sort_keys: VulkanBuffer,
    sort_values: VulkanBuffer,
    table_owner: VulkanBuffer,
    table_a: VulkanBuffer,
    table_b: VulkanBuffer,
    table_c: VulkanBuffer,
    sorter_scratch: VulkanBuffer,
    capacity: usize,
    table_capacity: u32,
}

impl ScanBuffers {
    fn new(stream: &Stream, sorter: VrdxSorter, capacity: usize) -> Self {
        let device = |element, n| VulkanBuffer::new_device_local_required(stream, element, n);
        let table = 2 * capacity;
        let mut requirements = VrdxSorterStorageRequirements {
            size: 0,
            usage: vk::BufferUsageFlags::empty(),
        };
        unsafe {
            vrdxGetSorterKeyValueStorageRequirements(sorter, capacity as u32, &mut requirements)
        };
        assert!(
            requirements.size > capacity as u64 * 4,
            "vk_radix_sort reported invalid storage requirements ({} bytes for {capacity} elements)",
            requirements.size
        );
        Self {
            points: VulkanBuffer::new_host_visible(
                stream,
                std::mem::size_of::<PointXYZIT>(),
                capacity,
            ),
            point_cells: device(4, capacity),
            point_keys: device(4, 3 * capacity),
            point_slot: device(4, capacity),
            distances: device(4, 2 * capacity),
            unsorted: device(8, 5 * capacity),
            records: device(8, 5 * capacity),
            sort_keys: device(4, capacity),
            sort_values: device(4, capacity),
            table_owner: device(4, table),
            table_a: device(4, table),
            table_b: device(4, table),
            table_c: device(4, table),
            sorter_scratch: VulkanBuffer::new(stream, 1, requirements.size as usize),
            capacity,
            table_capacity: table as u32,
        }
    }
}

/// The image level of the device map: its cells, hash table, cell count and
/// hash table capacity.
#[derive(Clone, Copy)]
struct Level {
    cells: vk::Buffer,
    table: vk::Buffer,
    cell_count: u32,
    table_capacity: u32,
}

/// The brightness normalization of the scan, see shaders/photometric.comp.
struct NormalizeState {
    pipelines: Vec<vk::Pipeline>,
    modules: Vec<vk::ShaderModule>,
    /// The point count of each cell, then the bounds of the raw intensities.
    counts: VulkanBuffer,
    sums: VulkanBuffer,
    means: VulkanBuffer,
}

/// Device intensity images of the Vulkan multiresolution map.
pub struct VulkanIntensity {
    context: Arc<VulkanContext>,
    compute: Arc<VulkanComputePipelines>,
    resources: Mutex<ComputeCommandResources>,
    pipelines: Vec<vk::Pipeline>,
    modules: Vec<vk::ShaderModule>,
    normalize: NormalizeState,
    /// Whether one workgroup integrates an image. Images too large for
    /// workgroup memory take one thread each.
    workgroup_integrate: bool,
    images: ImageBuffers,
    host: HostBuffers,
    scan: ScanBuffers,
    sorter: VrdxSorter,
    settings: IntensitySettings,
    resolution: f64,
    max_images: u32,
    table_capacity: u32,
    pool: ImagePool,
    /// Point count of the scan in `scan.points`, see `load_scan`.
    loaded: Option<usize>,
    /// Host copy of the pool: the cell of each slot, the slot of each cell and
    /// the view of each observed image.
    slot_cells: Vec<Option<[i32; 3]>>,
    cell_slots: HashMap<[i32; 3], u32>,
    slot_views: Vec<Option<ImageView>>,
    /// The deferred image update and the slots whose views it reads back.
    batch: Option<Batch>,
    pending_views: Vec<u32>,
}

fn image_level() -> Level {
    with_state(|state| match &state.backend {
        MapBackendState::Multiresolution(map) => {
            let (cells, table, n, table_n) = map.image_level();
            Level {
                cells: handle(cells),
                table: handle(table),
                cell_count: n,
                table_capacity: table_n,
            }
        }
        _ => panic!("Vulkan intensity images need the multiresolution map"),
    })
}

fn grow(buffer: &mut VulkanBuffer, stream: &Stream, element: usize, n: usize, readback: bool) {
    if buffer.capacity() >= n.max(1) {
        return;
    }
    let n = n.max(1).next_power_of_two();
    *buffer = if readback {
        VulkanBuffer::new_host_readback(stream, element, n)
    } else {
        VulkanBuffer::new_host_visible(stream, element, n)
    };
}

fn download_i32(buffer: &mut VulkanBuffer, stream: &Stream, n: usize) -> Vec<i32> {
    let mut out = vec![0i32; n];
    buffer.n = n;
    buffer.download_into(stream, &mut out);
    out
}

/// Recording of compute work, either into a session the host waits for or
/// into a deferred batch.
trait Record {
    fn record(
        &mut self,
        compute: &VulkanComputePipelines,
        pipeline: vk::Pipeline,
        buffers: &[vk::Buffer; 18],
        params: &PushConstants,
        threads: u32,
    );
    fn sync(&mut self);
}

impl Record for ComputeCommandSession<'_> {
    fn record(
        &mut self,
        compute: &VulkanComputePipelines,
        pipeline: vk::Pipeline,
        buffers: &[vk::Buffer; 18],
        params: &PushConstants,
        threads: u32,
    ) {
        self.dispatch(compute, pipeline, buffers, params, threads);
    }

    fn sync(&mut self) {
        self.barrier();
    }
}

struct Dispatch {
    pipeline: vk::Pipeline,
    buffers: [vk::Buffer; 18],
    params: PushConstants,
    threads: u32,
}

enum Op {
    Dispatch(Box<Dispatch>),
    Barrier,
}

/// Work the host does not wait for when it submits. It waits before it next
/// touches what the work reads or writes.
struct Batch {
    context: Arc<VulkanContext>,
    command_buffer: vk::CommandBuffer,
    descriptor_pool: vk::DescriptorPool,
    descriptor_sets: Vec<vk::DescriptorSet>,
    fence: vk::Fence,
    ops: Vec<Op>,
    pending: bool,
}

/// Dispatches of one batch at most.
const BATCH_DISPATCHES: u32 = 8;

impl Record for Batch {
    fn record(
        &mut self,
        _compute: &VulkanComputePipelines,
        pipeline: vk::Pipeline,
        buffers: &[vk::Buffer; 18],
        params: &PushConstants,
        threads: u32,
    ) {
        if threads > 0 {
            self.ops.push(Op::Dispatch(Box::new(Dispatch {
                pipeline,
                buffers: *buffers,
                params: *params,
                threads,
            })));
        }
    }

    fn sync(&mut self) {
        self.ops.push(Op::Barrier);
    }
}

impl Batch {
    fn new(context: &Arc<VulkanContext>, compute: &VulkanComputePipelines) -> Self {
        let device = &context.device;
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(context.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let lock = context
            .submit_lock
            .lock()
            .expect("Vulkan submission lock poisoned");
        let command_buffer = unsafe { device.allocate_command_buffers(&alloc) }
            .expect("failed to allocate command buffer")[0];
        drop(lock);
        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 18 * BATCH_DISPATCHES,
        }];
        let pool_ci = vk::DescriptorPoolCreateInfo::default()
            .max_sets(BATCH_DISPATCHES)
            .pool_sizes(&pool_sizes);
        let descriptor_pool = unsafe { device.create_descriptor_pool(&pool_ci, None) }
            .expect("failed creating descriptor pool");
        let layouts = vec![compute.descriptor_set_layout; BATCH_DISPATCHES as usize];
        let set_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&layouts);
        let descriptor_sets = unsafe { device.allocate_descriptor_sets(&set_alloc) }
            .expect("failed allocating descriptor sets");
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .expect("failed creating fence");
        Self {
            context: context.clone(),
            command_buffer,
            descriptor_pool,
            descriptor_sets,
            fence,
            ops: Vec::new(),
            pending: false,
        }
    }

    /// Record the batch and submit it without waiting.
    fn submit(&mut self, compute: &VulkanComputePipelines) {
        assert!(!self.pending, "a batch is still on the device");
        let device = &self.context.device;
        let cb = self.command_buffer;
        let lock = self
            .context
            .submit_lock
            .lock()
            .expect("Vulkan submission lock poisoned");
        let memory_barrier = |src: vk::AccessFlags, dst: vk::AccessFlags, dst_stage| {
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(src)
                .dst_access_mask(dst);
            unsafe {
                device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    dst_stage,
                    vk::DependencyFlags::empty(),
                    std::slice::from_ref(&barrier),
                    &[],
                    &[],
                );
            }
        };
        unsafe {
            device
                .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                .expect("failed to reset command buffer");
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            device
                .begin_command_buffer(cb, &begin)
                .expect("failed to begin command buffer");
        }
        let mut set = 0;
        for op in self.ops.drain(..) {
            match op {
                Op::Barrier => memory_barrier(
                    vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::SHADER_READ,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                ),
                Op::Dispatch(dispatch) => {
                    let Dispatch {
                        pipeline,
                        buffers,
                        params,
                        threads,
                    } = *dispatch;
                    let descriptor_set = self.descriptor_sets[set];
                    set += 1;
                    let infos: [vk::DescriptorBufferInfo; 18] = std::array::from_fn(|i| {
                        vk::DescriptorBufferInfo::default()
                            .buffer(buffers[i])
                            .offset(0)
                            .range(vk::WHOLE_SIZE)
                    });
                    let writes: [vk::WriteDescriptorSet; 18] = std::array::from_fn(|i| {
                        vk::WriteDescriptorSet::default()
                            .dst_set(descriptor_set)
                            .dst_binding(i as u32)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(std::slice::from_ref(&infos[i]))
                    });
                    unsafe {
                        device.update_descriptor_sets(&writes, &[]);
                        device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                        device.cmd_bind_descriptor_sets(
                            cb,
                            vk::PipelineBindPoint::COMPUTE,
                            compute.pipeline_layout,
                            0,
                            std::slice::from_ref(&descriptor_set),
                            &[],
                        );
                        device.cmd_push_constants(
                            cb,
                            compute.pipeline_layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            bytemuck::bytes_of(&params),
                        );
                        device.cmd_dispatch(cb, threads.div_ceil(THREADS), 1, 1);
                    }
                }
            }
        }
        memory_barrier(
            vk::AccessFlags::SHADER_WRITE,
            vk::AccessFlags::HOST_READ,
            vk::PipelineStageFlags::HOST,
        );
        unsafe {
            device
                .end_command_buffer(cb)
                .expect("failed to end command buffer");
            device
                .reset_fences(std::slice::from_ref(&self.fence))
                .expect("failed resetting fence");
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cb));
            device
                .queue_submit(
                    self.context.queue,
                    std::slice::from_ref(&submit),
                    self.fence,
                )
                .expect("failed submitting intensity work");
        }
        drop(lock);
        self.pending = true;
    }

    /// Wait for the submitted batch. True when there was one.
    fn wait(&mut self) -> bool {
        if !self.pending {
            return false;
        }
        unsafe {
            self.context
                .device
                .wait_for_fences(std::slice::from_ref(&self.fence), true, u64::MAX)
                .expect("failed waiting for intensity work");
        }
        self.pending = false;
        true
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        if !self.context.is_alive() {
            return;
        }
        self.wait();
        let lock = self
            .context
            .submit_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe {
            self.context.device.free_command_buffers(
                self.context.command_pool,
                std::slice::from_ref(&self.command_buffer),
            );
        }
        drop(lock);
        unsafe {
            self.context.device.destroy_fence(self.fence, None);
            self.context
                .device
                .destroy_descriptor_pool(self.descriptor_pool, None);
        }
    }
}

impl VulkanIntensity {
    /// Call after `init_map_with_mode` with the multiresolution map. `resolution`
    /// is the base resolution of the map.
    pub fn new(stream: &Stream, settings: IntensitySettings, resolution: f64) -> Self {
        let StreamBackend::Vulkan(context) = &stream.backend else {
            panic!("Vulkan intensity images need a Vulkan device");
        };
        assert!(
            context.precise_multiresolution,
            "Vulkan intensity images need 64-bit floats"
        );
        let compute = with_state(|state| match &state.backend {
            MapBackendState::Multiresolution(map) => map.compute(),
            _ => panic!("Vulkan intensity images need the multiresolution map"),
        });
        // An image covers the voxel seen along its normal, at most its diagonal.
        let side = (3f64.sqrt() * resolution / settings.pixel_size).ceil() as u32 + 2;
        let pixels = (side * side) as usize;
        // Workgroup memory of IM_INTEGRATE: nine words and three doubles per
        // pixel, a chunk of points, the header and a few scalars.
        let shared = 60 * pixels + 36 * CHUNK + 8 * HEADER + 256;
        let limit = unsafe {
            context
                .instance
                .get_physical_device_properties(context.physical_device)
        }
        .limits
        .max_compute_shared_memory_size as usize;
        let workgroup_integrate = shared <= limit;
        let body = include_str!("shaders/intensity.comp");
        let split = body.find("// Intensity images of the image-level").unwrap();
        let source = format!(
            "{}\n{}\n{}",
            &body[..split],
            shaders::COMMON.strip_prefix("#version 450").unwrap(),
            &body[split..]
        );
        let side_define = side.to_string();
        let mut compiler = shaderc::Compiler::new().expect("failed creating shaderc compiler");
        let mut pipelines = Vec::new();
        let mut modules = Vec::new();
        for name in KERNELS {
            let name = match name {
                "IM_INTEGRATE" if !workgroup_integrate => "IM_INTEGRATE_SERIAL",
                name => name,
            };
            let spirv = compile_shader(
                &mut compiler,
                &source,
                name,
                &[(name, None), ("SIDE", Some(side_define.as_str()))],
            );
            let module = create_shader_module(&context.device, &spirv);
            pipelines.push(create_compute_pipeline(
                &context.device,
                compute.pipeline_layout,
                module,
            ));
            modules.push(module);
        }
        let normalize_source = shaders::source_with_common(shaders::PHOTOMETRIC);
        let mut normalize = NormalizeState {
            pipelines: Vec::new(),
            modules: Vec::new(),
            counts: VulkanBuffer::new_device_local_required(stream, 4, NORMALIZATION_CELLS + 2),
            sums: VulkanBuffer::new_device_local_required(stream, 4, NORMALIZATION_CELLS),
            means: VulkanBuffer::new_device_local_required(stream, 4, NORMALIZATION_CELLS),
        };
        for name in NORMALIZE_KERNELS {
            let mut defines = vec![(name, None)];
            if context.float_atomic_add {
                defines.push(("SN_FLOAT_ATOMICS", None));
            }
            let spirv = compile_shader(&mut compiler, &normalize_source, name, &defines);
            let module = create_shader_module(&context.device, &spirv);
            normalize.pipelines.push(create_compute_pipeline(
                &context.device,
                compute.pipeline_layout,
                module,
            ));
            normalize.modules.push(module);
        }
        // Process-lifetime like the sorters of the map and the downsampling.
        // The driver reclaims it at process exit.
        let sorter_ci = VrdxSorterCreateInfo {
            physical_device: context.physical_device,
            device: context.device.handle(),
            pipeline_cache: vk::PipelineCache::null(),
        };
        let mut sorter = VrdxSorter(0);
        let sorter_result = unsafe { vrdxCreateSorter(&sorter_ci, &mut sorter) };
        assert!(
            sorter_result == vk::Result::SUCCESS.as_raw() && sorter.0 != 0,
            "vk_radix_sort initialization failed for Vulkan intensity images with {}",
            vk::Result::from_raw(sorter_result)
        );
        let max_images = settings.max_images.max(1);
        let pool_pixels = pixels * max_images;
        let table_capacity = (2 * settings.max_images).max(2).next_power_of_two() as u32;
        let device = |element, n| VulkanBuffer::new_device_local_required(stream, element, n);
        let mut images = ImageBuffers {
            slot_keys: VulkanBuffer::new_host_visible(stream, 16, max_images),
            headers: device(8, HEADER * max_images),
            weights: device(4, pool_pixels),
            intensity_weights: device(4, pool_pixels),
            intensity: device(4, pool_pixels),
            smoothed: device(4, pool_pixels),
            image_table: device(4, table_capacity as usize),
        };
        images
            .slot_keys
            .upload(stream, &vec![[0i32; 4]; max_images]);
        let host = HostBuffers {
            params: VulkanBuffer::new_host_visible(stream, 8, 16),
            groups: VulkanBuffer::new_host_visible(stream, 4, 1),
            updates: VulkanBuffer::new_host_visible(stream, 4, 1),
            samples: VulkanBuffer::new_host_visible(stream, 8, 1),
            out_d: VulkanBuffer::new_host_readback(stream, 8, 1),
            out_i: VulkanBuffer::new_host_readback(stream, 4, 1),
            dummy: VulkanBuffer::new(stream, 4, 1),
        };
        let resources = Mutex::new(ComputeCommandResources::new(context, &compute));
        let batch = Batch::new(context, &compute);
        let images = Self {
            context: context.clone(),
            compute,
            resources,
            pipelines,
            modules,
            normalize,
            workgroup_integrate,
            images,
            host,
            scan: ScanBuffers::new(stream, sorter, 1024),
            sorter,
            settings,
            resolution,
            max_images: settings.max_images as u32,
            table_capacity,
            pool: ImagePool::new(settings.max_images),
            loaded: None,
            slot_cells: vec![None; settings.max_images],
            cell_slots: HashMap::new(),
            slot_views: vec![None; settings.max_images],
            batch: Some(batch),
            pending_views: Vec::new(),
        };
        let level = image_level();
        let mut session = images.begin();
        images.rebuild_table(&mut session, &level);
        session.submit();
        images
    }

    pub fn image_count(&self) -> usize {
        self.pool.len()
    }

    fn begin(&self) -> ComputeCommandSession<'_> {
        ComputeCommandSession::begin(&self.context, &self.resources, handle(&self.host.dummy))
    }

    /// Bindings in the order of intensity.comp, for the image or the scan
    /// layout.
    fn bindings(&self, level: &Level, scan: bool) -> [vk::Buffer; 18] {
        let (i, h, s) = (&self.images, &self.host, &self.scan);
        if scan {
            [
                level.cells,
                level.table,
                handle(&i.slot_keys),
                handle(&s.points),
                handle(&s.point_keys),
                handle(&s.point_slot),
                handle(&s.table_owner),
                handle(&s.table_a),
                handle(&i.image_table),
                handle(&s.records),
                handle(&s.table_b),
                handle(&s.table_c),
                handle(&h.out_i),
                handle(&h.params),
                handle(&s.distances),
                handle(&s.unsorted),
                handle(&s.sort_keys),
                handle(&s.sort_values),
            ]
        } else {
            [
                level.cells,
                level.table,
                handle(&i.slot_keys),
                handle(&i.headers),
                handle(&i.weights),
                handle(&i.intensity_weights),
                handle(&i.intensity),
                handle(&i.smoothed),
                handle(&i.image_table),
                handle(&s.records),
                handle(&h.groups),
                handle(&h.out_d),
                handle(&h.out_i),
                handle(&h.params),
                handle(&h.updates),
                handle(&h.samples),
                handle(&h.dummy),
                handle(&h.dummy),
            ]
        }
    }

    /// Record `kernel` over `n` items on `threads` threads. `clear` is the
    /// value a cleared scan table entry takes.
    fn dispatch(
        &self,
        session: &mut impl Record,
        level: &Level,
        kernel: Kernel,
        n: u32,
        threads: u32,
        clear: u32,
    ) {
        let params = PushConstants {
            n,
            cap: level.table_capacity,
            valid_size: level.cell_count,
            k: self.max_images,
            j: self.table_capacity,
            table_cap: self.scan.table_capacity,
            scan_number: clear,
            ..Default::default()
        };
        session.record(
            &self.compute,
            self.pipelines[kernel as usize],
            &self.bindings(level, kernel.scan()),
            &params,
            threads,
        );
    }

    fn run(&self, session: &mut impl Record, level: &Level, kernel: Kernel, n: u32) {
        self.dispatch(session, level, kernel, n, n, 0);
    }

    fn rebuild_table(&self, session: &mut impl Record, level: &Level) {
        self.run(session, level, Kernel::TableClear, self.table_capacity);
        session.sync();
        self.run(session, level, Kernel::TableInsert, self.max_images);
        session.sync();
    }

    fn sort(&self, session: &mut ComputeCommandSession, n: u32) {
        session.sort_barrier();
        unsafe {
            vrdxCmdSortKeyValue(
                session.command_buffer(),
                self.sorter,
                n,
                handle(&self.scan.sort_keys),
                0,
                handle(&self.scan.sort_values),
                0,
                handle(&self.scan.sorter_scratch),
                0,
                vk::QueryPool::null(),
                0,
            );
        }
        session.sort_barrier();
    }

    /// One stable ordering pass of the nearest points by voxel `axis`.
    fn order(&self, session: &mut ComputeCommandSession, level: &Level, n: u32, axis: u32) {
        let params = PushConstants {
            n,
            unique_key_count: axis,
            ..Default::default()
        };
        session.dispatch(
            &self.compute,
            self.pipelines[Kernel::OrderKeys as usize],
            &self.bindings(level, true),
            &params,
            n,
        );
        self.sort(session, n);
    }

    /// Put the full scan of this registration on the device. The selection
    /// and the integration of the scan both read it from there. With
    /// `normalization`, the device brings the intensities of its copy onto
    /// the 0..1 scale as `pelorus_localmap::normalize_scan_intensity` does,
    /// up to the order of the additions in each cell sum, and `points` keeps
    /// the raw ones.
    pub fn load_scan(
        &mut self,
        stream: &Stream,
        points: &[PointXYZIT],
        normalization: Option<ScanNormalization>,
    ) {
        self.finish(stream);
        if points.len() > self.scan.capacity {
            let capacity = points.len().next_power_of_two();
            self.scan = ScanBuffers::new(stream, self.sorter, capacity);
        }
        if !points.is_empty() {
            self.scan.points.upload(stream, points);
            if let Some(normalization) = normalization {
                self.normalize_scan(points.len() as u32, normalization);
            }
        }
        self.loaded = Some(points.len());
    }

    /// Normalize the intensities of the `n` points of the loaded scan. Each
    /// cell sums its points with atomic additions in any order.
    fn normalize_scan(&self, n: u32, normalization: ScanNormalization) {
        let s = &self.scan;
        let z = &self.normalize;
        let bindings = [
            handle(&s.points),
            handle(&s.point_cells),
            handle(&z.counts),
            handle(&z.sums),
            handle(&z.means),
        ];
        let params = PushConstants {
            n,
            resolution: normalization.scale,
            ..Default::default()
        };
        let mut session = self.begin();
        let run = |session: &mut ComputeCommandSession, kernel: Normalize, threads: usize| {
            session.dispatch(
                &self.compute,
                z.pipelines[kernel as usize],
                &bindings,
                &params,
                threads as u32,
            );
        };
        let n = n as usize;
        if normalization.preprocessed {
            run(&mut session, Normalize::Preprocessed, n);
        } else {
            run(&mut session, Normalize::Clear, NORMALIZATION_CELLS + 2);
            session.barrier();
            run(&mut session, Normalize::Cells, n);
            session.barrier();
            run(&mut session, Normalize::Means, NORMALIZATION_CELLS);
            session.barrier();
            run(&mut session, Normalize::Apply, n);
        }
        session.barrier();
        session.submit();
    }

    /// The scan `load_scan` put on the device, as the device holds it.
    pub fn loaded_scan(&mut self, stream: &Stream) -> Vec<PointXYZIT> {
        let mut out = vec![PointXYZIT::default(); self.loaded.unwrap_or(0)];
        if !out.is_empty() {
            self.scan.points.n = out.len();
            self.scan.points.download_into(stream, &mut out);
        }
        out
    }

    /// The device holds `points` for the selection and the integration.
    fn expect_scan(&self, points: &[PointXYZIT]) {
        assert_eq!(
            self.loaded,
            Some(points.len()),
            "load_scan must put the scan on the device first"
        );
    }

    fn upload_params(&mut self, stream: &Stream, pose: &Isometry3<f64>) {
        let q = pose.rotation.quaternion();
        let t = pose.translation.vector;
        let s = &self.settings;
        self.host.params.upload(
            stream,
            &[
                q.i,
                q.j,
                q.k,
                q.w,
                t.x,
                t.y,
                t.z,
                s.pixel_size,
                self.resolution,
                s.normal_tolerance_deg.to_radians().cos(),
                s.weight,
                s.huber,
                s.downsample_resolution,
                f64::from(self.resolution as f32),
                0.0,
                0.0,
            ],
        );
    }

    /// Clear the two counters of the integer readback and make room for `n`
    /// integers.
    fn reset_out_i(&mut self, stream: &Stream, n: usize) {
        grow(&mut self.host.out_i, stream, 4, n, true);
        self.host.out_i.upload(stream, &[0i32, 0]);
    }

    /// The image of `slot` goes.
    fn forget(&mut self, slot: u32) {
        if let Some(cell) = self.slot_cells[slot as usize].take() {
            self.cell_slots.remove(&cell);
        }
        self.slot_views[slot as usize] = None;
    }

    /// `slot` holds a new image of `cell`.
    fn remember(&mut self, slot: u32, cell: [i32; 3]) {
        self.slot_cells[slot as usize] = Some(cell);
        self.cell_slots.insert(cell, slot);
        self.slot_views[slot as usize] = None;
    }

    /// Update the images with the scan `load_scan` holds, after the map took it.
    pub fn integrate(
        &mut self,
        stream: &Stream,
        points: &[PointXYZIT],
        pose: &Isometry3<f64>,
        scan: usize,
    ) {
        self.finish(stream);
        self.expect_scan(points);
        self.upload_params(stream, pose);
        let n = points.len() as u32;
        let k = self.max_images as usize;
        self.reset_out_i(stream, 2 + k + GROUP * points.len());
        let level = image_level();
        // The map evicted cells: their images go. Then group the scan by
        // image cell as group_scan does.
        {
            let mut session = self.begin();
            self.run(&mut session, &level, Kernel::Freed, self.max_images);
            session.barrier();
            self.rebuild_table(&mut session, &level);
            if n > 0 {
                let table = self.scan.table_capacity;
                self.dispatch(
                    &mut session,
                    &level,
                    Kernel::Clear,
                    table,
                    table,
                    CLEAR_COUNT,
                );
                session.barrier();
                self.run(&mut session, &level, Kernel::GroupKeys, n);
                session.barrier();
                self.run(&mut session, &level, Kernel::GroupInsert, n);
                self.sort(&mut session, n);
                self.run(&mut session, &level, Kernel::GroupGather, n);
                session.barrier();
                self.run(&mut session, &level, Kernel::GroupList, table);
            }
            session.shader_to_readback_barrier();
            session.submit();
        }
        let counts = download_i32(&mut self.host.out_i, stream, 2);
        let (freed, groups) = (counts[0] as usize, counts[1] as usize);
        let out = download_i32(&mut self.host.out_i, stream, 2 + k + GROUP * groups);
        let mut freed: Vec<u32> = out[2..2 + freed].iter().map(|&s| s as u32).collect();
        freed.sort_unstable();
        for slot in freed {
            self.pool.release(slot);
            self.forget(slot);
        }
        if groups == 0 {
            return;
        }
        // (cell, image slot, points, first position) of the held voxels, in
        // voxel order, as the CPU map plans them.
        let mut held: Vec<([i32; 3], i32, usize, i32)> = out[2 + k..]
            .chunks(GROUP)
            .filter(|g| g[3] != 0)
            .map(|g| ([g[0], g[1], g[2]], g[4], g[5] as usize, g[6]))
            .collect();
        held.sort_unstable_by_key(|g| g.0);
        let pool_groups: Vec<PoolGroup> = held
            .iter()
            .map(|&(cell, slot, points, _)| PoolGroup {
                cell,
                slot: (slot >= 0).then_some(slot as u32),
                points,
            })
            .collect();
        let plan = self.pool.plan(&pool_groups, scan);
        let mut updates: Vec<i32> = Vec::new();
        for &slot in &plan.evicted {
            self.forget(slot);
            // A slot evicted and assigned again only takes the assignment.
            if !plan.assigned.iter().any(|&(_, s)| s == slot) {
                updates.extend_from_slice(&[slot as i32, 0, 0, 0, 0]);
            }
        }
        for &(group, slot) in &plan.assigned {
            let cell = held[group].0;
            updates.extend_from_slice(&[slot as i32, 1, cell[0], cell[1], cell[2]]);
            held[group].1 = slot as i32;
            self.remember(slot, cell);
        }
        let work: Vec<i32> = held
            .iter()
            .filter(|g| g.1 >= 0)
            .flat_map(|&(cell, slot, points, begin)| {
                [
                    cell[0],
                    cell[1],
                    cell[2],
                    slot,
                    begin,
                    begin + points as i32,
                ]
            })
            .collect();
        let work_n = (work.len() / 6) as u32;
        if !updates.is_empty() {
            grow(&mut self.host.updates, stream, 4, updates.len(), false);
            self.host.updates.upload(stream, &updates);
        }
        if work_n > 0 {
            grow(&mut self.host.groups, stream, 4, work.len(), false);
            self.host.groups.upload(stream, &work);
            grow(
                &mut self.host.out_d,
                stream,
                8,
                VIEW * work_n as usize,
                true,
            );
        }
        // Assign the slots, integrate every held voxel with an image and read
        // back the views of the integrated images. The host waits for it only
        // when it next uses the images. The batch binds no map buffer, since
        // the map may replace them meanwhile.
        let dummy = handle(&self.host.dummy);
        let detached = Level {
            cells: dummy,
            table: dummy,
            ..level
        };
        let mut batch = self.batch.take().expect("intensity batch");
        if !updates.is_empty() {
            let slots = (updates.len() / 5) as u32;
            self.run(&mut batch, &detached, Kernel::Slots, slots);
            batch.sync();
            self.rebuild_table(&mut batch, &detached);
        }
        if work_n > 0 {
            let threads = if self.workgroup_integrate {
                work_n * THREADS
            } else {
                work_n
            };
            self.dispatch(&mut batch, &detached, Kernel::Integrate, work_n, threads, 0);
            batch.sync();
            self.run(&mut batch, &detached, Kernel::Views, work_n);
        }
        batch.submit(&self.compute);
        self.batch = Some(batch);
        self.pending_views = work.chunks(6).map(|item| item[3] as u32).collect();
    }

    /// Wait for the deferred image update and take the views it read back.
    fn finish(&mut self, stream: &Stream) {
        if !self.batch.as_mut().expect("intensity batch").wait() || self.pending_views.is_empty() {
            return;
        }
        let mut views = vec![0f64; VIEW * self.pending_views.len()];
        self.host.out_d.n = views.len();
        self.host.out_d.download_into(stream, &mut views);
        for (&slot, v) in self.pending_views.iter().zip(views.chunks(VIEW)) {
            self.slot_views[slot as usize] = (v[0] != 0.0).then(|| ImageView {
                rotation: Matrix3::from_row_slice(&v[1..10]),
                centroid: Vector3::new(v[10], v[11], v[12]),
                structure: Matrix2::new(v[13], v[14], v[14], v[15]),
            });
        }
        self.pending_views.clear();
    }

    /// The image views of `cells`, as `IVoxHashMap::intensity_view`.
    pub fn views(&mut self, stream: &Stream, cells: &[[i32; 3]]) -> Vec<Option<ImageView>> {
        self.finish(stream);
        cells
            .iter()
            .map(|cell| {
                self.cell_slots
                    .get(cell)
                    .and_then(|&slot| self.slot_views[slot as usize])
            })
            .collect()
    }

    /// Points for photometric rows, as `IVoxHashMap::sample_intensity`.
    pub fn sample(
        &mut self,
        stream: &Stream,
        points: &[PointXYZIT],
        pose: &Isometry3<f64>,
    ) -> Vec<IntensitySample> {
        if self.settings.voxels == 0 {
            return Vec::new();
        }
        self.expect_scan(points);
        self.upload_params(stream, pose);
        let n = points.len() as u32;
        let mut down: Vec<usize> = Vec::new();
        let mut intensities: Vec<f32> = Vec::new();
        if n > 0 {
            self.reset_out_i(stream, 2 + 2 * points.len());
            let level = image_level();
            {
                let mut session = self.begin();
                let table = self.scan.table_capacity;
                self.dispatch(&mut session, &level, Kernel::Clear, table, table, CLEAR_MIN);
                for kernel in [
                    Kernel::DownKeys,
                    Kernel::DownInsert,
                    Kernel::DownLo,
                    Kernel::DownIndex,
                    Kernel::DownEmit,
                ] {
                    session.barrier();
                    self.run(&mut session, &level, kernel, n);
                }
                for axis in [2, 1, 0] {
                    session.barrier();
                    self.order(&mut session, &level, n, axis);
                }
                session.barrier();
                self.run(&mut session, &level, Kernel::OrderEmit, n);
                session.shader_to_readback_barrier();
                session.submit();
            }
            let count = download_i32(&mut self.host.out_i, stream, 2)[0] as usize;
            let out = download_i32(&mut self.host.out_i, stream, 2 + 2 * count);
            // By map voxel and ascending within each, which sorts fastest. The
            // intensities are the ones the device holds, normalized there or on
            // the host.
            for pair in out[2..].chunks(2) {
                down.push(pair[0] as usize);
                intensities.push(f32::from_bits(pair[1] as u32));
            }
        }
        let candidates =
            IntensityCandidates::from_device(self.resolution, points, pose, &down, &intensities);
        let cells: Vec<[i32; 3]> = candidates.cells().collect();
        let views = self.views(stream, &cells);
        candidates.select(&self.settings, &views)
    }

    /// The weighted photometric row of each sample, as `IVoxHashMap::photometric_row`.
    pub fn rows(
        &mut self,
        stream: &Stream,
        samples: &[IntensitySample],
        pose: &Isometry3<f64>,
    ) -> Vec<Option<PhotometricResidual>> {
        if samples.is_empty() {
            return Vec::new();
        }
        self.finish(stream);
        let input: Vec<f64> = samples
            .iter()
            .flat_map(|s| [s.point.x, s.point.y, s.point.z, s.intensity])
            .collect();
        grow(&mut self.host.samples, stream, 8, input.len(), false);
        self.host.samples.upload(stream, &input);
        grow(&mut self.host.out_d, stream, 8, 5 * samples.len(), true);
        self.upload_params(stream, pose);
        let level = image_level();
        {
            let mut session = self.begin();
            self.run(&mut session, &level, Kernel::Rows, samples.len() as u32);
            session.shader_to_readback_barrier();
            session.submit();
        }
        let mut out = vec![0f64; 5 * samples.len()];
        self.host.out_d.n = out.len();
        self.host.out_d.download_into(stream, &mut out);
        out.chunks(5)
            .map(|r| {
                (r[0] != 0.0).then(|| PhotometricResidual {
                    residual: r[1],
                    gradient: Vector3::new(r[2], r[3], r[4]),
                })
            })
            .collect()
    }
}

impl Drop for VulkanIntensity {
    fn drop(&mut self) {
        unsafe {
            let device = &self.context.device;
            let _ = device.device_wait_idle();
            for pipeline in self.pipelines.drain(..) {
                device.destroy_pipeline(pipeline, None);
            }
            for module in self.modules.drain(..) {
                device.destroy_shader_module(module, None);
            }
            for pipeline in self.normalize.pipelines.drain(..) {
                device.destroy_pipeline(pipeline, None);
            }
            for module in self.normalize.modules.drain(..) {
                device.destroy_shader_module(module, None);
            }
        }
    }
}
