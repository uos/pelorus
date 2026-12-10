//! Intensity images in the cells of the multiresolution map at its base
//! resolution, on the device. The images follow the CPU reference in
//! pelorus_localmap and the pool bookkeeping is the shared `ImagePool`, so all
//! backends keep and evict the same images and lay out the same pixels.
//!
//! Metal has no 64-bit floats. The kernels in shaders/intensity.metal work in
//! single precision with every image in coordinates local to the centre of its
//! voxel, and keep the running point sums as float-float pairs. Poses, the
//! scan and the selected samples enter as float-float pairs, so the device
//! transforms, groups and downsamples the scan as the host does in double
//! precision.
//!
//! A scan goes up once and serves the selection and the image update. The
//! update runs in two steps. The first groups the scan by cell on the device
//! right after the map took it, without waiting for the map. A worker thread
//! waits for the groups, plans the pool from them and starts the second step,
//! which updates the images while the next scan is prepared. The host reads
//! image views straight from the headers in shared memory, so the selection
//! waits once per scan, and the photometric rows once per filter iteration.
use std::collections::{HashMap, HashSet};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;

use bytemuck::{Pod, Zeroable};
use nalgebra::{Isometry3, Matrix2, Matrix3, Vector3};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLLibrary,
    MTLMathMode, MTLSize,
};
use pelorus_core::PointXYZIT;
use pelorus_localmap::{
    ImagePool, ImageView, IntensityCandidates, IntensitySample, IntensitySettings,
    NORMALIZATION_COLUMNS, NORMALIZATION_ROWS, PhotometricResidual, PoolGroup, ScanNormalization,
};

use crate::buffer::MetalBuffer;
use crate::multiresolution;
use crate::pipeline::{grid1d, group1d};
use crate::radix_sort::{RadixSortBuffers, dispatch_radix_sort_u32_pairs};
use crate::shaders;
use crate::stream::Stream;

/// Bytes of `IMHeader` in shaders/intensity.metal.
const HEADER_BYTES: usize = 232;
/// Floats per sample of the `im_rows` output.
const ROW_FLOATS: usize = 10;
/// Floats per record of a scan point.
const RECORD_FLOATS: usize = 8;
/// Threads per image of `im_sums`, `IM_SUM_TG` in shaders/intensity.metal.
const SUM_THREADS: usize = 32;
/// Threads per image of `im_integrate`, `IM_TG` in shaders/intensity.metal.
const IMAGE_THREADS: usize = 64;
/// Binding of the parameter block in shaders/intensity.metal.
const PARAMS_INDEX: usize = 17;
/// Binding of the pose in shaders/intensity.metal.
const POSE_INDEX: usize = 19;

// Must match `IMParams` in shaders/intensity.metal.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct Params {
    n: u32,
    cell_cap: u32,
    max_images: u32,
    image_cap: u32,
    pixel_size: f32,
    resolution: f32,
    cos_tolerance: f32,
    down_cap: u32,
    resolution_ff: [f32; 2],
    inverse_ff: [f32; 2],
    step_ff: [f32; 2],
    _pad2: [f32; 2],
}

// Must match `IMPose` in shaders/intensity.metal.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct Pose {
    r_hi: [f32; 9],
    r_lo: [f32; 9],
    t_hi: [f32; 3],
    t_lo: [f32; 3],
}

impl Pose {
    fn new(pose: &Isometry3<f64>) -> Self {
        let rotation = pose.rotation.to_rotation_matrix().into_inner();
        let mut out = Self::default();
        for r in 0..3 {
            for c in 0..3 {
                [out.r_hi[3 * r + c], out.r_lo[3 * r + c]] = split(rotation[(r, c)]);
            }
            [out.t_hi[r], out.t_lo[r]] = split(pose.translation.vector[r]);
        }
        out
    }
}

// Must match `IMHeader` in shaders/intensity.metal.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Header {
    sum: [f32; 3],
    sum_lo: [f32; 3],
    outer: [f32; 6],
    outer_lo: [f32; 6],
    rotation: [f32; 9],
    origin: [f32; 3],
    previous_rotation: [f32; 9],
    previous_origin: [f32; 3],
    centroid: [f32; 3],
    centroid_lo: [f32; 3],
    structure: [f32; 3],
    structure_lo: [f32; 3],
    count: u32,
    observed: u32,
    width: u32,
    height: u32,
}

const _: [u8; HEADER_BYTES] = [0; size_of::<Header>()];

// Must match `IMGroup` in shaders/intensity.metal.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct Group {
    key: [i32; 3],
    begin: u32,
    found: i32,
    slot: i32,
    _pad: [u32; 2],
}

// Must match `IMWork` in shaders/intensity.metal.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct Work {
    slot: i32,
    begin: u32,
    end: u32,
    _pad: u32,
}

/// Wait for a short command buffer the host needs at once. Polling its status
/// avoids the wake-up latency of a blocking wait, which exceeds the GPU time
/// of the selection and the rows.
fn await_short(commands: &CommandBuffer) {
    let started = std::time::Instant::now();
    while commands.status().0 < MTLCommandBufferStatus::Completed.0 {
        if started.elapsed() > std::time::Duration::from_millis(5) {
            commands.waitUntilCompleted();
            return;
        }
        std::hint::spin_loop();
    }
}

/// A double as a float-float pair.
fn split(x: f64) -> [f32; 2] {
    let hi = x as f32;
    [hi, (x - f64::from(hi)) as f32]
}

/// The kernels of shaders/intensity.metal, in the order of `KERNELS`.
#[derive(Clone, Copy, PartialEq)]
enum Kernel {
    Freed,
    Slots,
    TableClear,
    TableInsert,
    ScanKeys,
    SortHigh,
    ScanGroups,
    Groups,
    DownClear,
    DownKeys,
    DownInsert,
    DownLow,
    DownIndex,
    DownPick,
    Sums,
    Refit,
    Integrate,
    Rows,
}

const KERNELS: [&str; 18] = [
    "im_freed",
    "im_slots",
    "im_table_clear",
    "im_table_insert",
    "im_scan_keys",
    "im_sort_high",
    "im_scan_groups",
    "im_groups",
    "im_down_clear",
    "im_down_keys",
    "im_down_insert",
    "im_down_low",
    "im_down_index",
    "im_down_pick",
    "im_sums",
    "im_refit_frames",
    "im_integrate",
    "im_rows",
];

/// The kernels of the brightness normalization in shaders/photometric.metal,
/// in the order of `NORMALIZE_KERNELS`.
#[derive(Clone, Copy)]
enum Normalize {
    Preprocessed,
    Clear,
    Cells,
    Means,
    Apply,
}

const NORMALIZE_KERNELS: [&str; 5] = [
    "sn_preprocessed",
    "sn_clear",
    "sn_cells",
    "sn_means",
    "sn_apply",
];

/// Cells of the coarse sphere of the brightness normalization.
const NORMALIZATION_CELLS: usize = NORMALIZATION_COLUMNS * NORMALIZATION_ROWS;

// Must match `SnParams` in shaders/photometric.metal.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct NormalizeParams {
    n: u32,
    scale: f32,
}

/// The brightness normalization of the scan, see shaders/photometric.metal.
struct Normalizer {
    pipelines: Vec<Pipeline>,
    /// The normalization cell of each point.
    point_cells: MetalBuffer,
    /// The point count of each cell.
    counts: MetalBuffer,
    sums: MetalBuffer,
    means: MetalBuffer,
    /// The bounds of the usable raw intensities.
    bounds: MetalBuffer,
}

type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
type ComputeEncoder = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;

/// Device buffers of the images, the scan and the work lists.
struct Buffers {
    slot_keys: MetalBuffer,
    headers: MetalBuffer,
    weights: MetalBuffer,
    intensity_weights: MetalBuffer,
    intensity: MetalBuffer,
    smoothed: MetalBuffer,
    image_table: MetalBuffer,
    /// Scan records in cell order.
    records: MetalBuffer,
    work: MetalBuffer,
    out: MetalBuffer,
    groups: MetalBuffer,
    updates: MetalBuffer,
    samples: MetalBuffer,
    counters: MetalBuffer,
    flags: MetalBuffer,
    freed: MetalBuffer,
    scan: MetalBuffer,
    /// Scan records in scan order.
    unsorted: MetalBuffer,
    key_lo: MetalBuffer,
    key_hi: MetalBuffer,
    sort_keys: MetalBuffer,
    sort_values: MetalBuffer,
    distances: MetalBuffer,
    chosen: MetalBuffer,
    /// What the refit decided for each work item.
    frames: MetalBuffer,
    /// Nearest point per slot of the downsampling table, and the table.
    best: MetalBuffer,
    down_table: MetalBuffer,
}

impl Buffers {
    /// Each buffer with its binding in shaders/intensity.metal. Bindings 0 and
    /// 1 are the map cells and their table.
    fn bindings(&self) -> [(&MetalBuffer, usize); 27] {
        [
            (&self.slot_keys, 2),
            (&self.headers, 3),
            (&self.weights, 4),
            (&self.intensity_weights, 5),
            (&self.intensity, 6),
            (&self.smoothed, 7),
            (&self.image_table, 8),
            (&self.records, 9),
            (&self.work, 10),
            (&self.out, 11),
            (&self.groups, 12),
            (&self.updates, 13),
            (&self.samples, 14),
            (&self.counters, 15),
            (&self.flags, 16),
            (&self.freed, 18),
            (&self.scan, 20),
            (&self.unsorted, 21),
            (&self.key_lo, 22),
            (&self.key_hi, 23),
            (&self.sort_keys, 24),
            (&self.sort_values, 25),
            (&self.distances, 26),
            (&self.chosen, 27),
            (&self.frames, 28),
            (&self.best, 29),
            (&self.down_table, 30),
        ]
    }

    /// Room for a scan of `n` points.
    fn fit_scan(&mut self, stream: &Stream, n: usize) {
        grow(&mut self.records, stream, RECORD_FLOATS * n);
        grow(&mut self.unsorted, stream, RECORD_FLOATS * n);
        grow(&mut self.groups, stream, n);
        let cap = (2 * n).max(2).next_power_of_two();
        grow(&mut self.best, stream, cap);
        grow(&mut self.down_table, stream, cap);
        for buffer in [
            &mut self.key_lo,
            &mut self.key_hi,
            &mut self.sort_keys,
            &mut self.sort_values,
            &mut self.distances,
            &mut self.chosen,
        ] {
            grow(buffer, stream, n);
        }
    }
}

/// A scan grouped on the device, whose image update waits for the host plan.
struct Staged {
    commands: CommandBuffer,
    scan: usize,
}

/// Device intensity images of the Metal multiresolution map.
pub struct MetalIntensity {
    inner: Arc<Mutex<Inner>>,
    /// Wakes the worker that plans each staged scan.
    planner: Option<(Sender<()>, JoinHandle<()>)>,
}

struct Inner {
    stream: Stream,
    pipelines: Vec<Pipeline>,
    normalizer: Normalizer,
    /// The normalization of the loaded scan. The host waits for it before it
    /// reads the scan or replaces it.
    normalizing: Option<CommandBuffer>,
    buffers: Buffers,
    sort: RadixSortBuffers,
    settings: IntensitySettings,
    resolution: f64,
    /// Pixels per image.
    pixels: usize,
    max_images: u32,
    table_capacity: u32,
    pool: ImagePool,
    /// The slot of each image and the cell of each slot, as the device holds
    /// them, for reading views without a kernel.
    slot_of: HashMap<[i32; 3], u32>,
    cell_of: Vec<Option<[i32; 3]>>,
    /// Points in the scan buffer.
    scan_len: Option<usize>,
    /// Slots of the downsampling table for the scan.
    down_cap: u32,
    /// The samples in the sample buffer.
    samples: Vec<IntensitySample>,
    staged: Option<Staged>,
    /// The last image update. The host waits for it before it reads the images
    /// or reuses their work lists.
    pending: Option<CommandBuffer>,
}

// Metal pipeline states, command buffers and buffers are thread safe, and the
// images change only behind the lock.
unsafe impl Send for Inner {}

fn grow(buffer: &mut MetalBuffer, stream: &Stream, n: usize) {
    if buffer.capacity() < n.max(1) {
        *buffer = MetalBuffer::new(stream, buffer.element_size, n.max(1).next_power_of_two());
    }
}

/// The first `n` elements of a shared buffer, after the device wrote them.
fn read<T: Pod>(buffer: &mut MetalBuffer, n: usize) -> &[T] {
    buffer.n = n;
    buffer.as_slice::<T>()
}

/// The centre of image-level voxel `cell` in metres.
fn centre(cell: [i32; 3], resolution: f64) -> Vector3<f64> {
    Vector3::new(
        (f64::from(cell[0]) + 0.5) * resolution,
        (f64::from(cell[1]) + 0.5) * resolution,
        (f64::from(cell[2]) + 0.5) * resolution,
    )
}

/// The normalization kernels of shaders/photometric.metal, which needs every
/// operation rounded as written.
fn compile_normalize(stream: &Stream) -> Vec<Pipeline> {
    let options = MTLCompileOptions::new();
    options.setMathMode(MTLMathMode::Safe);
    let library = stream
        .device
        .newLibraryWithSource_options_error(
            &NSString::from_str(shaders::PHOTOMETRIC),
            Some(&options),
        )
        .unwrap_or_else(|e| panic!("Metal normalization shader compilation failed: {e:?}"));
    NORMALIZE_KERNELS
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

fn compile(stream: &Stream, side: u32) -> Vec<Pipeline> {
    let source = format!(
        "#define IM_SIDE {side}\n{}\n{}\n{}",
        shaders::COMMON,
        shaders::MULTIRESOLUTION,
        shaders::INTENSITY
    );
    let options = MTLCompileOptions::new();
    // The float-float sums need every operation rounded as written.
    options.setMathMode(MTLMathMode::Safe);
    let library = stream
        .device
        .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&options))
        .unwrap_or_else(|e| panic!("Metal intensity shader compilation failed: {e:?}"));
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

/// Kernels encoded into one command buffer, each one seeing the writes of the
/// ones before.
struct Encoder<'a> {
    inner: &'a Inner,
    commands: CommandBuffer,
    encoder: ComputeEncoder,
    params: Params,
    first: bool,
}

impl<'a> Encoder<'a> {
    fn new(inner: &'a Inner, pose: Option<&Isometry3<f64>>) -> Self {
        let (_, _, cell_cap) = multiresolution::image_level();
        let s = &inner.settings;
        let commands = inner.stream.queue.commandBuffer().expect("command buffer");
        let encoder = commands.computeCommandEncoder().expect("compute encoder");
        let params = Params {
            n: 0,
            cell_cap,
            max_images: inner.max_images,
            image_cap: inner.table_capacity,
            pixel_size: s.pixel_size as f32,
            resolution: inner.resolution as f32,
            cos_tolerance: s.normal_tolerance_deg.to_radians().cos() as f32,
            down_cap: inner.down_cap,
            resolution_ff: split(inner.resolution),
            inverse_ff: split(inner.resolution.recip()),
            step_ff: split(s.downsample_resolution),
            _pad2: [0.0; 2],
        };
        let out = Self {
            inner,
            commands,
            encoder,
            params,
            first: true,
        };
        out.bind();
        if let Some(pose) = pose {
            let pose = Pose::new(pose);
            unsafe {
                out.encoder.setBytes_length_atIndex(
                    std::ptr::NonNull::from(&pose).cast(),
                    size_of::<Pose>(),
                    POSE_INDEX,
                );
            }
        }
        out
    }

    fn bind(&self) {
        let (cells, cell_table, _) = multiresolution::image_level();
        unsafe {
            self.encoder.setBuffer_offset_atIndex(Some(&cells), 0, 0);
            self.encoder
                .setBuffer_offset_atIndex(Some(&cell_table), 0, 1);
            for (buffer, index) in self.inner.buffers.bindings() {
                self.encoder
                    .setBuffer_offset_atIndex(Some(buffer.metal_buffer()), 0, index);
            }
        }
    }

    fn barrier(&mut self) {
        if !self.first {
            self.encoder
                .memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
        self.first = false;
    }

    /// `kernel` over `n` threads, or over `n` images for the kernels with one
    /// threadgroup per image.
    fn dispatch(&mut self, kernel: Kernel, n: usize) {
        self.barrier();
        if n == 0 {
            return;
        }
        self.params.n = n as u32;
        self.encoder
            .setComputePipelineState(&self.inner.pipelines[kernel as usize]);
        unsafe {
            self.encoder.setBytes_length_atIndex(
                std::ptr::NonNull::from(&self.params).cast(),
                size_of::<Params>(),
                PARAMS_INDEX,
            );
        }
        let threads = match kernel {
            Kernel::Sums => SUM_THREADS,
            Kernel::Integrate => IMAGE_THREADS,
            _ => 0,
        };
        if threads > 0 {
            let size = |width| MTLSize {
                width,
                height: 1,
                depth: 1,
            };
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(size(n), size(threads));
        } else {
            self.encoder
                .dispatchThreads_threadsPerThreadgroup(grid1d(n), group1d());
        }
    }

    /// Sort the first `n` points stably by the 63-bit keys of `key_hi` and
    /// `key_lo`, with the low words in `sort_keys`. The order ends in
    /// `sort_values`.
    fn sort(&mut self, n: usize) {
        let inner = self.inner;
        let b = &inner.buffers;
        self.barrier();
        dispatch_radix_sort_u32_pairs(
            &inner.stream,
            &self.encoder,
            &b.sort_keys,
            &b.sort_values,
            &inner.sort,
            n,
            0,
        );
        self.bind();
        self.dispatch(Kernel::SortHigh, n);
        self.barrier();
        dispatch_radix_sort_u32_pairs(
            &inner.stream,
            &self.encoder,
            &b.sort_keys,
            &b.sort_values,
            &inner.sort,
            n,
            0,
        );
        self.bind();
    }

    fn commit(self) -> CommandBuffer {
        self.encoder.endEncoding();
        self.commands.commit();
        self.commands
    }
}

impl Inner {
    fn wait(&mut self) {
        if let Some(cb) = self.pending.take() {
            cb.waitUntilCompleted();
        }
    }

    /// The device holds `points` for the selection and the integration.
    fn expect_scan(&self, points: &[PointXYZIT]) {
        assert_eq!(
            self.scan_len,
            Some(points.len()),
            "load_scan must put the scan on the device first"
        );
    }

    /// Put `points` into the scan buffer and start their normalization.
    fn load_scan(&mut self, points: &[PointXYZIT], normalization: Option<ScanNormalization>) {
        self.wait_normalized();
        let n = points.len();
        grow(&mut self.buffers.scan, &self.stream, n);
        self.buffers.scan.upload(&self.stream, points);
        self.buffers.fit_scan(&self.stream, n);
        grow(&mut self.normalizer.point_cells, &self.stream, n);
        if self.sort.max_elements < n {
            self.sort = RadixSortBuffers::new(&self.stream, n.next_power_of_two());
        }
        self.scan_len = Some(n);
        self.down_cap = (2 * n).max(2).next_power_of_two() as u32;
        if let Some(normalization) = normalization
            && n > 0
        {
            self.normalizing = Some(self.normalize_scan(n, normalization));
        }
    }

    /// Wait until the loaded scan holds its normalized intensities.
    fn wait_normalized(&mut self) {
        if let Some(commands) = self.normalizing.take() {
            commands.waitUntilCompleted();
        }
    }

    /// Normalize the intensities of the `n` points of the scan buffer. Each
    /// cell sums its points with atomic additions in any order.
    fn normalize_scan(&self, n: usize, normalization: ScanNormalization) -> CommandBuffer {
        let z = &self.normalizer;
        let b = &self.buffers;
        let commands = self.stream.queue.commandBuffer().expect("command buffer");
        let encoder = commands.computeCommandEncoder().expect("compute encoder");
        let params = NormalizeParams {
            n: n as u32,
            scale: normalization.scale,
        };
        unsafe {
            for (buffer, index) in [
                (&b.scan, 0),
                (&z.point_cells, 1),
                (&z.counts, 4),
                (&z.sums, 6),
                (&z.bounds, 8),
                (&z.means, 9),
            ] {
                encoder.setBuffer_offset_atIndex(Some(buffer.metal_buffer()), 0, index);
            }
            encoder.setBytes_length_atIndex(
                std::ptr::NonNull::from(&params).cast(),
                size_of::<NormalizeParams>(),
                7,
            );
        }
        let run = |kernel: Normalize, threads: usize| {
            encoder.setComputePipelineState(&z.pipelines[kernel as usize]);
            encoder.dispatchThreads_threadsPerThreadgroup(grid1d(threads), group1d());
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        };
        if normalization.preprocessed {
            run(Normalize::Preprocessed, n);
        } else {
            run(Normalize::Clear, NORMALIZATION_CELLS);
            run(Normalize::Cells, n);
            run(Normalize::Means, NORMALIZATION_CELLS);
            run(Normalize::Apply, n);
        }
        encoder.endEncoding();
        commands.commit();
        commands
    }

    /// The scan in the scan buffer, as the device holds it.
    fn loaded_scan(&mut self) -> Vec<PointXYZIT> {
        self.wait_normalized();
        let n = self.scan_len.unwrap_or(0);
        read::<PointXYZIT>(&mut self.buffers.scan, n).to_vec()
    }

    /// Plan the pool for the staged scan and start its image update.
    fn settle(&mut self) {
        let Some(staged) = self.staged.take() else {
            return;
        };
        staged.commands.waitUntilCompleted();
        let max_images = self.max_images as usize;
        let freed: Vec<u32> = read::<i32>(&mut self.buffers.freed, max_images)
            .iter()
            .enumerate()
            .filter(|&(_, &flag)| flag != 0)
            .map(|(slot, _)| slot as u32)
            .collect();
        for slot in freed {
            self.pool.release(slot);
            self.forget(slot);
        }
        let (count, valid) = {
            let counters: &[u32] = read(&mut self.buffers.counters, 2);
            (counters[0] as usize, counters[1])
        };
        let mut groups: Vec<Group> = read::<Group>(&mut self.buffers.groups, count).to_vec();
        // Cell order is the order of the records.
        groups.sort_unstable_by_key(|g| g.begin);
        let ends: Vec<u32> = groups
            .iter()
            .skip(1)
            .map(|g| g.begin)
            .chain([valid])
            .collect();
        // Plan over the voxels the map holds, as the CPU map does.
        let held: Vec<usize> = (0..groups.len())
            .filter(|&g| groups[g].found != 0)
            .collect();
        let pool_groups: Vec<PoolGroup> = held
            .iter()
            .map(|&g| PoolGroup {
                cell: groups[g].key,
                slot: (groups[g].slot >= 0).then_some(groups[g].slot as u32),
                points: (ends[g] - groups[g].begin) as usize,
            })
            .collect();
        let plan = self.pool.plan(&pool_groups, staged.scan);
        let mut slots: Vec<i32> = held.iter().map(|&g| groups[g].slot).collect();
        let mut updates: Vec<i32> = Vec::new();
        // A slot the plan evicts and assigns again gets only the assignment,
        // so no two threads of `im_slots` write its key.
        let reassigned: HashSet<u32> = plan.assigned.iter().map(|&(_, slot)| slot).collect();
        for &slot in &plan.evicted {
            self.forget(slot);
            if !reassigned.contains(&slot) {
                updates.extend_from_slice(&[slot as i32, 0, 0, 0, 0]);
            }
        }
        for &(group, slot) in &plan.assigned {
            let cell = pool_groups[group].cell;
            updates.extend_from_slice(&[slot as i32, 1, cell[0], cell[1], cell[2]]);
            slots[group] = slot as i32;
            self.slot_of.insert(cell, slot);
            self.cell_of[slot as usize] = Some(cell);
        }
        let work: Vec<Work> = held
            .iter()
            .zip(&slots)
            .filter(|(_, slot)| **slot >= 0)
            .map(|(&g, &slot)| Work {
                slot,
                begin: groups[g].begin,
                end: ends[g],
                _pad: 0,
            })
            .collect();
        if updates.is_empty() && work.is_empty() {
            return;
        }
        grow(&mut self.buffers.updates, &self.stream, updates.len());
        self.buffers.updates.upload(&self.stream, &updates);
        grow(&mut self.buffers.work, &self.stream, work.len());
        self.buffers.work.upload(&self.stream, &work);
        grow(
            &mut self.buffers.flags,
            &self.stream,
            self.pixels * work.len(),
        );
        grow(&mut self.buffers.frames, &self.stream, work.len());
        let mut encoder = Encoder::new(self, None);
        if !updates.is_empty() {
            encoder.dispatch(Kernel::Slots, updates.len() / 5 * self.pixels);
            encoder.dispatch(Kernel::TableClear, self.table_capacity as usize);
            encoder.dispatch(Kernel::TableInsert, max_images);
        }
        encoder.dispatch(Kernel::Sums, work.len());
        encoder.dispatch(Kernel::Refit, work.len());
        encoder.dispatch(Kernel::Integrate, work.len());
        let commands = encoder.commit();
        self.pending = Some(commands);
    }

    /// The image of `slot` went.
    fn forget(&mut self, slot: u32) {
        if let Some(cell) = self.cell_of[slot as usize].take() {
            self.slot_of.remove(&cell);
        }
    }

    /// Settle the staged scan and wait for every image update.
    fn ready(&mut self) {
        self.settle();
        self.wait();
    }

    /// The views of `cells`, read from the image headers. Call after `ready`.
    fn views(&mut self, cells: &[[i32; 3]]) -> Vec<Option<ImageView>> {
        let resolution = self.resolution;
        let slot_of = &self.slot_of;
        let headers: &[Header] = read(&mut self.buffers.headers, self.max_images as usize);
        cells
            .iter()
            .map(|cell| {
                let h = &headers[*slot_of.get(cell)? as usize];
                (h.observed != 0).then(|| {
                    let pair = |hi: &[f32; 3], lo: &[f32; 3]| -> Vector3<f64> {
                        Vector3::from_fn(|k, _| f64::from(hi[k]) + f64::from(lo[k]))
                    };
                    let structure = pair(&h.structure, &h.structure_lo);
                    ImageView {
                        rotation: Matrix3::from_fn(|r, c| f64::from(h.rotation[3 * r + c])),
                        centroid: centre(*cell, resolution) + pair(&h.centroid, &h.centroid_lo),
                        structure: Matrix2::new(structure.x, structure.y, structure.y, structure.z),
                    }
                })
            })
            .collect()
    }
}

impl MetalIntensity {
    /// Call after `init_map_with_mode` with the multiresolution map.
    /// `resolution` is the base resolution of the map.
    pub fn new(stream: &Stream, settings: IntensitySettings, resolution: f64) -> Self {
        assert!(
            multiresolution::is_active(),
            "Metal intensity images need the multiresolution map"
        );
        // An image covers the voxel seen along its normal, at most its diagonal.
        let side = (3f64.sqrt() * resolution / settings.pixel_size).ceil() as u32 + 2;
        let pixels = (side * side) as usize;
        let images = settings.max_images.max(1);
        let table_capacity = (2 * settings.max_images).max(2).next_power_of_two() as u32;
        let new = |element, n| MetalBuffer::new(stream, element, n);
        let mut buffers = Buffers {
            slot_keys: new(16, images),
            headers: new(HEADER_BYTES, images),
            weights: new(4, pixels * images),
            intensity_weights: new(4, pixels * images),
            intensity: new(4, pixels * images),
            smoothed: new(4, pixels * images),
            image_table: new(4, table_capacity as usize),
            records: new(4, 1),
            work: new(size_of::<Work>(), 1),
            out: new(4, 1),
            groups: new(size_of::<Group>(), 1),
            updates: new(4, 1),
            samples: new(4, 1),
            counters: new(4, 4),
            flags: new(4, pixels),
            freed: new(4, images),
            scan: new(size_of::<PointXYZIT>(), 1),
            unsorted: new(4, 1),
            key_lo: new(4, 1),
            key_hi: new(4, 1),
            sort_keys: new(4, 1),
            sort_values: new(4, 1),
            distances: new(8, 1),
            chosen: new(1, 1),
            frames: new(16, 1),
            best: new(16, 2),
            down_table: new(4, 2),
        };
        buffers.slot_keys.upload(stream, &vec![[0i32; 4]; images]);
        buffers
            .image_table
            .upload(stream, &vec![0u32; table_capacity as usize]);
        let inner = Inner {
            stream: Stream {
                device: stream.device.clone(),
                queue: stream.queue.clone(),
            },
            pipelines: compile(stream, side),
            normalizer: Normalizer {
                pipelines: compile_normalize(stream),
                point_cells: new(4, 1),
                counts: new(4, NORMALIZATION_CELLS),
                sums: new(4, NORMALIZATION_CELLS),
                means: new(4, NORMALIZATION_CELLS),
                bounds: new(4, 2),
            },
            normalizing: None,
            buffers,
            sort: RadixSortBuffers::new(stream, 1),
            settings,
            resolution,
            pixels,
            max_images: settings.max_images as u32,
            table_capacity,
            pool: ImagePool::new(settings.max_images),
            slot_of: HashMap::new(),
            cell_of: vec![None; images],
            scan_len: None,
            down_cap: 2,
            samples: Vec::new(),
            staged: None,
            pending: None,
        };
        let inner = Arc::new(Mutex::new(inner));
        let (wake, woken) = channel::<()>();
        let shared = Arc::clone(&inner);
        let worker = std::thread::Builder::new()
            .name("metal-intensity".into())
            .spawn(move || {
                while woken.recv().is_ok() {
                    shared.lock().unwrap_or_else(|e| e.into_inner()).settle();
                }
            })
            .expect("Metal intensity worker");
        Self {
            inner,
            planner: Some((wake, worker)),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn image_count(&self) -> usize {
        let mut inner = self.lock();
        inner.settle();
        inner.pool.len()
    }

    /// Put the full scan of this registration on the device. The selection
    /// and the integration of the scan both read it from there. With
    /// `normalization`, the device brings the intensities of its copy onto
    /// the 0..1 scale as `pelorus_localmap::normalize_scan_intensity` does,
    /// and `points` keeps the raw ones.
    pub fn load_scan(
        &mut self,
        _stream: &Stream,
        points: &[PointXYZIT],
        normalization: Option<ScanNormalization>,
    ) {
        let mut inner = self.lock();
        // The grouping of the scan before reads the buffer this one rewrites.
        inner.settle();
        inner.load_scan(points, normalization);
    }

    /// The scan `load_scan` put on the device, as the device holds it.
    pub fn loaded_scan(&mut self, _stream: &Stream) -> Vec<PointXYZIT> {
        self.lock().loaded_scan()
    }

    /// Update the images with the scan `load_scan` holds, after the map took it. The
    /// device groups the scan without waiting for the map, and the worker
    /// starts the update once the groups are there.
    pub fn integrate(
        &mut self,
        _stream: &Stream,
        points: &[PointXYZIT],
        pose: &Isometry3<f64>,
        scan: usize,
    ) {
        let mut guard = self.lock();
        let inner = &mut *guard;
        // The update of the scan before reads the records this one rewrites.
        inner.ready();
        inner.expect_scan(points);
        let n = points.len();
        inner.buffers.counters.n = 4;
        inner.buffers.counters.as_slice_mut::<u32>().fill(0);
        let max_images = inner.max_images as usize;
        let table_capacity = inner.table_capacity as usize;
        let mut encoder = Encoder::new(inner, Some(pose));
        // Images of cells the map evicted go, then the scan is grouped by
        // cell and each group learns whether the map holds its cell and which
        // image it has.
        encoder.dispatch(Kernel::Freed, max_images);
        encoder.dispatch(Kernel::TableClear, table_capacity);
        encoder.dispatch(Kernel::TableInsert, max_images);
        encoder.dispatch(Kernel::ScanKeys, n);
        if n > 0 {
            encoder.sort(n);
        }
        encoder.dispatch(Kernel::ScanGroups, n);
        encoder.dispatch(Kernel::Groups, n);
        let commands = encoder.commit();
        inner.staged = Some(Staged { commands, scan });
        drop(guard);
        if let Some((wake, _)) = &self.planner {
            // Without the worker the next call plans the scan.
            let _ = wake.send(());
        }
    }

    /// The image views of `cells`, as `IVoxHashMap::intensity_view`.
    pub fn views(&mut self, _stream: &Stream, cells: &[[i32; 3]]) -> Vec<Option<ImageView>> {
        let mut inner = self.lock();
        inner.ready();
        inner.views(cells)
    }

    /// Points for photometric rows, as `IVoxHashMap::sample_intensity`. The
    /// device downsamples the scan for the selection.
    pub fn sample(
        &mut self,
        _stream: &Stream,
        points: &[PointXYZIT],
        pose: &Isometry3<f64>,
    ) -> Vec<IntensitySample> {
        let mut guard = self.lock();
        let inner = &mut *guard;
        if inner.settings.voxels == 0 {
            return Vec::new();
        }
        // The image update runs ahead of the downsampling on the queue, if the
        // worker has not started it yet.
        inner.settle();
        inner.expect_scan(points);
        let n = points.len();
        let down_cap = inner.down_cap as usize;
        let mut encoder = Encoder::new(inner, None);
        encoder.dispatch(Kernel::DownClear, down_cap);
        for kernel in [
            Kernel::DownKeys,
            Kernel::DownInsert,
            Kernel::DownLow,
            Kernel::DownIndex,
            Kernel::DownPick,
        ] {
            encoder.dispatch(kernel, n);
        }
        await_short(&encoder.commit());
        inner.wait();
        let down: Vec<usize> = read::<u8>(&mut inner.buffers.chosen, n)
            .iter()
            .enumerate()
            .filter(|&(_, &chosen)| chosen != 0)
            .map(|(index, _)| index)
            .collect();
        // The intensities are the ones the device holds, normalized there or
        // on the host. The scan buffer is shared memory, so reading them
        // copies nothing from the device.
        inner.wait_normalized();
        let scan: &[PointXYZIT] = read(&mut inner.buffers.scan, n);
        let intensities: Vec<f32> = down.iter().map(|&i| scan[i].intensity).collect();
        let candidates =
            IntensityCandidates::from_device(inner.resolution, points, pose, &down, &intensities);
        let cells: Vec<[i32; 3]> = candidates.cells().collect();
        let views = inner.views(&cells);
        candidates.select(&inner.settings, &views)
    }

    /// The weighted photometric row of each sample, as `IVoxHashMap::photometric_row`.
    pub fn rows(
        &mut self,
        _stream: &Stream,
        samples: &[IntensitySample],
        pose: &Isometry3<f64>,
    ) -> Vec<Option<PhotometricResidual>> {
        let mut guard = self.lock();
        let inner = &mut *guard;
        inner.settle();
        if samples.is_empty() {
            return Vec::new();
        }
        // The samples of a scan go up once for all filter iterations.
        let same = inner.samples.len() == samples.len()
            && inner
                .samples
                .iter()
                .zip(samples)
                .all(|(a, b)| a.point == b.point && a.intensity == b.intensity);
        if !same {
            let input: Vec<f32> = samples
                .iter()
                .flat_map(|sample| {
                    let p = sample.point.coords.map(split);
                    [p.x[0], p.y[0], p.z[0], p.x[1], p.y[1], p.z[1]]
                })
                .collect();
            grow(&mut inner.buffers.samples, &inner.stream, input.len());
            inner.buffers.samples.upload(&inner.stream, &input);
            inner.samples = samples.to_vec();
        }
        grow(
            &mut inner.buffers.out,
            &inner.stream,
            ROW_FLOATS * samples.len(),
        );
        let mut encoder = Encoder::new(inner, Some(pose));
        encoder.dispatch(Kernel::Rows, samples.len());
        await_short(&encoder.commit());
        inner.wait();
        // The kernel samples the image. The robust weight follows here as in
        // `IntensityImage::weighted_row`.
        let s = inner.settings;
        let inv = s.pixel_size.recip();
        read::<f32>(&mut inner.buffers.out, ROW_FLOATS * samples.len())
            .chunks(ROW_FLOATS)
            .zip(samples)
            .map(|(r, sample)| {
                (r[0] != 0.0).then(|| {
                    let at = |k: usize| f64::from(r[k]);
                    let tangent_x = Vector3::new(at(4), at(5), at(6));
                    let tangent_y = Vector3::new(at(7), at(8), at(9));
                    let gradient = -(tangent_x * at(2) + tangent_y * at(3)) * inv;
                    let residual = (sample.intensity - at(1)) * s.weight;
                    let weight = (s.huber / residual.abs().max(s.huber)).sqrt();
                    PhotometricResidual {
                        residual: residual * weight,
                        gradient: gradient * (s.weight * weight),
                    }
                })
            })
            .collect()
    }
}

impl Drop for MetalIntensity {
    fn drop(&mut self) {
        if let Some((wake, worker)) = self.planner.take() {
            drop(wake);
            let _ = worker.join();
        }
        let mut inner = self.lock();
        if let Some(staged) = inner.staged.take() {
            staged.commands.waitUntilCompleted();
        }
        inner.wait();
        inner.wait_normalized();
    }
}
