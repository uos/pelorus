//! Photometric intensity images on the WebGPU device.
//!
//! The images belong to the image-level cells of the CPU map, as
//! `IVoxHashMap::holds_image_voxel` reports them. The full scan goes to the
//! device once. The device groups it by image-level cell for the integration
//! and downsamples it for the selection. The host keeps the pool bookkeeping of
//! the CPU reference (`ImagePool`), which needs only the groups of the scan and
//! the map. The device fits the plane frames, updates the pixels, serves the
//! views for the selection and computes the photometric rows.
//!
//! Each scan awaits the groups once for the integration and the downsampling
//! once for the selection. The views of the images a scan updated read back
//! with its integration and are awaited by the next selection, when the device
//! has long finished them. The rows read back with the correspondences of the
//! filter iteration. Every readback is awaited, none blocks a browser.
//!
//! Cells are kept in absolute image-level coordinates: the current cell plus
//! the cells the map moved by in total. The device works on coordinates local
//! to each cell, so recentering the map changes nothing on the device.

use crate::Buffer;
use crate::normalize::ScanNormalizer;
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use nalgebra::{Isometry3, Matrix2, Matrix3, Vector3};
use pelorus_core::PointXYZIT;
use pelorus_localmap::{
    IVoxHashMap, ImagePool, ImageView, IntensityCandidates, IntensitySample, IntensitySettings,
    PhotometricResidual, PoolGroup, ScanNormalization,
};
use std::collections::HashMap;

const SHADER: &str = concat!(include_str!("intensity.wgsl"), include_str!("radix.wgsl"));
const WORKGROUP: u32 = 64;
const HEADER: usize = 84;
const RECORD: usize = 8;
const VIEW: usize = 32;
const SAMPLE: usize = 8;
const ROW: usize = 9;
// Words per scan point: x, y, z, image weight and raw intensity.
const SCAN: usize = 5;
// Words per point of the downsampling: voxel and f64 squared distance.
const DOWN: usize = 5;
// Elements per workgroup of the radix sort.
const TILE: u32 = 1024;
// The workgroups of one dispatch dimension WebGPU guarantees.
const MAX_GROUPS: u32 = 65535;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    pixel_size: [f32; 2],
    inverse_pixel: [f32; 2],
    resolution: [f32; 2],
    cos_tolerance: [f32; 2],
    weight: [f32; 2],
    huber: [f32; 2],
    count: u32,
    // Always zero. The shader uses it to keep operations from fusing.
    zero: u32,
    table_mask: u32,
    padding: u32,
}

/// A lidar pose in the map as double-floats, see `Pose` in the shader.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Pose {
    words: [f32; 24],
    shift: [i32; 4],
    inverse: [f32; 4],
}

impl Pose {
    fn new(pose: &Isometry3<f64>, shift: [i32; 3], resolution: f64) -> Self {
        let rotation = pose.rotation.to_rotation_matrix();
        let mut words = [0.0; 24];
        for r in 0..3 {
            for c in 0..3 {
                let [hi, lo] = split(rotation[(r, c)]);
                words[2 * (3 * r + c)] = hi;
                words[2 * (3 * r + c) + 1] = lo;
            }
            let [hi, lo] = split(pose.translation.vector[r]);
            words[18 + 2 * r] = hi;
            words[19 + 2 * r] = lo;
        }
        let [hi, lo] = split(resolution.recip());
        Self {
            words,
            shift: [shift[0], shift[1], shift[2], 0],
            inverse: [hi, lo, 0.0, 0.0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScanParams {
    count: u32,
    table_mask: u32,
    tiles: u32,
    shift: u32,
    resolution: f32,
    padding: [u32; 3],
}

/// An f64 as a double-float: the value rounded to f32 and the f32 remainder.
fn split(x: f64) -> [f32; 2] {
    let hi = x as f32;
    [hi, (x - f64::from(hi)) as f32]
}

fn join(hi: f32, lo: f32) -> f64 {
    f64::from(hi) + f64::from(lo)
}

fn hash_cell(key: [i32; 3]) -> u32 {
    let mut h = (key[0] as u32)
        .wrapping_mul(73856093)
        .wrapping_add((key[1] as u32).wrapping_mul(471943))
        .wrapping_add((key[2] as u32).wrapping_mul(83492791));
    h = (h ^ (h >> 16)).wrapping_mul(0x85ebca6b);
    h = (h ^ (h >> 13)).wrapping_mul(0xc2b2ae35);
    h ^ (h >> 16)
}

/// Words of a readback, unaligned as browsers map them.
fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_ne_bytes(*b))
        .collect()
}

/// A readback on its way from the device.
pub(crate) struct Pending {
    buffer: wgpu::Buffer,
    bytes: u64,
    receiver: futures_channel::oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

/// Copy `copies` of (source, bytes) one after the other into `readback`,
/// submit `encoder` and start mapping the result. Nothing waits for it.
pub(crate) fn start_readback(
    queue: &wgpu::Queue,
    mut encoder: wgpu::CommandEncoder,
    copies: &[(&wgpu::Buffer, u64)],
    readback: &wgpu::Buffer,
) -> Pending {
    let mut at = 0;
    for &(source, bytes) in copies {
        if bytes > 0 {
            encoder.copy_buffer_to_buffer(source, 0, readback, at, bytes);
        }
        at += bytes;
    }
    queue.submit([encoder.finish()]);
    let (sender, receiver) = futures_channel::oneshot::channel();
    readback
        .slice(..at.max(4))
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
    Pending {
        buffer: readback.clone(),
        bytes: at.max(4),
        receiver,
    }
}

/// Await a readback. Never blocks the browser event loop.
pub(crate) async fn finish_readback(device: &wgpu::Device, pending: Pending) -> Result<Vec<u32>> {
    // Browser callbacks are driven by its event loop. Only native runs poll.
    #[cfg(not(target_arch = "wasm32"))]
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(30)),
        })
        .context("waiting for WebGPU")?;
    #[cfg(target_arch = "wasm32")]
    let _ = device;
    pending
        .receiver
        .await
        .context("WebGPU readback cancelled")?
        .context("WebGPU readback")?;
    let slice = pending.buffer.slice(..pending.bytes);
    let out = words(
        &slice
            .get_mapped_range()
            .context("mapping the WebGPU readback")?,
    );
    pending.buffer.unmap();
    Ok(out)
}

struct Pipelines {
    integrate: wgpu::ComputePipeline,
    views: wgpu::ComputePipeline,
    rows: wgpu::ComputePipeline,
    down_keys: wgpu::ComputePipeline,
    down_insert: wgpu::ComputePipeline,
    down_nearest: [wgpu::ComputePipeline; 3],
    down_mark: wgpu::ComputePipeline,
    group_keys: wgpu::ComputePipeline,
    group_insert: wgpu::ComputePipeline,
    group_ids: wgpu::ComputePipeline,
    group_pairs: wgpu::ComputePipeline,
    group_records: wgpu::ComputePipeline,
    radix_histogram: wgpu::ComputePipeline,
    radix_prefix: wgpu::ComputePipeline,
    radix_scatter: wgpu::ComputePipeline,
}

/// What the selection needs of an image, with the centroid from the corner of
/// its cell.
#[derive(Clone, Copy)]
struct LocalView {
    rotation: Matrix3<f64>,
    centroid: Vector3<f64>,
    structure: Matrix2<f64>,
}

/// The scan on the device.
struct Scan {
    len: usize,
    // Entries of the hash tables of its kernels.
    capacity: usize,
    // Bits of the first and last point, to tell scans apart.
    ends: [u32; 8],
    // Selection candidates while the device downsamples.
    candidates: Option<Pending>,
    // The index of the point nearest the centre of each downsampling voxel.
    down: Option<Vec<usize>>,
    // Whether the device normalized the intensities of the scan.
    normalized: bool,
    // The intensity on 0..1 the device normalized for each point, once read back.
    intensities: Option<Vec<f32>>,
}

fn scan_ends(points: &[PointXYZIT]) -> [u32; 8] {
    let bits = |p: Option<&PointXYZIT>| {
        p.map_or([0; 4], |p| [p.x, p.y, p.z, p.intensity].map(f32::to_bits))
    };
    let [a, b] = [bits(points.first()), bits(points.last())];
    [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
}

/// Scratch buffers of the scan kernels.
struct ScanBuffers {
    points: Buffer,
    keys: Buffer,
    table: Buffer,
    entry_of: Buffer,
    best: Buffer,
    down_input: Buffer,
    chosen: Buffer,
    groups: Buffer,
    sort: [Buffer; 2],
    histogram: Buffer,
    group_readback: Buffer,
}

/// A dispatch with the bindings it owns: pipeline, bindings and workgroups.
type Step<'a> = (&'a wgpu::ComputePipeline, Vec<(u32, &'a wgpu::Buffer)>, u32);

/// One dispatch: pipeline, bindings and workgroups.
struct Dispatch<'a> {
    pipeline: &'a wgpu::ComputePipeline,
    buffers: &'a [(u32, &'a wgpu::Buffer)],
    groups: u32,
}

/// The intensity images of one odometer on its WebGPU device.
pub(crate) struct Images {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: Pipelines,
    settings: IntensitySettings,
    resolution: f64,
    pool: ImagePool,
    // Absolute cell of each slot's image, and the slot of each cell.
    cells: Vec<Option<[i32; 3]>>,
    index: HashMap<[i32; 3], u32>,
    table_entries: Vec<[i32; 4]>,
    table_dirty: bool,
    params: Params,
    // One parameter block per kernel family, so that one submission can
    // dispatch several with their own counts.
    params_integrate: wgpu::Buffer,
    params_views: wgpu::Buffer,
    params_rows: wgpu::Buffer,
    // The scan parameters of each radix pass, by bit offset of its digit.
    scan_params: [wgpu::Buffer; 4],
    pose_rows: wgpu::Buffer,
    pose_group: wgpu::Buffer,
    headers: wgpu::Buffer,
    pixels: wgpu::Buffer,
    table: wgpu::Buffer,
    records: Buffer,
    work: Buffer,
    pixel_of: Buffer,
    view_slots: Buffer,
    view_out: Buffer,
    samples: Buffer,
    sample_count: usize,
    row_out: Buffer,
    readback: Buffer,
    scan_buffers: ScanBuffers,
    normalizer: ScanNormalizer,
    scan: Option<Scan>,
    // The views of each slot as the last integration left them, and the
    // views of an integration still on their way.
    view_cache: Vec<Option<LocalView>>,
    pending_views: Option<(Vec<u32>, Pending)>,
    // Groups the readback of the grouping expects at most.
    expected_groups: usize,
    // Scans the host downsampled since the device could not decide them.
    host_downsampled: usize,
}

impl Images {
    /// Images of `settings` in cells of edge `resolution`, the image level of the map.
    pub(crate) async fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        settings: IntensitySettings,
        resolution: f64,
    ) -> Result<Self> {
        ensure!(
            resolution.is_finite()
                && resolution > 0.0
                && settings.pixel_size > 0.0
                && settings.downsample_resolution > 0.0,
            "invalid intensity image geometry"
        );
        // An image covers the cell seen along its normal, at most its diagonal.
        let side = (3f64.sqrt() * resolution / settings.pixel_size).ceil() as u32 + 2;
        let pixels = side * side;
        let scratch = (2 * pixels).max(9 * WORKGROUP);
        let limits = device.limits();
        let shared = scratch * 8 + pixels * 4 + 16;
        ensure!(
            shared <= limits.max_compute_workgroup_storage_size,
            "intensity images of {side} pixels a side need {shared} bytes of workgroup memory, limit is {}",
            limits.max_compute_workgroup_storage_size
        );
        let max_images = settings.max_images.max(1);
        let pixel_bytes = u64::from(pixels) * 16 * max_images as u64;
        let maximum = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        ensure!(
            pixel_bytes <= maximum,
            "{max_images} intensity images need {pixel_bytes} bytes, limit is {maximum}"
        );
        let source = format!(
            "const SIDE: u32 = {side}u;\nconst PIXELS: u32 = {pixels}u;\nconst PER_THREAD: u32 = {}u;\nconst SCRATCH: u32 = {scratch}u;\n{SHADER}",
            pixels.div_ceil(WORKGROUP)
        );
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Pelorus intensity"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipelines = Pipelines {
            integrate: pipeline("integrate"),
            views: pipeline("views"),
            rows: pipeline("rows"),
            down_keys: pipeline("down_keys"),
            down_insert: pipeline("down_insert"),
            down_nearest: [
                pipeline("down_nearest_high"),
                pipeline("down_nearest_low"),
                pipeline("down_nearest_index"),
            ],
            down_mark: pipeline("down_mark"),
            group_keys: pipeline("group_keys"),
            group_insert: pipeline("group_insert"),
            group_ids: pipeline("group_ids"),
            group_pairs: pipeline("group_pairs"),
            group_records: pipeline("group_records"),
            radix_histogram: pipeline("radix_histogram"),
            radix_prefix: pipeline("radix_prefix"),
            radix_scatter: pipeline("radix_scatter"),
        };
        if let Some(error) = scope.pop().await {
            anyhow::bail!("WebGPU intensity pipeline: {error}");
        }
        use wgpu::BufferUsages as U;
        let fixed = |label, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };
        let uniform = |label, size: usize| fixed(label, size as u64, U::UNIFORM | U::COPY_DST);
        let table_capacity = (2 * max_images).next_power_of_two();
        let params = Params {
            pixel_size: split(settings.pixel_size),
            inverse_pixel: split(settings.pixel_size.recip()),
            resolution: split(resolution),
            cos_tolerance: split(settings.normal_tolerance_deg.to_radians().cos()),
            weight: split(settings.weight),
            huber: split(settings.huber),
            table_mask: table_capacity as u32 - 1,
            ..Params::zeroed()
        };
        let scratch = |usage| Buffer::new(device, usage);
        let images = Self {
            params_integrate: uniform("Pelorus intensity integration", size_of::<Params>()),
            params_views: uniform("Pelorus intensity views", size_of::<Params>()),
            params_rows: uniform("Pelorus intensity rows", size_of::<Params>()),
            scan_params: std::array::from_fn(|_| {
                uniform("Pelorus intensity scan", size_of::<ScanParams>())
            }),
            pose_rows: uniform("Pelorus intensity row pose", size_of::<Pose>()),
            pose_group: uniform("Pelorus intensity scan pose", size_of::<Pose>()),
            headers: fixed(
                "Pelorus intensity headers",
                (HEADER * 4 * max_images) as u64,
                U::STORAGE,
            ),
            pixels: fixed("Pelorus intensity pixels", pixel_bytes, U::STORAGE),
            table: fixed(
                "Pelorus intensity table",
                (table_capacity * 16) as u64,
                U::STORAGE | U::COPY_DST,
            ),
            records: scratch(U::STORAGE),
            work: scratch(U::STORAGE | U::COPY_DST),
            pixel_of: scratch(U::STORAGE),
            view_slots: scratch(U::STORAGE | U::COPY_DST),
            view_out: scratch(U::STORAGE | U::COPY_SRC),
            samples: scratch(U::STORAGE | U::COPY_DST),
            sample_count: 0,
            row_out: scratch(U::STORAGE | U::COPY_SRC),
            readback: scratch(U::MAP_READ | U::COPY_DST),
            scan_buffers: ScanBuffers {
                points: scratch(U::STORAGE | U::COPY_DST | U::COPY_SRC),
                keys: scratch(U::STORAGE),
                table: scratch(U::STORAGE | U::COPY_DST),
                entry_of: scratch(U::STORAGE),
                best: scratch(U::STORAGE | U::COPY_DST),
                down_input: scratch(U::STORAGE | U::COPY_DST),
                chosen: scratch(U::STORAGE | U::COPY_SRC | U::COPY_DST),
                groups: scratch(U::STORAGE | U::COPY_SRC | U::COPY_DST),
                sort: [scratch(U::STORAGE), scratch(U::STORAGE)],
                histogram: scratch(U::STORAGE),
                group_readback: scratch(U::MAP_READ | U::COPY_DST),
            },
            normalizer: ScanNormalizer::new(device, queue).await?,
            scan: None,
            view_cache: vec![None; max_images],
            pending_views: None,
            expected_groups: 4096,
            host_downsampled: 0,
            device: device.clone(),
            queue: queue.clone(),
            pipelines,
            settings,
            resolution,
            pool: ImagePool::new(max_images),
            cells: vec![None; max_images],
            index: HashMap::new(),
            table_entries: vec![[0; 4]; table_capacity],
            table_dirty: true,
            params,
        };
        for buffer in [
            &images.params_integrate,
            &images.params_views,
            &images.params_rows,
        ] {
            images.write_params(buffer, 0);
        }
        Ok(images)
    }

    pub(crate) fn image_count(&self) -> usize {
        self.pool.len()
    }

    fn remove(&mut self, slot: u32) {
        if let Some(cell) = self.cells[slot as usize].take() {
            self.index.remove(&cell);
            self.table_dirty = true;
        }
        self.view_cache[slot as usize] = None;
    }

    fn upload_table(&mut self) {
        if !self.table_dirty {
            return;
        }
        let mask = self.table_entries.len() - 1;
        self.table_entries.fill([0; 4]);
        for (&cell, &slot) in &self.index {
            let mut entry = hash_cell(cell) as usize & mask;
            while self.table_entries[entry][3] != 0 {
                entry = (entry + 1) & mask;
            }
            self.table_entries[entry] = [cell[0], cell[1], cell[2], slot as i32 + 1];
        }
        self.queue
            .write_buffer(&self.table, 0, bytemuck::cast_slice(&self.table_entries));
        self.table_dirty = false;
    }

    fn bind(
        &self,
        pipeline: &wgpu::ComputePipeline,
        buffers: &[(u32, &wgpu::Buffer)],
    ) -> wgpu::BindGroup {
        let entries: Vec<_> = buffers
            .iter()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: *binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Pelorus intensity"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        })
    }

    /// Record `dispatches` in order into one compute pass of `encoder`.
    fn record(&self, encoder: &mut wgpu::CommandEncoder, dispatches: &[Dispatch<'_>]) {
        let groups: Vec<wgpu::BindGroup> = dispatches
            .iter()
            .map(|d| self.bind(d.pipeline, d.buffers))
            .collect();
        let mut pass = encoder.begin_compute_pass(&Default::default());
        for (dispatch, group) in dispatches.iter().zip(&groups) {
            pass.set_pipeline(dispatch.pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(dispatch.groups, 1, 1);
        }
    }

    fn write_params(&self, buffer: &wgpu::Buffer, count: u32) {
        let params = Params {
            count,
            ..self.params
        };
        self.queue
            .write_buffer(buffer, 0, bytemuck::bytes_of(&params));
    }

    fn holds_scan(&self, points: &[PointXYZIT]) -> bool {
        self.scan
            .as_ref()
            .is_some_and(|scan| scan.len == points.len() && scan.ends == scan_ends(points))
    }

    /// Upload the full scan and start its downsampling for the selection.
    pub(crate) fn prepare(&mut self, points: &[PointXYZIT]) -> Result<()> {
        if !self.holds_scan(points) {
            self.upload(points, None)?;
        }
        self.start_downsampling();
        Ok(())
    }

    /// Upload the full scan with raw intensities and bring them onto the 0..1
    /// scale of photometric registration on the device, as
    /// `pelorus_localmap::normalize_scan_intensity` does. A later
    /// [`prepare`](Self::prepare) or integration of the same raw scan uses
    /// the normalized one. Nothing waits for the device.
    pub(crate) fn load_normalized(
        &mut self,
        points: &[PointXYZIT],
        normalization: ScanNormalization,
    ) -> Result<()> {
        self.upload(points, Some(normalization))
    }

    /// Upload the full scan in the lidar frame, as the images and the selection
    /// take it. With `normalization`, the intensities go up raw and the
    /// device normalizes them.
    fn upload(
        &mut self,
        points: &[PointXYZIT],
        normalization: Option<ScanNormalization>,
    ) -> Result<()> {
        let n = points.len();
        ensure!(
            n.div_ceil(WORKGROUP as usize) <= MAX_GROUPS as usize,
            "a scan of {n} points exceeds the WebGPU dispatch limit"
        );
        // The weight and raw intensity of MapPoint::new, zero weight where it
        // rejects the point. The voxel and squared distance of
        // IntensityCandidates::new, so the device chooses exactly the points
        // the CPU does.
        let mut host: Vec<f32> = Vec::with_capacity(n * SCAN);
        let downsample = self.settings.voxels > 0;
        let mut down: Vec<u32> = Vec::with_capacity(if downsample { n * DOWN } else { 0 });
        let step = self.settings.downsample_resolution;
        for p in points {
            let local = Vector3::new(f64::from(p.x), f64::from(p.y), f64::from(p.z));
            let range = local.norm();
            let weight = if range.is_finite() && range != 0.0 {
                (1.0 / range).min(0.5) as f32
            } else {
                0.0
            };
            let intensity = if normalization.is_some() {
                p.intensity
            } else if p.intensity.is_finite() && p.intensity >= 0.0 {
                p.intensity * 255.0
            } else {
                -1.0
            };
            host.extend_from_slice(&[p.x, p.y, p.z, weight, intensity]);
            if !downsample {
                continue;
            }
            if !local.iter().all(|v| v.is_finite()) {
                down.extend_from_slice(&[0, 0, 0, u32::MAX, u32::MAX]);
                continue;
            }
            let cell = local.map(|v| (v / step).floor());
            let distance = (local - (cell + Vector3::repeat(0.5)) * step).norm_squared();
            let bits = distance.to_bits();
            down.extend_from_slice(&[
                cell.x as i32 as u32,
                cell.y as i32 as u32,
                cell.z as i32 as u32,
                (bits >> 32) as u32,
                bits as u32,
            ]);
        }
        let capacity = (2 * n).next_power_of_two().max(64);
        let tiles = (n as u32).div_ceil(TILE).max(1);
        let device = &self.device;
        let b = &mut self.scan_buffers;
        let words = |count: usize| (count.max(1) * 4) as u64;
        b.points.reserve(device, words(host.len()))?;
        b.keys.reserve(device, words(3 * n))?;
        b.table.reserve(device, words(capacity))?;
        b.entry_of.reserve(device, words(n))?;
        b.best.reserve(device, words(3 * capacity))?;
        b.down_input.reserve(device, words(DOWN * n))?;
        b.chosen.reserve(device, words(1 + n.div_ceil(32)))?;
        b.groups.reserve(device, words(1 + 4 * n))?;
        b.sort[0].reserve(device, words(2 * n))?;
        b.sort[1].reserve(device, words(2 * n))?;
        b.histogram.reserve(device, words(256 * tiles as usize))?;
        self.records.reserve(device, words(n * RECORD))?;
        self.pixel_of.reserve(device, words(n))?;
        if n > 0 {
            self.queue
                .write_buffer(&b.points.raw, 0, bytemuck::cast_slice(&host));
        }
        if !down.is_empty() {
            self.queue
                .write_buffer(&b.down_input.raw, 0, bytemuck::cast_slice(&down));
        }
        for (pass, buffer) in self.scan_params.iter().enumerate() {
            let params = ScanParams {
                count: n as u32,
                table_mask: capacity as u32 - 1,
                tiles,
                shift: 8 * pass as u32,
                resolution: self.resolution as f32,
                padding: [0; 3],
            };
            self.queue
                .write_buffer(buffer, 0, bytemuck::bytes_of(&params));
        }
        if let Some(normalization) = normalization {
            let mut encoder = self.device.create_command_encoder(&Default::default());
            self.normalizer
                .encode(&mut encoder, &b.points.raw, n, normalization)?;
            self.queue.submit([encoder.finish()]);
        }
        self.scan = Some(Scan {
            len: n,
            capacity,
            ends: scan_ends(points),
            candidates: None,
            down: (n == 0 || self.settings.voxels == 0).then(Vec::new),
            normalized: normalization.is_some() && n > 0,
            intensities: None,
        });
        Ok(())
    }

    /// Start to downsample the uploaded scan on the device, unless it is
    /// under way or done. See `down_keys` in the shader.
    fn start_downsampling(&mut self) {
        let Some(scan) = &self.scan else {
            return;
        };
        if scan.down.is_some() || scan.candidates.is_some() {
            return;
        }
        let (n, capacity) = (scan.len, scan.capacity);
        let b = &self.scan_buffers;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let chosen_bytes = ((1 + n.div_ceil(32)) * 4) as u64;
        // The selection reads the intensities the device normalized.
        let intensity_bytes = if scan.normalized { (n * 4) as u64 } else { 0 };
        encoder.clear_buffer(&b.table.raw, 0, Some((capacity * 4) as u64));
        encoder.clear_buffer(&b.best.raw, 0, Some((3 * capacity * 4) as u64));
        encoder.clear_buffer(&b.chosen.raw, 0, Some(chosen_bytes));
        let common = [
            (0, &self.params_rows),
            (12, &b.points.raw),
            (13, &b.keys.raw),
            (14, &b.table.raw),
            (15, &b.entry_of.raw),
            (16, &b.best.raw),
            (17, &b.down_input.raw),
            (18, &b.chosen.raw),
            (21, &self.scan_params[0]),
        ];
        let p = &self.pipelines;
        let groups = (n as u32).div_ceil(WORKGROUP);
        let steps: [(&wgpu::ComputePipeline, &[u32]); 6] = [
            (&p.down_keys, &[13, 15, 17, 21]),
            (&p.down_insert, &[13, 14, 15, 18, 21]),
            (&p.down_nearest[0], &[15, 16, 17, 21]),
            (&p.down_nearest[1], &[15, 16, 17, 21]),
            (&p.down_nearest[2], &[15, 16, 17, 21]),
            (&p.down_mark, &[15, 16, 18, 21]),
        ];
        let layouts: Vec<Vec<(u32, &wgpu::Buffer)>> =
            steps.iter().map(|(_, used)| pick(&common, used)).collect();
        let dispatches: Vec<Dispatch<'_>> = steps
            .iter()
            .zip(&layouts)
            .map(|((pipeline, _), buffers)| Dispatch {
                pipeline,
                buffers,
                groups,
            })
            .collect();
        self.record(&mut encoder, &dispatches);
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Pelorus intensity candidates"),
            size: chosen_bytes + intensity_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pending = start_readback(
            &self.queue,
            encoder,
            &[
                (&b.chosen.raw, chosen_bytes),
                (self.normalizer.normalized(), intensity_bytes),
            ],
            &readback,
        );
        if let Some(scan) = &mut self.scan {
            scan.candidates = Some(pending);
        }
    }

    /// Take the views of the last integration into the cache.
    async fn receive_views(&mut self) -> Result<()> {
        let Some((slots, pending)) = self.pending_views.take() else {
            return Ok(());
        };
        let out = finish_readback(&self.device, pending).await?;
        for (v, &slot) in out.chunks(VIEW).zip(&slots) {
            let df = |k: usize| join(f32::from_bits(v[k]), f32::from_bits(v[k + 1]));
            self.view_cache[slot as usize] = (v[0] != 0).then(|| LocalView {
                rotation: Matrix3::from_fn(|r, c| df(1 + 2 * (3 * r + c))),
                centroid: Vector3::new(df(19), df(21), df(23)),
                structure: Matrix2::new(df(25), df(27), df(27), df(29)),
            });
        }
        Ok(())
    }

    /// Update the images with a full scan after the map took the scan. `shift`
    /// is how many image-level cells the map moved by in total. Awaits the
    /// groups of the scan.
    pub(crate) async fn integrate(&mut self, update: Update<'_>) -> Result<()> {
        let Update {
            map,
            points,
            pose,
            scan,
            shift,
        } = update;
        self.receive_views().await?;
        let absolute = |cell: [i32; 3]| -> [i32; 3] { std::array::from_fn(|i| cell[i] + shift[i]) };
        let current = |cell: [i32; 3]| -> [i32; 3] { std::array::from_fn(|i| cell[i] - shift[i]) };
        // Images of cells the map evicted go.
        let gone: Vec<u32> = self
            .index
            .iter()
            .filter(|(cell, _)| !map.holds_image_voxel(current(**cell)))
            .map(|(_, slot)| *slot)
            .collect();
        for slot in gone {
            self.remove(slot);
            self.pool.release(slot);
        }
        if !self.holds_scan(points) {
            self.upload(points, None)?;
        }
        let n = points.len();
        if n == 0 {
            return Ok(());
        }
        let scan_groups = self.group(n, pose).await?;
        // Groups in cell order, as group_scan returns them.
        let held: Vec<&([i32; 3], usize, usize)> = scan_groups
            .iter()
            .filter(|(cell, _, _)| map.holds_image_voxel(*cell))
            .collect();
        let groups: Vec<PoolGroup> = held
            .iter()
            .map(|(cell, _, count)| PoolGroup {
                cell: absolute(*cell),
                slot: self.index.get(&absolute(*cell)).copied(),
                points: *count,
            })
            .collect();
        let plan = self.pool.plan(&groups, scan);
        for &slot in &plan.evicted {
            self.remove(slot);
        }
        let mut fresh = vec![false; groups.len()];
        for &(group, slot) in &plan.assigned {
            let cell = groups[group].cell;
            self.cells[slot as usize] = Some(cell);
            self.index.insert(cell, slot);
            self.table_dirty = true;
            fresh[group] = true;
        }
        self.upload_table();
        // One item per image over its points in the sorted records.
        let mut work: Vec<[u32; 4]> = Vec::with_capacity(held.len());
        for (g, (_, begin, count)) in held.iter().enumerate() {
            let Some(&slot) = self.index.get(&groups[g].cell) else {
                continue;
            };
            work.push([
                slot,
                *begin as u32,
                (begin + count) as u32,
                u32::from(fresh[g]),
            ]);
        }
        if work.is_empty() {
            return Ok(());
        }
        let slots: Vec<u32> = work.iter().map(|w| w[0]).collect();
        let view_bytes = (slots.len() * VIEW * 4) as u64;
        self.work.reserve(&self.device, (work.len() * 16) as u64)?;
        self.view_slots
            .reserve(&self.device, (slots.len() * 4) as u64)?;
        self.view_out.reserve(&self.device, view_bytes)?;
        self.queue
            .write_buffer(&self.work.raw, 0, bytemuck::cast_slice(&work));
        self.queue
            .write_buffer(&self.view_slots.raw, 0, bytemuck::cast_slice(&slots));
        self.write_params(&self.params_integrate, work.len() as u32);
        self.write_params(&self.params_views, slots.len() as u32);
        let items = work.len() as u32;
        let integrate = self.bind(
            &self.pipelines.integrate,
            &[
                (0, &self.params_integrate),
                (1, &self.headers),
                (2, &self.pixels),
                (3, &self.records.raw),
                (4, &self.work.raw),
                (5, &self.pixel_of.raw),
            ],
        );
        let views = self.bind(
            &self.pipelines.views,
            &[
                (0, &self.params_views),
                (1, &self.headers),
                (6, &self.view_slots.raw),
                (7, &self.view_out.raw),
            ],
        );
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipelines.integrate);
            pass.set_bind_group(0, &integrate, &[]);
            pass.dispatch_workgroups(items.min(MAX_GROUPS), items.div_ceil(MAX_GROUPS), 1);
            pass.set_pipeline(&self.pipelines.views);
            pass.set_bind_group(0, &views, &[]);
            pass.dispatch_workgroups(items.div_ceil(WORKGROUP), 1, 1);
        }
        // The next selection awaits these views, long after the device
        // finished them.
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Pelorus intensity views"),
            size: view_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pending = start_readback(
            &self.queue,
            encoder,
            &[(&self.view_out.raw, view_bytes)],
            &readback,
        );
        self.pending_views = Some((slots, pending));
        Ok(())
    }

    /// Group the uploaded scan of `n` points at `pose` by image-level cell
    /// on the device, as group_scan does, and leave the image records in
    /// group order. Returns each cell in cell order with the first record and
    /// count of its points.
    async fn group(
        &mut self,
        n: usize,
        pose: &Isometry3<f64>,
    ) -> Result<Vec<([i32; 3], usize, usize)>> {
        let capacity = self.scan_buffers.table.raw.size() as usize / 4;
        let capacity = (2 * n).next_power_of_two().max(64).min(capacity);
        self.queue.write_buffer(
            &self.pose_group,
            0,
            bytemuck::bytes_of(&Pose::new(pose, [0; 3], self.resolution)),
        );
        // Groups below n sort first, the points without one last.
        let passes = (32 - (n as u32).leading_zeros()).div_ceil(8).max(1) as usize;
        let expected = self.expected_groups.min(n);
        let header_bytes = ((1 + 4 * expected) * 4) as u64;
        self.scan_buffers
            .group_readback
            .reserve(&self.device, header_bytes)?;
        let b = &self.scan_buffers;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&b.table.raw, 0, Some((capacity * 4) as u64));
        encoder.clear_buffer(&b.best.raw, 0, Some((2 * capacity * 4) as u64));
        encoder.clear_buffer(&b.groups.raw, 0, Some(4));
        let p = &self.pipelines;
        let points = (n as u32).div_ceil(WORKGROUP);
        let tiles = (n as u32).div_ceil(TILE);
        let common = [
            (0, &self.params_rows),
            (12, &b.points.raw),
            (13, &b.keys.raw),
            (14, &b.table.raw),
            (15, &b.entry_of.raw),
            (16, &b.best.raw),
            (19, &b.groups.raw),
            (20, &self.pose_group),
            (21, &self.scan_params[0]),
            (23, &b.sort[0].raw),
            (25, &self.records.raw),
        ];
        let mut steps: Vec<Step<'_>> = vec![
            (
                &p.group_keys,
                pick(&common, &[0, 12, 13, 15, 20, 21]),
                points,
            ),
            (
                &p.group_insert,
                pick(&common, &[13, 14, 15, 16, 21]),
                points,
            ),
            (
                &p.group_ids,
                pick(&common, &[13, 14, 16, 19, 21]),
                (capacity as u32).div_ceil(WORKGROUP),
            ),
            (&p.group_pairs, pick(&common, &[15, 16, 21, 23]), points),
        ];
        for pass in 0..passes {
            let (input, output) = (&b.sort[pass % 2].raw, &b.sort[(pass + 1) % 2].raw);
            let radix = [
                (21, &self.scan_params[pass]),
                (22, input),
                (23, output),
                (24, &b.histogram.raw),
            ];
            steps.push((&p.radix_histogram, pick(&radix, &[21, 22, 24]), tiles));
            steps.push((&p.radix_prefix, pick(&radix, &[21, 24]), 1));
            steps.push((&p.radix_scatter, pick(&radix, &[21, 22, 23, 24]), tiles));
        }
        let sorted = [(22, &b.sort[passes % 2].raw)];
        let records: Vec<(u32, &wgpu::Buffer)> = common.iter().copied().chain(sorted).collect();
        steps.push((
            &p.group_records,
            pick(&records, &[0, 12, 13, 20, 21, 22, 25]),
            points,
        ));
        let dispatches: Vec<Dispatch<'_>> = steps
            .iter()
            .map(|(pipeline, buffers, groups)| Dispatch {
                pipeline,
                buffers,
                groups: *groups,
            })
            .collect();
        self.record(&mut encoder, &dispatches);
        let pending = start_readback(
            &self.queue,
            encoder,
            &[(&b.groups.raw, header_bytes)],
            &b.group_readback.raw,
        );
        let mut out = finish_readback(&self.device, pending).await?;
        let count = out[0] as usize;
        ensure!(count <= n, "WebGPU grouped {n} points into {count} cells");
        if count > expected {
            // More cells than ever before. Read all of them.
            let bytes = ((1 + 4 * count) * 4) as u64;
            self.scan_buffers
                .group_readback
                .reserve(&self.device, bytes)?;
            let b = &self.scan_buffers;
            let encoder = self.device.create_command_encoder(&Default::default());
            let pending = start_readback(
                &self.queue,
                encoder,
                &[(&b.groups.raw, bytes)],
                &b.group_readback.raw,
            );
            out = finish_readback(&self.device, pending).await?;
        }
        self.expected_groups = self.expected_groups.max((2 * count).next_power_of_two());
        // Records lie in group order. Cells go in cell order.
        let mut begin = 0;
        let mut groups: Vec<([i32; 3], usize, usize)> = out[1..1 + 4 * count]
            .chunks(4)
            .map(|g| {
                let first = begin;
                begin += g[3] as usize;
                (
                    [g[0] as i32, g[1] as i32, g[2] as i32],
                    first,
                    g[3] as usize,
                )
            })
            .collect();
        groups.sort_unstable_by_key(|g| g.0);
        Ok(groups)
    }

    /// The image views of `cells`, as `IVoxHashMap::intensity_view`.
    pub(crate) async fn views(
        &mut self,
        cells: &[[i32; 3]],
        shift: [i32; 3],
    ) -> Result<Vec<Option<ImageView>>> {
        self.receive_views().await?;
        let resolution = self.resolution;
        Ok(cells
            .iter()
            .map(|cell| {
                let absolute = std::array::from_fn(|i| cell[i] + shift[i]);
                let slot = *self.index.get(&absolute)?;
                let view = self.view_cache[slot as usize]?;
                let corner = Vector3::from(cell.map(f64::from)) * resolution;
                Some(ImageView {
                    rotation: view.rotation,
                    centroid: corner + view.centroid,
                    structure: view.structure,
                })
            })
            .collect())
    }

    /// Points for photometric rows, as `IVoxHashMap::sample_intensity`. They
    /// stay on the device for the rows of the filter iterations.
    pub(crate) async fn sample(
        &mut self,
        points: &[PointXYZIT],
        pose: &Isometry3<f64>,
        shift: [i32; 3],
    ) -> Result<Vec<IntensitySample>> {
        if self.settings.voxels == 0 {
            self.sample_count = 0;
            return Ok(Vec::new());
        }
        self.prepare(points)?;
        let scan = self.scan.as_mut().context("no scan on the device")?;
        let down = match (scan.down.take(), scan.candidates.take()) {
            (Some(down), _) => down,
            (None, Some(pending)) => {
                let words = finish_readback(&self.device, pending).await?;
                let (chosen, intensities) = words.split_at(1 + points.len().div_ceil(32));
                if scan.normalized {
                    scan.intensities = Some(
                        intensities
                            .iter()
                            .map(|&bits| f32::from_bits(bits))
                            .collect(),
                    );
                }
                if chosen[0] != 0 {
                    // The device could not complete the downsampling.
                    self.host_downsampled += 1;
                    host_downsample(&self.settings, points)
                } else {
                    (0..points.len())
                        .filter(|&i| chosen[1 + i / 32] & (1 << (i % 32)) != 0)
                        .collect()
                }
            }
            (None, None) => host_downsample(&self.settings, points),
        };
        let candidates = match (scan.normalized, &scan.intensities) {
            (false, _) => {
                IntensityCandidates::from_downsampled(self.resolution, points, pose, &down)
            }
            (true, Some(intensities)) => {
                let chosen: Vec<f32> = down.iter().map(|&i| intensities[i]).collect();
                IntensityCandidates::from_device(self.resolution, points, pose, &down, &chosen)
            }
            (true, None) => anyhow::bail!("the normalized intensities of the scan are missing"),
        };
        scan.down = Some(down);
        let cells: Vec<[i32; 3]> = candidates.cells().collect();
        let views = self.views(&cells, shift).await?;
        let samples = candidates.select(&self.settings, &views);
        self.upload_samples(&samples)?;
        Ok(samples)
    }

    /// The normalized intensity of each point of the loaded scan, and the
    /// intensity word of its scan buffer.
    #[cfg(test)]
    pub(crate) async fn normalized_scan(&mut self) -> Result<(Vec<f32>, Vec<f32>)> {
        let n = self.scan.as_ref().map_or(0, |scan| scan.len);
        let encoder = self.device.create_command_encoder(&Default::default());
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Pelorus normalized scan"),
            size: (n.max(1) * 4 * (1 + SCAN)) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pending = start_readback(
            &self.queue,
            encoder,
            &[
                (self.normalizer.normalized(), (n * 4) as u64),
                (&self.scan_buffers.points.raw, (n * 4 * SCAN) as u64),
            ],
            &readback,
        );
        let words = finish_readback(&self.device, pending).await?;
        let normalized = words[..n].iter().map(|&w| f32::from_bits(w)).collect();
        let stored = words[n..]
            .chunks(SCAN)
            .take(n)
            .map(|point| f32::from_bits(point[4]))
            .collect();
        Ok((normalized, stored))
    }

    fn upload_samples(&mut self, samples: &[IntensitySample]) -> Result<()> {
        let mut input: Vec<f32> = Vec::with_capacity(samples.len() * SAMPLE);
        for sample in samples {
            for value in [
                sample.point.x,
                sample.point.y,
                sample.point.z,
                sample.intensity,
            ] {
                input.extend(split(value));
            }
        }
        self.samples
            .reserve(&self.device, (input.len().max(1) * 4) as u64)?;
        if !input.is_empty() {
            self.queue
                .write_buffer(&self.samples.raw, 0, bytemuck::cast_slice(&input));
        }
        self.sample_count = samples.len();
        Ok(())
    }

    /// Record the rows of the uploaded samples at `pose` into `encoder`.
    /// Returns the bytes of `row_buffer` they fill.
    pub(crate) fn encode_rows(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        pose: &Isometry3<f64>,
        shift: [i32; 3],
    ) -> Result<u64> {
        let count = self.sample_count;
        if count == 0 {
            return Ok(0);
        }
        let bytes = (count * ROW * 4) as u64;
        self.row_out.reserve(&self.device, bytes)?;
        self.write_params(&self.params_rows, count as u32);
        self.queue.write_buffer(
            &self.pose_rows,
            0,
            bytemuck::bytes_of(&Pose::new(pose, shift, self.resolution)),
        );
        let buffers = [
            (0, &self.params_rows),
            (1, &self.headers),
            (2, &self.pixels),
            (9, &self.table),
            (10, &self.samples.raw),
            (11, &self.row_out.raw),
            (20, &self.pose_rows),
        ];
        self.record(
            encoder,
            &[Dispatch {
                pipeline: &self.pipelines.rows,
                buffers: &buffers,
                groups: (count as u32).div_ceil(WORKGROUP),
            }],
        );
        Ok(bytes)
    }

    pub(crate) fn row_buffer(&self) -> &wgpu::Buffer {
        &self.row_out.raw
    }

    /// The rows of the `encode_rows` readback.
    pub(crate) fn decode_rows(words: &[u32]) -> Vec<Option<PhotometricResidual>> {
        words
            .chunks(ROW)
            .map(|r| {
                let f = |k: usize| f32::from_bits(r[k]);
                let df = |k: usize| join(f(k), f(k + 1));
                (f(0) != 0.0).then(|| PhotometricResidual {
                    residual: df(1),
                    gradient: Vector3::new(df(3), df(5), df(7)),
                })
            })
            .collect()
    }

    /// The weighted photometric row of each sample at `pose`, as
    /// `IVoxHashMap::photometric_row`.
    pub(crate) async fn rows(
        &mut self,
        samples: &[IntensitySample],
        pose: &Isometry3<f64>,
        shift: [i32; 3],
    ) -> Result<Vec<Option<PhotometricResidual>>> {
        if samples.is_empty() {
            return Ok(Vec::new());
        }
        self.upload_samples(samples)?;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let bytes = self.encode_rows(&mut encoder, pose, shift)?;
        self.readback.reserve(&self.device, bytes)?;
        let pending = start_readback(
            &self.queue,
            encoder,
            &[(&self.row_out.raw, bytes)],
            &self.readback.raw,
        );
        let out = finish_readback(&self.device, pending).await?;
        Ok(Self::decode_rows(&out))
    }
}

/// What a scan brings to the images.
pub(crate) struct Update<'a> {
    pub(crate) map: &'a IVoxHashMap,
    pub(crate) points: &'a [PointXYZIT],
    pub(crate) pose: &'a Isometry3<f64>,
    pub(crate) scan: usize,
    pub(crate) shift: [i32; 3],
}

/// The downsampling of IntensityCandidates::new on the host.
fn host_downsample(settings: &IntensitySettings, points: &[PointXYZIT]) -> Vec<usize> {
    let step = settings.downsample_resolution;
    let mut nearest: HashMap<[i32; 3], (f64, usize)> = HashMap::new();
    for (index, point) in points.iter().enumerate() {
        let local = Vector3::new(f64::from(point.x), f64::from(point.y), f64::from(point.z));
        if !local.iter().all(|v| v.is_finite()) {
            continue;
        }
        let cell = local.map(|v| (v / step).floor());
        let distance = (local - (cell + Vector3::repeat(0.5)) * step).norm_squared();
        let key: [i32; 3] = cell.map(|v| v as i32).into();
        let entry = nearest.entry(key).or_insert((distance, index));
        if distance < entry.0 || (distance == entry.0 && index < entry.1) {
            *entry = (distance, index);
        }
    }
    let mut down: Vec<usize> = nearest.into_values().map(|(_, index)| index).collect();
    down.sort_unstable();
    down
}

/// The bindings `used` of `buffers`. A kernel binds exactly what it uses.
fn pick<'a>(buffers: &[(u32, &'a wgpu::Buffer)], used: &[u32]) -> Vec<(u32, &'a wgpu::Buffer)> {
    used.iter()
        .map(|binding| {
            *buffers
                .iter()
                .find(|(b, _)| b == binding)
                .expect("every binding a kernel uses is offered")
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Correspondence;
    use nalgebra::Point3;
    use pelorus_localmap::IVoxNearbyType;

    fn source(side: u32) -> String {
        let pixels = side * side;
        format!(
            "const SIDE: u32 = {side}u;\nconst PIXELS: u32 = {pixels}u;\nconst PER_THREAD: u32 = {}u;\nconst SCRATCH: u32 = {}u;\n{SHADER}",
            pixels.div_ceil(WORKGROUP),
            (2 * pixels).max(9 * WORKGROUP)
        )
    }

    #[test]
    fn shader_validates_against_portable_webgpu() {
        let source = source(20);
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
        assert_eq!(size_of::<Params>(), 64);
        assert_eq!(size_of::<Pose>(), 128);
        assert_eq!(size_of::<ScanParams>(), 32);
    }

    /// A floor with stripes and a wall with a checker, seen from a moving sensor.
    fn scene(scan: usize) -> (Vec<PointXYZIT>, Isometry3<f64>) {
        let pose = Isometry3::new(
            Vector3::new(0.12 * scan as f64, 0.03 * scan as f64, 1.0),
            Vector3::new(0.0, 0.0, 0.02 * scan as f64),
        );
        let inverse = pose.inverse();
        let mut points = Vec::new();
        let mut push = |world: Point3<f64>, value: f64| {
            let local = inverse * world;
            points.push(PointXYZIT {
                x: local.x as f32,
                y: local.y as f32,
                z: local.z as f32,
                intensity: value.clamp(0.0, 1.0) as f32,
                timestamp: 0.0,
            });
        };
        let jitter = 0.0071 * (scan % 7) as f64;
        for i in 0..160 {
            for j in 0..160 {
                // Off the pixel grid, as real points are: points of a regular
                // grid fall on pixel boundaries, where rounding at 1e-13 decides.
                let noise = |k: f64| ((k * 12.9898).sin() * 43758.5453).fract() * 0.004;
                let (u, v) = (
                    -1.9869 + i as f64 * 0.025 + jitter + noise((i * 160 + j) as f64),
                    -1.9923 + j as f64 * 0.025 + noise((i * 160 + j) as f64 + 0.5),
                );
                // No sliver of points at the far cell edge. Its plane is
                // degenerate and the frame the CPU fits there is rounding noise.
                if u >= 1.99 {
                    continue;
                }
                // Tilted off the axes: a plane along a cell face projects the
                // cell onto a whole number of pixels, and the last bits of the
                // arithmetic decide the ceiling of the image size.
                let z = 0.21 + 0.01 * (u * 7.0).sin() + 0.003 * v;
                push(Point3::new(u, v, z), 0.5 + 0.4 * (u * 9.0).sin());
                let check = ((u * 4.0).floor() + (v * 4.0).floor()) as i64 % 2 == 0;
                push(
                    Point3::new(u, 2.13 + 0.004 * u - 0.003 * v, v + 2.21),
                    if check { 0.8 } else { 0.2 },
                );
            }
        }
        (points, pose)
    }

    #[derive(Default, Debug)]
    struct Deviation {
        rotation: f64,
        centroid: f64,
        structure: f64,
        residual: f64,
        gradient: f64,
        views: usize,
        rows: usize,
    }

    /// Scan `scan` of the scene in the frame of a map moved by `moved` metres.
    fn moved_scene(scan: usize, moved: &Vector3<f64>) -> (Vec<PointXYZIT>, Isometry3<f64>) {
        let (points, pose) = scene(scan);
        (points, nalgebra::Translation3::from(-moved) * pose)
    }

    /// Compare views, selection and rows of the next scan with the CPU map.
    async fn compare(
        gpu: &mut Correspondence,
        cpu: &IVoxHashMap,
        scan: usize,
        (shift, moved): ([i32; 3], &Vector3<f64>),
        deviation: &mut Deviation,
    ) {
        let settings = *cpu.intensity_settings().unwrap();
        assert_eq!(
            cpu.intensity_image_count(),
            gpu.intensity_image_count(),
            "image count on scan {scan}"
        );
        let (points, pose) = moved_scene(scan + 1, moved);
        let candidates = IntensityCandidates::new(&settings, 0.5, &points, &pose);
        let cells: Vec<[i32; 3]> = candidates.cells().collect();
        let views = gpu.intensity_views(&cells, shift).await.unwrap();
        for (cell, view) in cells.iter().zip(&views) {
            match (cpu.intensity_view(*cell), view) {
                (None, None) => {}
                (Some(r), Some(g)) => {
                    deviation.views += 1;
                    deviation.rotation = deviation
                        .rotation
                        .max((r.rotation - g.rotation).abs().max());
                    deviation.centroid = deviation
                        .centroid
                        .max((r.centroid - g.centroid).abs().max());
                    deviation.structure = deviation.structure.max(
                        (r.structure - g.structure).abs().max() / r.structure.abs().max().max(1.0),
                    );
                }
                (r, g) => panic!("scan {scan} cell {cell:?} view {r:?} vs {g:?}"),
            }
        }
        let expected = cpu.sample_intensity(&points, &pose);
        let actual = gpu.sample_intensity(&points, &pose, shift).await.unwrap();
        assert!(!expected.is_empty(), "the scene selects no points");
        assert_eq!(expected.len(), actual.len(), "selection on scan {scan}");
        for (e, a) in expected.iter().zip(&actual) {
            assert_eq!(e.point, a.point);
            assert_eq!(e.intensity, a.intensity);
        }
        // Rows at a pose the filter would try during its iterations.
        let tried = Isometry3::new(
            pose.translation.vector + Vector3::new(0.013, -0.007, 0.002),
            pose.rotation.scaled_axis() + Vector3::new(0.0, 0.0, 0.003),
        );
        let rows = gpu
            .photometric_rows(&expected, &tried, shift)
            .await
            .unwrap();
        for (sample, row) in expected.iter().zip(&rows) {
            let world = (tried * sample.point).coords;
            match (cpu.photometric_row(&world, sample), row) {
                (None, None) => {}
                (Some(r), Some(g)) => {
                    deviation.rows += 1;
                    deviation.residual = deviation.residual.max((r.residual - g.residual).abs());
                    deviation.gradient = deviation
                        .gradient
                        .max((r.gradient - g.gradient).abs().max());
                }
                (r, g) => panic!("scan {scan} row at {world:?}: {r:?} vs {g:?}"),
            }
        }
    }

    #[test]
    #[ignore = "requires a compute adapter"]
    fn images_views_and_rows_match_cpu() {
        let _adapter_guard = crate::tests::ADAPTER_TEST.lock().unwrap();
        futures_lite::future::block_on(async {
            // A full pool, then one small enough to evict.
            for max_images in [8000, 40] {
                let settings = IntensitySettings {
                    max_images,
                    min_incidence_deg: 2.0,
                    ..Default::default()
                };
                let mut cpu = IVoxHashMap::new(0.5, 40000, IVoxNearbyType::Nearby26, 10.0);
                cpu.enable_multiresolution(40000, 10.0);
                cpu.enable_intensity(settings);
                let mut gpu = Correspondence::new().await.unwrap();
                gpu.enable_intensity(settings, cpu.image_resolution())
                    .await
                    .unwrap();
                let factor = (f64::from(cpu.origin_cell()) / cpu.image_resolution()).round() as i32;
                let mut deviation = Deviation::default();
                let mut shift = [0; 3];
                let mut moved = Vector3::zeros();
                for scan in 0..12 {
                    if scan == 6 {
                        // Recentre the map halfway. The device images keep
                        // their cells in absolute coordinates.
                        let cells = [1, -1, 0];
                        cpu.shift_origin(cells);
                        moved += Vector3::from(cells.map(f64::from)) * f64::from(cpu.origin_cell());
                        shift = std::array::from_fn(|i| shift[i] + cells[i] * factor);
                    }
                    let (points, pose) = moved_scene(scan, &moved);
                    cpu.add(&points, &pose, scan);
                    cpu.integrate_intensity(&points, &pose);
                    gpu.integrate_intensity(&cpu, &points, &pose, scan, shift)
                        .await
                        .unwrap();
                    compare(&mut gpu, &cpu, scan, (shift, &moved), &mut deviation).await;
                }
                let host = gpu.intensity.as_ref().unwrap().host_downsampled;
                eprintln!(
                    "max_images {max_images}: {deviation:?}, {host} scans downsampled on the host"
                );
                assert_eq!(host, 0, "the device downsamples every scan of the scene");
                assert!(deviation.views > 300 && deviation.rows > 5000);
                // Double-float keeps about 44 bits and the device works on
                // coordinates within one cell, so the frames agree with the
                // CPU's f64 to about 1e-12 and pixel assignments agree. The
                // measured maxima on an RTX 4060 Ti are 2e-12 (rotation),
                // 3e-14 m (centroid), 7e-15 (structure, relative), 8e-13 m
                // (residual) and 1e-11 (gradient). The bounds leave a margin
                // of a thousand.
                assert!(deviation.rotation < 1e-9, "{deviation:?}");
                assert!(deviation.centroid < 1e-9, "{deviation:?}");
                assert!(deviation.structure < 1e-9, "{deviation:?}");
                assert!(deviation.residual < 1e-9, "{deviation:?}");
                assert!(deviation.gradient < 1e-8, "{deviation:?}");
            }
        });
    }
}
