#![cfg(feature = "rocm_available")]

// Only the build script reads the kernel sources of this dependency.
#[cfg(feature = "rocm_enable")]
use pelorus_gpu_kernels as _;

use std::{fmt::Debug, sync::Arc};

use ffi::Point;
use pelorus_core::PointXYZIT;
use ros_pointcloud2::points::PointXYZINormal;

mod ffi;
mod photometric;

pub use photometric::photometric_normalize_rocm;

pub use ffi::{Matrix3, NeighborType, Pose, Quaternion, Vector3};

#[derive(Debug)]
struct Inner {
    raw: *mut std::os::raw::c_void,
}

impl Drop for Inner {
    fn drop(&mut self) {
        // This runs exactly once when the last Arc is dropped.
        unsafe {
            ffi::rocm_destroy_stream(self.raw);
        }
    }
}

pub struct Stream {
    stream: Arc<Inner>,
}

unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

impl Default for Stream {
    fn default() -> Self {
        Self::new()
    }
}

impl Stream {
    pub fn new() -> Self {
        let raw = unsafe { ffi::rocm_create_stream() };
        Self {
            stream: Arc::new(Inner { raw }),
        }
    }

    pub fn sync(&self) {
        unsafe {
            ffi::rocm_sync_stream(self.stream.raw);
        }
    }
}

pub fn is_available() -> bool {
    unsafe { ffi::rocm_is_available() }
}

pub fn get_rocm_versions() -> ffi::RocmVersion {
    unsafe { ffi::rocm_get_versions() }
}

pub fn get_rocm_device_name() -> Option<String> {
    let mut out = [0 as std::os::raw::c_char; 256];
    let ok = unsafe { ffi::rocm_get_device_name(out.as_mut_ptr(), out.len()) };
    if !ok {
        return None;
    }

    let name = unsafe { std::ffi::CStr::from_ptr(out.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    if name.is_empty() { None } else { Some(name) }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RocmSemanticVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

impl std::fmt::Display for RocmSemanticVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

impl RocmSemanticVersion {
    /// HIP encodes versions as major * 10^7 + minor * 10^5 + patch.
    fn from_hip_encoded(version: i32) -> Option<Self> {
        if version <= 0 {
            return None;
        }
        let version = version as u32;
        Some(Self {
            major: version / 10_000_000,
            minor: (version % 10_000_000) / 100_000,
            patch: version % 100_000,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RocmMetadata {
    pub device_name: String,
    pub runtime_version: Option<RocmSemanticVersion>,
    pub driver_version: Option<RocmSemanticVersion>,
}

pub fn get_rocm_metadata() -> Option<RocmMetadata> {
    let versions = get_rocm_versions();
    let device_name = get_rocm_device_name()?;
    Some(RocmMetadata {
        device_name,
        runtime_version: RocmSemanticVersion::from_hip_encoded(versions.runtime),
        driver_version: RocmSemanticVersion::from_hip_encoded(versions.driver),
    })
}

// GPU Timing state
static TIMING_STATE: std::sync::OnceLock<std::sync::Mutex<RocmTimingState>> =
    std::sync::OnceLock::new();

struct RocmTimingState {
    planes_start: *mut std::os::raw::c_void,
    planes_stop: *mut std::os::raw::c_void,
    add_to_map_start: *mut std::os::raw::c_void,
    add_to_map_stop: *mut std::os::raw::c_void,
}

unsafe impl Send for RocmTimingState {}
unsafe impl Sync for RocmTimingState {}

impl Drop for RocmTimingState {
    fn drop(&mut self) {
        unsafe {
            if !self.planes_start.is_null() {
                ffi::rocm_event_destroy(self.planes_start);
            }
            if !self.planes_stop.is_null() {
                ffi::rocm_event_destroy(self.planes_stop);
            }
            if !self.add_to_map_start.is_null() {
                ffi::rocm_event_destroy(self.add_to_map_start);
            }
            if !self.add_to_map_stop.is_null() {
                ffi::rocm_event_destroy(self.add_to_map_stop);
            }
        }
    }
}

/// Try to retrieve GPU timing measurements from previous operations.
/// Returns (planes_ms, add_to_map_ms) if timing results are available.
/// This is non-blocking - returns None if events are not ready.
pub fn try_get_gpu_timings() -> Option<(f64, f64)> {
    // Disabled: ROCm event timing can hit invalid-resource-handle errors
    // under some runtime/context combinations. Keep algorithm behavior
    // unchanged by reporting no external timing data.
    None
}

#[derive(Debug, Clone)]
pub struct RocmBuffer {
    pub gpu_ptr: *mut ::std::os::raw::c_void,
    pub element_size: usize,
    pub n: usize,
}

impl Drop for RocmBuffer {
    fn drop(&mut self) {
        unsafe {
            ffi::rocm_free_buffer(self.gpu_ptr);
        }
    }
}

unsafe impl Send for RocmBuffer {}

impl RocmBuffer {
    pub fn new(stream: &Stream, element_size: usize, n: usize) -> Self {
        let my_stream = stream.stream.raw;
        let gpu_ptr =
            unsafe { ffi::rocm_create_empty_buffer(my_stream, element_size as u32, n as u32) };
        Self {
            gpu_ptr,
            element_size,
            n,
        }
    }

    pub fn clone(&self, stream: &Stream) -> Self {
        let new = Self::new(stream, self.element_size, self.n);
        let my_stream = stream.stream.raw;
        unsafe {
            ffi::rocm_copy_buffer(
                my_stream,
                self.gpu_ptr as *mut ::std::os::raw::c_void,
                new.gpu_ptr as *mut ::std::os::raw::c_void,
                self.element_size as u32,
                self.n as u32,
            )
        };
        new
    }

    pub fn upload<T>(&mut self, stream: &Stream, buffer: &[T]) {
        assert!(size_of::<T>() == self.element_size, "Wrong alignment of T");
        assert!(
            buffer.len() <= self.n,
            "Source buffer is larger than destination GPU buffer"
        );
        let my_stream = stream.stream.raw;
        unsafe {
            ffi::rocm_upload_buffer(
                my_stream,
                self.gpu_ptr,
                buffer.as_ptr() as *mut ::std::os::raw::c_void,
                self.element_size as u32,
                buffer.len() as u32,
            )
        };
        self.n = buffer.len();
    }

    pub fn download<T: Default + Clone>(&self, stream: &Stream) -> Vec<T> {
        assert!(size_of::<T>() == self.element_size, "Wrong alignment of T");
        let mut v = vec![T::default(); self.n];
        let my_stream = stream.stream.raw;
        unsafe {
            ffi::rocm_download_buffer(
                my_stream,
                v.as_mut_ptr() as *mut ::std::os::raw::c_void,
                self.gpu_ptr,
                self.element_size as u32,
                self.n as u32,
            )
        }

        v
    }

    pub fn download_into<T: Default + Clone>(&self, stream: &Stream, dst: &mut [T]) {
        assert!(size_of::<T>() == self.element_size, "Wrong alignment of T");
        assert!(
            dst.len() <= self.n,
            "Destination buffer on CPU is too small"
        );
        let my_stream = stream.stream.raw;
        unsafe {
            ffi::rocm_download_buffer(
                my_stream,
                dst.as_mut_ptr() as *mut ::std::os::raw::c_void,
                self.gpu_ptr,
                self.element_size as u32,
                dst.len() as u32,
            )
        }
    }

    pub fn from_vec<T>(stream: &Stream, vec: Vec<T>, element_size: usize) -> Self {
        let my_stream = stream.stream.raw;
        let gpu_ptr = unsafe {
            ffi::rocm_create_buffer(
                my_stream,
                vec.as_ptr() as *mut ::std::os::raw::c_void,
                element_size as u32,
                vec.len() as u32,
            )
        };
        Self {
            gpu_ptr,
            element_size,
            n: vec.len(),
        }
    }

    pub fn from_cloud(stream: &Stream, vec: &[PointXYZIT]) -> Self {
        let element_size = size_of::<PointXYZIT>();
        let my_stream = stream.stream.raw;
        let gpu_ptr = unsafe {
            ffi::rocm_create_buffer(
                my_stream,
                vec.as_ptr() as *mut ::std::os::raw::c_void,
                element_size as u32,
                vec.len() as u32,
            )
        };
        Self {
            gpu_ptr,
            element_size,
            n: vec.len(),
        }
    }

    pub fn into_cloud(&self, stream: &Stream) -> Vec<PointXYZIT> {
        let cpu_buff = self.download(stream);
        stream.sync();
        cpu_buff
    }
}

pub fn get_map() -> Vec<nalgebra::Point3<f32>> {
    let mut out = vec![PointXYZIT::default(); unsafe { ffi::rocm_get_map_capacity() as usize }];
    let mut actual_size: u32 = 0;

    unsafe {
        ffi::rocm_get_map(out.as_mut_ptr() as *mut Point, &mut actual_size as *mut u32);
        out.set_len(actual_size as usize);
    };

    out.iter()
        .map(|p| nalgebra::Point3::new(p.x, p.y, p.z))
        .collect()
}

/// Same as [`get_map`] but also returns, per point, the multiresolution
/// level it lives at (0 = finest) and the scan number it was last touched
/// on. Single-resolution maps report level 0 and scan 0 for every point.
pub fn get_map_with_recency() -> Vec<(nalgebra::Point3<f32>, u8, u32)> {
    let mut out = vec![PointXYZIT::default(); unsafe { ffi::rocm_get_map_capacity() as usize }];
    let mut actual_size: u32 = 0;

    unsafe {
        ffi::rocm_get_map(out.as_mut_ptr() as *mut Point, &mut actual_size as *mut u32);
        out.set_len(actual_size as usize);
    };

    out.iter()
        .map(|p| {
            (
                nalgebra::Point3::new(p.x, p.y, p.z),
                p.intensity.round() as u8,
                p.timestamp.round() as u32,
            )
        })
        .collect()
}

pub fn init_map(
    stream: &Stream,
    capacity: usize,
    voxel_size: f32,
    sensitivity: f32,
    min_dist: f32,
    nearby_seach_strategy: NeighborType,
) {
    assert!(capacity > 0, "No capacity");
    let capacity = capacity.next_power_of_two();
    assert!(
        (capacity & (capacity - 1)) == 0,
        "Capacity is not a power of 2"
    );

    // Register cleanup hook on first init
    ensure_cleanup_registered();

    let my_stream = stream.stream.raw;
    unsafe {
        ffi::rocm_init_map(
            my_stream,
            capacity as u32,
            sensitivity,
            min_dist,
            voxel_size,
            nearby_seach_strategy.into(),
        )
    }
}

/// Initialize the four-level GPU map with an exact shared cell budget.
pub fn init_multiresolution_map(
    stream: &Stream,
    capacity: usize,
    resolution: f32,
    sensitivity: f32,
) {
    assert!(capacity >= 4 && capacity <= (u32::MAX / 2) as usize);
    assert!(resolution.is_finite() && resolution > 0.0);
    ensure_cleanup_registered();
    unsafe {
        ffi::rocm_init_multiresolution_map(
            stream.stream.raw,
            capacity as u32,
            resolution,
            sensitivity,
        )
    };
}

/// Common initialization for standalone and embedded registration pipelines.
pub fn init_map_with_mode(
    stream: &Stream,
    capacity: usize,
    resolution: f32,
    sensitivity: f32,
    min_dist: f32,
    nearby: NeighborType,
    multiresolution: bool,
) {
    if multiresolution {
        init_multiresolution_map(stream, capacity, resolution, sensitivity);
    } else {
        init_map(stream, capacity, resolution, sensitivity, min_dist, nearby);
    }
}

pub fn add_to_map(
    stream: &Stream,
    cloud: &RocmBuffer,
    ekf_pose_t: &Vector3,
    ekf_pose_r: &Quaternion,
    scan_id: usize,
) {
    let pose = Pose {
        position: *ekf_pose_t,
        orientation: *ekf_pose_r,
    };
    let my_stream = stream.stream.raw;
    unsafe {
        ffi::rocm_add_to_map(
            my_stream,
            cloud.gpu_ptr as *mut ffi::Point,
            cloud.n as u32,
            pose,
            scan_id as u32,
        );
    }
}
pub fn get_map_capacity() -> u32 {
    unsafe { ffi::rocm_get_map_capacity() }
}

pub fn get_map_size() -> u32 {
    unsafe { ffi::rocm_get_map_size() }
}

pub fn cleanup_map() {
    unsafe { ffi::rocm_cleanup_map() }
    // Clean up timing events
    if let Some(state) = TIMING_STATE.get() {
        let mut timing = state.lock().unwrap();
        unsafe {
            if !timing.planes_start.is_null() {
                ffi::rocm_event_destroy(timing.planes_start);
                timing.planes_start = std::ptr::null_mut();
            }
            if !timing.planes_stop.is_null() {
                ffi::rocm_event_destroy(timing.planes_stop);
                timing.planes_stop = std::ptr::null_mut();
            }
            if !timing.add_to_map_start.is_null() {
                ffi::rocm_event_destroy(timing.add_to_map_start);
                timing.add_to_map_start = std::ptr::null_mut();
            }
            if !timing.add_to_map_stop.is_null() {
                ffi::rocm_event_destroy(timing.add_to_map_stop);
                timing.add_to_map_stop = std::ptr::null_mut();
            }
        }
    }
}

// Global guard to ensure cleanup happens before ROCm teardown
static CLEANUP_GUARD: std::sync::Once = std::sync::Once::new();

fn ensure_cleanup_registered() {
    CLEANUP_GUARD.call_once(|| {
        // Register cleanup to run at program exit, before global destructors
        extern "C" fn cleanup_at_exit() {
            unsafe { ffi::rocm_cleanup_map() }
        }
        unsafe {
            libc::atexit(cleanup_at_exit);
        }
    });
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RocmDownsampleTimings {
    pub total_ms: f64,
    pub upload_ms: f64,
    pub key_build_ms: f64,
    pub keyed_sort_ms: f64,
    pub run_length_encode_ms: f64,
    pub run_starts_scan_ms: f64,
    pub unique_count_sync_ms: f64,
    pub medoid_reduce_ms: f64,
    pub timestamp_key_build_ms: f64,
    pub timestamp_sort_ms: f64,
    pub download_ms: f64,
    /// Sorting the full scan by time on the device.
    pub full_sort_ms: f64,
    /// Downloading the sorted full scan.
    pub full_download_ms: f64,
}

fn downsample_timings_from_ffi(
    ffi_timings: ffi::GpuDownsampleTimings,
    total_ms: f64,
) -> RocmDownsampleTimings {
    RocmDownsampleTimings {
        total_ms,
        upload_ms: ffi_timings.upload_ms,
        key_build_ms: ffi_timings.key_build_ms,
        keyed_sort_ms: ffi_timings.keyed_sort_ms,
        run_length_encode_ms: ffi_timings.run_length_encode_ms,
        run_starts_scan_ms: ffi_timings.run_starts_scan_ms,
        unique_count_sync_ms: ffi_timings.unique_count_sync_ms,
        medoid_reduce_ms: ffi_timings.medoid_reduce_ms,
        timestamp_key_build_ms: ffi_timings.timestamp_key_build_ms,
        timestamp_sort_ms: ffi_timings.timestamp_sort_ms,
        download_ms: ffi_timings.download_ms,
        full_sort_ms: ffi_timings.full_sort_ms,
        full_download_ms: ffi_timings.full_download_ms,
    }
}

pub fn downsample_points_rocm(
    stream: &Stream,
    filtered_cloud: &[PointXYZIT],
    point_skip: usize,
    voxel_size: f32,
) -> (Vec<PointXYZIT>, RocmDownsampleTimings) {
    let (out, _, timings) =
        downsample_and_sort_points_rocm(stream, filtered_cloud, point_skip, voxel_size, false);
    (out, timings)
}

/// Downsamples `filtered_cloud` like [`downsample_points_rocm`]. With
/// `sort_full` the device also sorts the whole cloud by
/// `pelorus_sync::compare_point_timestamp` in the same stream and returns it,
/// otherwise the second value is `None`.
pub fn downsample_and_sort_points_rocm(
    stream: &Stream,
    filtered_cloud: &[PointXYZIT],
    point_skip: usize,
    voxel_size: f32,
    sort_full: bool,
) -> (
    Vec<PointXYZIT>,
    Option<Vec<PointXYZIT>>,
    RocmDownsampleTimings,
) {
    const {
        assert!(size_of::<ffi::Point>() == size_of::<PointXYZIT>());
    };

    if filtered_cloud.is_empty() {
        return (
            Vec::new(),
            sort_full.then(Vec::new),
            RocmDownsampleTimings::default(),
        );
    }

    let point_skip = point_skip.max(1);
    let out_capacity = filtered_cloud.len().div_ceil(point_skip);
    let mut out = vec![PointXYZIT::default(); out_capacity];
    let mut full = sort_full.then(|| vec![PointXYZIT::default(); filtered_cloud.len()]);
    let full_ptr = full.as_mut().map_or(std::ptr::null_mut(), |full| {
        full.as_mut_ptr() as *mut ffi::Point
    });
    let mut ffi_timings = std::mem::MaybeUninit::<ffi::GpuDownsampleTimings>::zeroed();

    let start = std::time::Instant::now();
    let size = unsafe {
        ffi::rocm_downsample_and_sort_points(
            stream.stream.raw,
            filtered_cloud.as_ptr() as *const ffi::Point,
            filtered_cloud.len() as u32,
            point_skip as u32,
            voxel_size,
            out.as_mut_ptr() as *mut ffi::Point,
            out.len() as u32,
            full_ptr,
            ffi_timings.as_mut_ptr(),
        )
    } as usize;
    let ffi_timings = unsafe { ffi_timings.assume_init() };
    let total_ms = start.elapsed().as_secs_f64() * 1000.0;
    out.truncate(size.min(out_capacity));

    (
        out,
        full,
        downsample_timings_from_ffi(ffi_timings, total_ms),
    )
}

pub fn downsample_points_rocm_device(
    stream: &Stream,
    filtered_cloud: &[PointXYZIT],
    point_skip: usize,
    voxel_size: f32,
    out_gpu: &mut RocmBuffer,
) -> (usize, RocmDownsampleTimings) {
    const {
        assert!(size_of::<ffi::Point>() == size_of::<PointXYZIT>());
    };

    assert!(
        out_gpu.element_size == size_of::<PointXYZIT>(),
        "Output GPU buffer element size mismatch"
    );
    assert!(
        !out_gpu.gpu_ptr.is_null(),
        "Output GPU buffer pointer is null"
    );

    if filtered_cloud.is_empty() {
        out_gpu.n = 0;
        return (0, RocmDownsampleTimings::default());
    }

    let point_skip = point_skip.max(1);
    let required_capacity = filtered_cloud.len().div_ceil(point_skip);
    let out_capacity = out_gpu.n;
    assert!(
        out_capacity >= required_capacity,
        "Output GPU buffer capacity is too small: have {}, need at least {}",
        out_capacity,
        required_capacity
    );

    let mut ffi_timings = std::mem::MaybeUninit::<ffi::GpuDownsampleTimings>::zeroed();
    let start = std::time::Instant::now();
    let produced = unsafe {
        ffi::rocm_downsample_points_device(
            stream.stream.raw,
            filtered_cloud.as_ptr() as *const ffi::Point,
            filtered_cloud.len() as u32,
            point_skip as u32,
            voxel_size,
            out_gpu.gpu_ptr as *mut ffi::Point,
            out_capacity as u32,
            ffi_timings.as_mut_ptr(),
        )
    } as usize;

    let ffi_timings = unsafe { ffi_timings.assume_init() };
    let total_ms = start.elapsed().as_secs_f64() * 1000.0;
    let produced = produced.min(out_capacity);
    out_gpu.n = produced;

    (produced, downsample_timings_from_ffi(ffi_timings, total_ms))
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RocmPlaneTimings {
    pub kernel_compact_ms: f64,
    pub download_ms: f64,
}

pub fn planes_rocm(
    stream: &Stream,
    cloud: &RocmBuffer,
    pose: &Pose,
    lidar_to_imu: &Pose,
    out_buff: &mut Vec<PointXYZINormal>,
    out_buff_gpu: &mut RocmBuffer,
) -> RocmPlaneTimings {
    assert!(out_buff.len() >= cloud.n);

    let lidar_to_imu = *lidar_to_imu;
    let pose = *pose;

    const {
        assert!(size_of::<ffi::Point>() == size_of::<PointXYZIT>());
        assert!(size_of::<ffi::PointNormal>() == size_of::<PointXYZINormal>());
    };

    let kernel_compact_start = std::time::Instant::now();
    let size = {
        let my_stream = stream.stream.raw;
        unsafe {
            ffi::rocm_planes(
                my_stream,
                cloud.gpu_ptr as *mut ffi::Point,
                cloud.n as u32,
                lidar_to_imu,
                pose,
                out_buff_gpu.gpu_ptr as *mut ffi::PointNormal,
            )
        }
    };
    let kernel_compact_ms = kernel_compact_start.elapsed().as_secs_f64() * 1000.0;
    let downloaded = (size as usize).min(out_buff.len()).min(out_buff_gpu.n);

    // ROCm compacts valid planes on-device in cloud-input order, so only the
    // compacted prefix has to cross back to the CPU for Jacobian assembly.
    let download_start = std::time::Instant::now();
    out_buff_gpu.download_into(stream, &mut out_buff[..downloaded]);
    stream.sync();
    let download_ms = download_start.elapsed().as_secs_f64() * 1000.0;
    unsafe { out_buff.set_len(downloaded) };

    RocmPlaneTimings {
        kernel_compact_ms,
        download_ms,
    }
}

/// Intensity images in the cells of the multiresolution map at its base
/// resolution, updated on the device. The pool bookkeeping is the shared
/// [`pelorus_localmap::ImagePool`], so the device keeps and evicts the same
/// images as the CPU map. The host caches the view of every image, so the
/// selection reads them without a device round trip.
pub struct RocmIntensity {
    settings: pelorus_localmap::IntensitySettings,
    resolution: f64,
    host: std::sync::Mutex<IntensityHost>,
}

/// Host state of [`RocmIntensity`]. Selection and rows take `&self`, so it
/// sits behind a lock.
struct IntensityHost {
    pool: pelorus_localmap::ImagePool,
    groups: Vec<ffi::IntensityGroup>,
    last_group_count: usize,
    /// Slot of the image of each cell.
    slots: std::collections::HashMap<[i32; 3], u32, rustc_hash::FxBuildHasher>,
    /// Cell and view of the image in each slot. The view is empty until the
    /// image is observed.
    images: Vec<Option<([i32; 3], Option<pelorus_localmap::ImageView>)>>,
    /// Slot of each group of the last integration whose views are still on
    /// their way from the device.
    pending: Vec<Option<u32>>,
    views: Vec<ffi::IntensityView>,
    /// The samples the device holds for the rows.
    samples: Vec<ffi::IntensitySample>,
    down: Vec<ffi::IntensityDown>,
    /// Point count of the scan on the device, see `RocmIntensity::load_scan`.
    loaded: Option<usize>,
}

fn device_pose(pose: &nalgebra::Isometry3<f64>) -> Pose {
    Pose {
        position: pose.translation.vector.into(),
        orientation: pose.rotation.into(),
    }
}

fn device_sample(sample: &pelorus_localmap::IntensitySample) -> ffi::IntensitySample {
    ffi::IntensitySample {
        x: sample.point.x,
        y: sample.point.y,
        z: sample.point.z,
        intensity: sample.intensity,
    }
}

fn same_samples(
    device: &[ffi::IntensitySample],
    samples: &[pelorus_localmap::IntensitySample],
) -> bool {
    device.len() == samples.len()
        && device.iter().zip(samples).all(|(d, s)| {
            let s = device_sample(s);
            d.x.to_bits() == s.x.to_bits()
                && d.y.to_bits() == s.y.to_bits()
                && d.z.to_bits() == s.z.to_bits()
                && d.intensity.to_bits() == s.intensity.to_bits()
        })
}

fn image_view(view: &ffi::IntensityView) -> Option<pelorus_localmap::ImageView> {
    (view.valid != 0).then(|| pelorus_localmap::ImageView {
        rotation: nalgebra::Matrix3::from_row_slice(&view.rotation),
        centroid: nalgebra::Vector3::from(view.centroid),
        structure: nalgebra::Matrix2::new(
            view.structure[0],
            view.structure[1],
            view.structure[1],
            view.structure[2],
        ),
    })
}

impl IntensityHost {
    /// Take the views of the last integration into the cache.
    fn settle(&mut self, stream: &Stream) {
        if self.pending.is_empty() {
            return;
        }
        let empty = ffi::IntensityView {
            valid: 0,
            rotation: [0.0; 9],
            centroid: [0.0; 3],
            structure: [0.0; 3],
        };
        self.views.resize(self.pending.len(), empty);
        let n = unsafe {
            ffi::rocm_intensity_take_views(
                stream.stream.raw,
                self.views.as_mut_ptr(),
                self.views.len() as u32,
            )
        } as usize;
        assert_eq!(n, self.pending.len(), "intensity views went missing");
        for (slot, view) in self.pending.iter().zip(&self.views) {
            if let Some(slot) = slot
                && let Some((_, cached)) = &mut self.images[*slot as usize]
            {
                *cached = image_view(view);
            }
        }
        self.pending.clear();
    }

    /// The device holds `points` for the selection and the integration.
    fn expect_scan(&self, points: &[PointXYZIT]) {
        assert_eq!(
            self.loaded,
            Some(points.len()),
            "load_scan must put the scan on the device first"
        );
    }

    /// The image in `slot` is gone.
    fn forget(&mut self, slot: u32) {
        if let Some((cell, _)) = self.images[slot as usize].take()
            && self.slots.get(&cell) == Some(&slot)
        {
            self.slots.remove(&cell);
        }
    }

    /// Release the images of the cells the map evicted.
    fn release_freed(&mut self) {
        let mut freed = [0u32; 1024];
        loop {
            let n =
                unsafe { ffi::rocm_intensity_take_freed(freed.as_mut_ptr(), freed.len() as u32) };
            for &slot in &freed[..n as usize] {
                self.pool.release(slot);
                self.forget(slot);
            }
            if (n as usize) < freed.len() {
                break;
            }
        }
    }

    /// Bring the cache up to date with the device.
    fn sync(&mut self, stream: &Stream) {
        self.settle(stream);
        self.release_freed();
    }

    fn view(&self, cell: &[i32; 3]) -> Option<pelorus_localmap::ImageView> {
        let slot = *self.slots.get(cell)?;
        self.images[slot as usize].as_ref()?.1
    }

    /// Hand `samples` to the device for the rows unless it holds them.
    fn stage_samples(&mut self, stream: &Stream, samples: &[pelorus_localmap::IntensitySample]) {
        if same_samples(&self.samples, samples) {
            return;
        }
        self.samples.clear();
        self.samples.extend(samples.iter().map(device_sample));
        unsafe {
            ffi::rocm_intensity_samples(
                stream.stream.raw,
                self.samples.as_ptr(),
                self.samples.len() as u32,
            )
        };
    }
}

impl RocmIntensity {
    /// Call after [`init_multiresolution_map`]. `resolution` is the base
    /// resolution of the map.
    pub fn new(
        stream: &Stream,
        settings: pelorus_localmap::IntensitySettings,
        resolution: f64,
    ) -> Self {
        // An image covers the voxel seen along its normal, at most its diagonal.
        let side = (3f64.sqrt() * resolution / settings.pixel_size).ceil() as u32 + 2;
        assert!(
            side * side <= 1024,
            "intensity images of {side} x {side} pixels exceed the ROCm limit"
        );
        unsafe {
            ffi::rocm_intensity_init(
                stream.stream.raw,
                settings.max_images as u32,
                side,
                settings.pixel_size,
                settings.normal_tolerance_deg.to_radians().cos(),
            )
        };
        Self {
            settings,
            resolution,
            host: std::sync::Mutex::new(IntensityHost {
                pool: pelorus_localmap::ImagePool::new(settings.max_images),
                groups: Vec::new(),
                last_group_count: 0,
                slots: std::collections::HashMap::default(),
                images: vec![None; settings.max_images],
                pending: Vec::new(),
                views: Vec::new(),
                samples: Vec::new(),
                down: Vec::new(),
                loaded: None,
            }),
        }
    }

    fn host(&self) -> std::sync::MutexGuard<'_, IntensityHost> {
        self.host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn image_count(&self) -> usize {
        self.host().pool.len()
    }

    /// The image-level cells of the last scan as (cell, slot before it, points).
    pub fn last_groups(&self) -> Vec<([i32; 3], i32, u32)> {
        let host = self.host();
        host.groups
            .iter()
            .take(host.last_group_count)
            .map(|g| ([g.cell.x, g.cell.y, g.cell.z], g.slot, g.points))
            .collect()
    }

    /// Put the full scan of this registration on the device. The selection
    /// and the integration of the scan both read it from there. With
    /// `normalization`, the device brings the intensities of its copy onto
    /// the 0..1 scale as `pelorus_localmap::normalize_scan_intensity` does,
    /// up to the order of the additions in each cell sum, and `points` keeps
    /// the raw ones.
    pub fn load_scan(
        &self,
        stream: &Stream,
        points: &[PointXYZIT],
        normalization: Option<pelorus_localmap::ScanNormalization>,
    ) {
        let mut host = self.host();
        host.sync(stream);
        let normalization = match normalization {
            None => ffi::ScanNormalization {
                mode: 0,
                scale: 0.0,
            },
            Some(n) => ffi::ScanNormalization {
                mode: if n.preprocessed { 2 } else { 1 },
                scale: n.scale,
            },
        };
        unsafe {
            ffi::rocm_intensity_upload(
                stream.stream.raw,
                points.as_ptr() as *const ffi::Point,
                points.len() as u32,
                normalization,
            )
        };
        host.loaded = Some(points.len());
    }

    /// The scan `load_scan` put on the device, as the device holds it.
    pub fn loaded_scan(&self, stream: &Stream) -> Vec<PointXYZIT> {
        let mut host = self.host();
        host.sync(stream);
        let mut out = vec![PointXYZIT::default(); host.loaded.unwrap_or(0)];
        unsafe {
            ffi::rocm_intensity_scan(
                stream.stream.raw,
                out.as_mut_ptr() as *mut ffi::Point,
                out.len() as u32,
            )
        };
        out
    }

    /// Update the images with the scan `load_scan` holds, after the map took it.
    pub fn integrate(
        &mut self,
        stream: &Stream,
        points: &[PointXYZIT],
        pose: &nalgebra::Isometry3<f64>,
        scan: usize,
    ) {
        let host = self
            .host
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        host.sync(stream);
        host.expect_scan(points);
        host.groups.resize(
            points.len(),
            ffi::IntensityGroup {
                cell: ffi::IntensityCell { x: 0, y: 0, z: 0 },
                slot: -1,
                points: 0,
            },
        );
        let n = unsafe {
            ffi::rocm_intensity_groups(
                stream.stream.raw,
                device_pose(pose),
                host.groups.as_mut_ptr(),
                host.groups.len() as u32,
            )
        } as usize;
        host.last_group_count = n;
        let groups: Vec<pelorus_localmap::PoolGroup> = host.groups[..n]
            .iter()
            .map(|g| pelorus_localmap::PoolGroup {
                cell: [g.cell.x, g.cell.y, g.cell.z],
                slot: (g.slot >= 0).then_some(g.slot as u32),
                points: g.points as usize,
            })
            .collect();
        let plan = host.pool.plan(&groups, scan);
        for &slot in &plan.evicted {
            host.forget(slot);
        }
        host.pending.clear();
        host.pending.extend(groups.iter().map(|g| g.slot));
        for &(group, slot) in &plan.assigned {
            let cell = groups[group].cell;
            host.images[slot as usize] = Some((cell, None));
            host.slots.insert(cell, slot);
            host.pending[group] = Some(slot);
        }
        let assigned: Vec<ffi::IntensityAssign> = plan
            .assigned
            .iter()
            .map(|&(group, slot)| ffi::IntensityAssign {
                group: group as u32,
                slot,
            })
            .collect();
        unsafe {
            ffi::rocm_intensity_apply(
                stream.stream.raw,
                plan.evicted.as_ptr(),
                plan.evicted.len() as u32,
                assigned.as_ptr(),
                assigned.len() as u32,
            )
        };
    }

    /// The image views of `cells`, as `IVoxHashMap::intensity_view`.
    pub fn views(
        &self,
        stream: &Stream,
        cells: &[[i32; 3]],
    ) -> Vec<Option<pelorus_localmap::ImageView>> {
        let mut host = self.host();
        host.sync(stream);
        cells.iter().map(|cell| host.view(cell)).collect()
    }

    /// Points for photometric rows, as `IVoxHashMap::sample_intensity`. The
    /// device keeps the scan for the integration and the samples for the rows.
    pub fn sample(
        &self,
        stream: &Stream,
        points: &[PointXYZIT],
        pose: &nalgebra::Isometry3<f64>,
    ) -> Vec<pelorus_localmap::IntensitySample> {
        if self.settings.voxels == 0 {
            return Vec::new();
        }
        let mut host = self.host();
        host.sync(stream);
        host.expect_scan(points);
        host.down.resize(
            points.len(),
            ffi::IntensityDown {
                index: 0,
                intensity: 0.0,
            },
        );
        let n = unsafe {
            ffi::rocm_intensity_downsample(
                stream.stream.raw,
                self.settings.downsample_resolution,
                device_pose(pose),
                self.resolution.recip(),
                host.down.as_mut_ptr(),
                host.down.len() as u32,
            )
        } as usize;
        // The device hands the points over in the cell order the candidates
        // sort them into, ascending inside a cell. The stable sort keeps that
        // order, so the candidates equal those of an ascending input, and the
        // sort finds the input already sorted.
        // The intensities are the ones the device holds, normalized there
        // or on the host.
        let down: Vec<usize> = host.down[..n].iter().map(|d| d.index as usize).collect();
        let intensities: Vec<f32> = host.down[..n].iter().map(|d| d.intensity).collect();
        let candidates = pelorus_localmap::IntensityCandidates::from_device(
            self.resolution,
            points,
            pose,
            &down,
            &intensities,
        );
        let views: Vec<Option<pelorus_localmap::ImageView>> =
            candidates.cells().map(|cell| host.view(&cell)).collect();
        let samples = candidates.select(&self.settings, &views);
        host.stage_samples(stream, &samples);
        samples
    }

    /// The weighted photometric row of each sample, as `IVoxHashMap::photometric_row`.
    /// One dispatch and one read-back when `samples` came from [`sample`](Self::sample).
    pub fn rows(
        &self,
        stream: &Stream,
        samples: &[pelorus_localmap::IntensitySample],
        pose: &nalgebra::Isometry3<f64>,
    ) -> Vec<Option<pelorus_localmap::PhotometricResidual>> {
        let mut host = self.host();
        host.stage_samples(stream, samples);
        let mut rows = vec![
            ffi::IntensityRow {
                valid: 0,
                residual: 0.0,
                gradient: [0.0; 3],
            };
            samples.len()
        ];
        unsafe {
            ffi::rocm_intensity_rows(
                stream.stream.raw,
                rows.len() as u32,
                device_pose(pose),
                self.settings.weight,
                self.settings.huber,
                rows.as_mut_ptr(),
            )
        };
        rows.iter()
            .map(|r| {
                (r.valid != 0).then(|| pelorus_localmap::PhotometricResidual {
                    residual: r.residual,
                    gradient: nalgebra::Vector3::from(r.gradient),
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bucket selection of the multiresolution eviction ranks the first
    /// `excess` cells exactly like a full sort by the age/support ratio, as
    /// pelorus_vulkan's `eviction_selection_matches_a_full_ranking`. Empty
    /// cells never reach the eviction, the merge drops them first.
    #[test]
    fn eviction_selection_matches_a_full_ranking() {
        static MAP: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _lock = MAP.lock().unwrap_or_else(|e| e.into_inner());
        let stream = Stream::new();
        cleanup_map();
        init_multiresolution_map(&stream, 1000, 0.5, 1.0);
        let scan = 5000u32;
        for (n, spread) in [(1usize, 3u32), (300, 7), (5000, 50), (70_000, 2000)] {
            // Few distinct ages and counts give many equal ratios, ties broken
            // by key. Huge counts push the ratios to f32 rounding.
            let keys: Vec<[i32; 3]> = (0..n as u64)
                .map(|i| {
                    [
                        (i.wrapping_mul(2654435761) % 1031) as i32 - 515,
                        (i % 13) as i32 - 6,
                        (i % 5) as i32 - 2,
                    ]
                })
                .collect();
            let scans: Vec<u32> = (0..n as u64)
                .map(|i| scan - (i.wrapping_mul(40503) % u64::from(spread)) as u32)
                .collect();
            let counts: Vec<u64> = (0..n as u64)
                .map(|i| match i % 11 {
                    0 => (1u64 << 60) + i,
                    1 => (1u64 << 40) + i * 3,
                    _ => 1 + i.wrapping_mul(7919) % 64,
                })
                .collect();
            let mut expected: Vec<u32> = (0..n as u32).collect();
            expected.sort_by(|&a, &b| {
                let (a, b) = (a as usize, b as usize);
                let pa = u128::from(scan - scans[a]) * u128::from(counts[b]);
                let pb = u128::from(scan - scans[b]) * u128::from(counts[a]);
                pb.cmp(&pa).then(keys[a].cmp(&keys[b]))
            });
            for excess in [1, n / 100 + 1, n / 3 + 1, n] {
                let mut ranked = vec![0u32; n];
                let candidates = unsafe {
                    ffi::rocm_rank_eviction_for_test(
                        stream.stream.raw,
                        keys.as_ptr() as *const i32,
                        scans.as_ptr(),
                        counts.as_ptr(),
                        n as u32,
                        excess as u32,
                        scan,
                        ranked.as_mut_ptr(),
                    )
                } as usize;
                assert!(candidates >= excess && candidates <= n);
                assert_eq!(
                    &ranked[..excess],
                    &expected[..excess],
                    "n={n} excess={excess} candidates={candidates}"
                );
            }
        }
        cleanup_map();
    }

    #[test]
    fn cloud_gpu_roundtrip() {
        let stream = Stream::new();
        let cloud = vec![
            PointXYZIT {
                x: 1.0,
                y: 0.0,
                z: 1.5,
                intensity: 0.0,
                timestamp: 2.0,
            },
            PointXYZIT {
                x: 2.0,
                y: 0.0,
                z: 1.5,
                intensity: 0.0,
                timestamp: 3.0,
            },
            PointXYZIT {
                x: 3.0,
                y: 0.0,
                z: 1.5,
                intensity: 0.0,
                timestamp: 4.0,
            },
        ];
        let gpu = RocmBuffer::from_cloud(&stream, &cloud);
        let cpu = gpu.into_cloud(&stream);
        for i in 0..cloud.len() {
            assert_eq!(cpu[i], cloud[i]);
        }
    }
}
