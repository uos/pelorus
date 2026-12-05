use crate::ActiveBackend;
use crate::ImuEkfPrediction;
use crate::eqf::{Eqf, SO3, skew_symmetric_na};
use crate::imu::ImuProcessing;
use alloc::sync::Arc;
use alloc::vec::Vec;
use nalgebra::*;
#[cfg(not(feature = "rayon"))]
use pelorus_core::adaptive_execution::ExecutionMode;
#[cfg(feature = "rayon")]
use pelorus_core::adaptive_execution::{AdaptiveExecutionPlanner, ExecutionMode, HeavyPhase};
#[cfg(feature = "rayon")]
use pelorus_core::sync::Mutex;
use pelorus_core::sync::RwLock;
use pelorus_core::timing::RuntimeEvaluator;
use pelorus_core::{ImuParameters, KinematicModel, PointXYZIT};
use pelorus_core::{Origin, Real};
use pelorus_localmap::*;
use pelorus_sync::LocatedBufferView;
#[cfg(feature = "rayon")]
use rayon::prelude::*;
use ros_pointcloud2::prelude::*;

#[cfg(feature = "cuda")]
use pelorus_cuda::CudaBuffer;
#[cfg(feature = "metal")]
use pelorus_metal::MetalBuffer;
#[cfg(feature = "vulkan")]
use pelorus_vulkan::VulkanBuffer;

pub enum GpuPlanesBuffer {
    #[cfg(feature = "cuda")]
    Cuda(CudaBuffer),
    #[cfg(feature = "metal")]
    Metal(MetalBuffer),
    #[cfg(feature = "vulkan")]
    Vulkan(VulkanBuffer),
}

/// Filter and execution settings of a [`RegistrationState`].
#[derive(Debug, Clone, Copy)]
pub struct RegistrationSettings {
    pub gravity: Real,
    pub laser_point_noise_cov: Real,
    pub ekf_max_iterations: usize,
    /// Filter iterations per scan that search correspondences. The later
    /// iterations reuse the matches of the last search.
    pub correspondence_searches: usize,
    pub parallelism_decision_threshold_stddevs: Real,
    pub parallelism_decision_samples_per_mode: usize,
    pub parallelism_execution_policy: pelorus_core::adaptive_execution::ExecutionPolicy,
}

impl RegistrationSettings {
    /// The given filter settings, with everything else from `default.rl`.
    pub fn new(gravity: Real, laser_point_noise_cov: Real, ekf_max_iterations: usize) -> Self {
        let defaults = pelorus_core::LioConfig::defaults();
        Self {
            gravity,
            laser_point_noise_cov,
            ekf_max_iterations,
            correspondence_searches: defaults.correspondence_searches,
            parallelism_decision_threshold_stddevs: defaults
                .sync_params
                .parallelism_decision_threshold_stddevs,
            parallelism_decision_samples_per_mode: defaults
                .sync_params
                .parallelism_decision_samples_per_mode,
            parallelism_execution_policy: defaults.sync_params.parallelism_execution_policy,
        }
    }
}

/// How far the robot may move from the computation frame's origin before the
/// frame follows it. An `f32` resolves 7.6 µm at this distance.
pub const RECENTER_DISTANCE: Real = 64.0;

#[cfg(any(
    feature = "cuda",
    feature = "metal",
    feature = "vulkan",
    feature = "webgpu"
))]
enum DeviceHeightGrid {
    #[cfg(feature = "webgpu")]
    WebGpu,
    #[cfg(feature = "cuda")]
    Cuda(pelorus_cuda::CudaHeightGrid),
    #[cfg(feature = "metal")]
    Metal(pelorus_metal::MetalHeightGrid),
    #[cfg(feature = "vulkan")]
    Vulkan(pelorus_vulkan::VulkanHeightGrid),
}

#[cfg(any(
    feature = "cuda",
    feature = "metal",
    feature = "vulkan",
    feature = "webgpu"
))]
impl DeviceHeightGrid {
    fn update(
        &mut self,
        tiles: &[DeviceHeightTile],
        points: &[DeviceHeightObservation],
        scan: u32,
        #[cfg(feature = "webgpu")] webgpu: Option<&mut pelorus_wgpu::Correspondence>,
    ) -> anyhow::Result<()> {
        match self {
            #[cfg(feature = "webgpu")]
            Self::WebGpu => webgpu
                .ok_or_else(|| anyhow::anyhow!("WebGPU is disabled"))?
                .update_height_grid(tiles, points, scan),
            #[cfg(feature = "cuda")]
            Self::Cuda(grid) => {
                grid.update(tiles, points, scan);
                Ok(())
            }
            #[cfg(feature = "metal")]
            Self::Metal(grid) => {
                grid.update(tiles, points, scan);
                Ok(())
            }
            #[cfg(feature = "vulkan")]
            Self::Vulkan(grid) => {
                grid.update(tiles, points, scan);
                Ok(())
            }
        }
    }

    fn uses_host_queries(&self) -> bool {
        match self {
            #[cfg(feature = "webgpu")]
            Self::WebGpu => false,
            #[cfg(feature = "cuda")]
            Self::Cuda(grid) => grid.uses_host_queries(),
            #[cfg(feature = "metal")]
            Self::Metal(grid) => grid.uses_host_queries(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(grid) => grid.uses_host_queries(),
        }
    }

    async fn query(
        &mut self,
        queries: &[DeviceHeightQuery],
        results: &mut Vec<[f32; 4]>,
        #[cfg(feature = "webgpu")] webgpu: Option<&mut pelorus_wgpu::Correspondence>,
    ) -> anyhow::Result<()> {
        match self {
            #[cfg(feature = "webgpu")]
            Self::WebGpu => {
                webgpu
                    .ok_or_else(|| anyhow::anyhow!("WebGPU is disabled"))?
                    .query_height_grid(queries, results)
                    .await
            }
            #[cfg(feature = "cuda")]
            Self::Cuda(grid) => {
                grid.query(queries, results);
                Ok(())
            }
            #[cfg(feature = "metal")]
            Self::Metal(grid) => {
                grid.query(queries, results);
                Ok(())
            }
            #[cfg(feature = "vulkan")]
            Self::Vulkan(grid) => {
                grid.query(queries, results);
                Ok(())
            }
        }
    }

    fn host_pixels(&mut self) -> Option<&[DeviceHeightPixel]> {
        match self {
            #[cfg(feature = "webgpu")]
            Self::WebGpu => None,
            #[cfg(feature = "cuda")]
            Self::Cuda(grid) => grid.host_pixels(),
            #[cfg(feature = "metal")]
            Self::Metal(grid) => grid.host_pixels(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(grid) => grid.host_pixels(),
        }
    }
}

pub struct RegistrationState {
    /// Where the computation frame of the filter and the map sits in the world.
    pub origin: Origin,
    pub ekf: Eqf,
    pub imu_processing: ImuProcessing,
    pub map: IVoxHashMap,
    height_grid: Option<HeightGridMap>,
    #[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
    height_grid_backend: ActiveBackend,
    #[cfg(any(
        feature = "cuda",
        feature = "metal",
        feature = "vulkan",
        feature = "webgpu"
    ))]
    device_height_grid: Option<DeviceHeightGrid>,
    #[cfg(any(
        feature = "cuda",
        feature = "metal",
        feature = "vulkan",
        feature = "webgpu"
    ))]
    height_grid_tiles: Vec<DeviceHeightTile>,
    #[cfg(any(
        feature = "cuda",
        feature = "metal",
        feature = "vulkan",
        feature = "webgpu"
    ))]
    height_grid_pixels: Vec<DeviceHeightObservation>,
    #[cfg(all(
        any(
            feature = "cuda",
            feature = "metal",
            feature = "vulkan",
            feature = "webgpu"
        ),
        feature = "rayon"
    ))]
    parallel_height_projection: bool,
    pub laser_point_noise_cov: Real,
    pub ekf_max_iterations: usize,
    pub correspondence_searches: usize,
    pub base_to_lidar: Isometry3<Real>,
    pub planes_cpu_buffer: Vec<PointXYZINormal>,
    pub planes_gpu_buffer: Option<GpuPlanesBuffer>,
    #[cfg(feature = "rayon")]
    execution_planner: Arc<Mutex<AdaptiveExecutionPlanner>>,
    #[cfg(feature = "vulkan")]
    pub planes_vulkan_download_buffer: Vec<pelorus_vulkan::PointNormal>,
    #[cfg(feature = "vulkan")]
    pub planes_vulkan_counter_buffer: [u32; 3],
}

impl RegistrationState {
    #[cfg(feature = "webgpu")]
    pub(crate) fn enable_webgpu_height_grid(&mut self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.height_grid
                .as_ref()
                .is_some_and(|grid| grid.tile_count() == 0),
            "enable WebGPU height storage before processing scans"
        );
        anyhow::ensure!(
            self.device_height_grid.is_none(),
            "a native height backend is already active"
        );
        self.height_grid
            .as_mut()
            .unwrap()
            .enable_device_host_fallback();
        #[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
        {
            self.height_grid_backend = ActiveBackend::Cpu;
        }
        self.device_height_grid = Some(DeviceHeightGrid::WebGpu);
        Ok(())
    }

    pub(crate) fn enable_height_grid(&mut self, config: &pelorus_core::LioConfig) {
        self.height_grid = Some(HeightGridMap::new(
            config.map_height_grid_informed_sampling,
            config.map_height_grid_smooth_geometry,
            config.map_height_grid_intensity_scale,
        ));
        self.height_grid
            .as_mut()
            .unwrap()
            .set_intensity_preprocessed(config.sync_params.photometric.is_some());
        #[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
        {
            self.height_grid_backend = ActiveBackend::detect(config);
        }
    }

    #[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
    pub fn pending_height_grid_backend(&self) -> &ActiveBackend {
        &self.height_grid_backend
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn uses_vulkan_height_grid(&self) -> bool {
        matches!(self.height_grid_backend, ActiveBackend::Vulkan(_))
            || matches!(self.device_height_grid, Some(DeviceHeightGrid::Vulkan(_)))
    }

    pub(crate) fn release_gpu_buffers(&mut self) {
        self.planes_gpu_buffer = None;
        #[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
        {
            self.device_height_grid = None;
            self.height_grid_backend = ActiveBackend::Cpu;
        }
    }

    pub fn set_lidar_to_imu(&mut self, transform: Isometry3<Real>) {
        assert!(
            !self.ekf.initialized,
            "Cannot change startup extrinsics after initialization"
        );
        self.imu_processing.set_lidar_to_imu(&transform);
        self.ekf.state.offset_t_l_i = transform.translation.vector;
        self.ekf.state.offset_r_l_i =
            SO3::try_from_mat(transform.rotation.to_rotation_matrix().matrix()).unwrap();
    }

    /// Moves the computation frame onto the robot once it is more than
    /// [`RECENTER_DISTANCE`] away, and with it the filter state and the map.
    /// Returns how far the frame moved, in its old coordinates.
    ///
    /// Only the CPU map can move. The GPU backends keep theirs, so their
    /// frame stays where it is.
    pub fn recenter(&mut self) -> Option<Vector3<Real>> {
        let shift = self
            .origin
            .recentering(&self.ekf.state.pos, RECENTER_DISTANCE)?;
        let cells = shift.map(|c| i32::try_from(c).ok());
        let cells = [cells[0]?, cells[1]?, cells[2]?];
        let metres = self.origin.shift_in_metres(shift);
        // The error state is measured about the anchor, which moves along, so
        // the covariance stays as it is.
        self.ekf.state.pos -= metres;
        self.ekf.anchor -= metres;
        self.ekf.shift_planar(&metres);
        self.imu_processing.shift(&metres);
        self.map.shift_origin(cells);
        if let Some(grid) = &mut self.height_grid {
            grid.shift(metres.cast());
        }
        for (axis, cells) in shift.iter().enumerate() {
            self.origin.cells[axis] += cells;
        }
        Some(metres)
    }

    pub(crate) fn set_linear_velocity(&mut self, velocity: Vector3<Real>) {
        self.ekf.state.vel = velocity;
    }

    pub fn get_distributions(&self) -> Vec<VoxelDistribution> {
        self.map.get_distributions()
    }

    pub fn get_distributions_with_lru_scores(
        &self,
    ) -> Vec<pelorus_localmap::localmap::VoxelDistributionLru> {
        self.map.get_distributions_with_lru_scores()
    }

    pub fn get_distributions_with_levels(
        &self,
    ) -> Vec<(pelorus_localmap::localmap::VoxelDistributionLru, u8)> {
        self.map.get_distributions_with_levels()
    }

    fn ensure_cloud_matches_backend(
        backend: &ActiveBackend,
        cloud: &LocatedBufferView<PointXYZIT>,
    ) -> anyhow::Result<()> {
        match backend {
            ActiveBackend::Cpu => {
                if !matches!(cloud, LocatedBufferView::Ram(_)) {
                    anyhow::bail!("CPU backend requires RAM buffer");
                }
            }
            #[cfg(feature = "cuda")]
            ActiveBackend::Cuda(_) => {
                if !matches!(cloud, LocatedBufferView::Cuda { .. }) {
                    anyhow::bail!("CUDA backend requires CUDA buffer");
                }
            }
            #[cfg(feature = "metal")]
            ActiveBackend::Metal(_) => {
                if !matches!(cloud, LocatedBufferView::Metal { .. }) {
                    anyhow::bail!("Metal backend requires Metal buffer");
                }
            }
            #[cfg(feature = "vulkan")]
            ActiveBackend::Vulkan(_) => {
                if !matches!(cloud, LocatedBufferView::Vulkan { .. }) {
                    anyhow::bail!("Vulkan backend requires Vulkan buffer");
                }
            }
        }
        Ok(())
    }

    fn ensure_gpu_planes_buffer_matches_backend(
        backend: &ActiveBackend,
        #[allow(unused)] planes_gpu_buffer: &Option<GpuPlanesBuffer>,
    ) -> anyhow::Result<()> {
        match backend {
            ActiveBackend::Cpu => {}
            #[cfg(feature = "cuda")]
            ActiveBackend::Cuda(_) => {
                if !matches!(planes_gpu_buffer, Some(GpuPlanesBuffer::Cuda(_))) {
                    anyhow::bail!("CUDA backend: GPU planes buffer not allocated");
                }
            }
            #[cfg(feature = "metal")]
            ActiveBackend::Metal(_) => {
                if !matches!(planes_gpu_buffer, Some(GpuPlanesBuffer::Metal(_))) {
                    anyhow::bail!("Metal backend: GPU planes buffer not allocated");
                }
            }
            #[cfg(feature = "vulkan")]
            ActiveBackend::Vulkan(_) => {
                if !matches!(planes_gpu_buffer, Some(GpuPlanesBuffer::Vulkan(_))) {
                    anyhow::bail!("Vulkan backend: GPU planes buffer not allocated");
                }
            }
        }
        Ok(())
    }

    pub fn new(
        map: IVoxHashMap,
        imu_params: &ImuParameters,
        lidar_to_imu: &Isometry3<Real>,
        base_to_lidar: &Isometry3<Real>,
        settings: RegistrationSettings,
        initial_guess: Option<ImuEkfPrediction>,
    ) -> Self {
        let RegistrationSettings {
            gravity,
            laser_point_noise_cov,
            ekf_max_iterations,
            correspondence_searches,
            parallelism_decision_threshold_stddevs,
            parallelism_decision_samples_per_mode,
            parallelism_execution_policy,
        } = settings;
        #[cfg(not(feature = "rayon"))]
        let _ = (
            parallelism_decision_threshold_stddevs,
            parallelism_decision_samples_per_mode,
            parallelism_execution_policy,
        );
        let mut ekf = Eqf::new(gravity, *base_to_lidar);
        // The configured extrinsic is the starting point either way. This only
        // decides whether the filter is allowed to move it afterwards.
        ekf.extrinsic_est = imu_params.estimate_extrinsic_online;
        if let Some(guess) = initial_guess {
            ekf.state.pos = guess.pose.translation.vector;
            ekf.state.rot =
                SO3::try_from_mat(guess.pose.rotation.to_rotation_matrix().matrix()).unwrap();
            ekf.state.vel = guess.linear_velocity;
            ekf.state.ba = guess.accel_bias;
            ekf.state.bg = guess.gyro_bias;
            ekf.state.offset_r_l_i = SO3::try_from_mat(
                guess
                    .lidar_imu_extrinsic
                    .rotation
                    .to_rotation_matrix()
                    .matrix(),
            )
            .unwrap();
            ekf.state.offset_t_l_i = guess.lidar_imu_extrinsic.translation.vector;
        }

        Self {
            origin: Origin::new(pelorus_core::real(map.origin_cell())),
            ekf,
            imu_processing: ImuProcessing::new(imu_params, lidar_to_imu, base_to_lidar),
            map,
            height_grid: None,
            #[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
            height_grid_backend: ActiveBackend::Cpu,
            #[cfg(any(
                feature = "cuda",
                feature = "metal",
                feature = "vulkan",
                feature = "webgpu"
            ))]
            device_height_grid: None,
            #[cfg(any(
                feature = "cuda",
                feature = "metal",
                feature = "vulkan",
                feature = "webgpu"
            ))]
            height_grid_tiles: Vec::new(),
            #[cfg(any(
                feature = "cuda",
                feature = "metal",
                feature = "vulkan",
                feature = "webgpu"
            ))]
            height_grid_pixels: Vec::new(),
            #[cfg(all(
                any(
                    feature = "cuda",
                    feature = "metal",
                    feature = "vulkan",
                    feature = "webgpu"
                ),
                feature = "rayon"
            ))]
            parallel_height_projection: parallelism_execution_policy
                != pelorus_core::adaptive_execution::ExecutionPolicy::SingleCore,
            laser_point_noise_cov,
            ekf_max_iterations,
            correspondence_searches,
            base_to_lidar: *base_to_lidar,
            planes_cpu_buffer: Vec::new(),
            planes_gpu_buffer: None,
            #[cfg(feature = "rayon")]
            execution_planner: Arc::new(Mutex::new(AdaptiveExecutionPlanner::new(
                pelorus_core::double(parallelism_decision_threshold_stddevs),
                parallelism_decision_samples_per_mode,
                parallelism_execution_policy,
            ))),
            #[cfg(feature = "vulkan")]
            planes_vulkan_download_buffer: Vec::new(),
            #[cfg(feature = "vulkan")]
            planes_vulkan_counter_buffer: [0; 3],
        }
    }

    fn execution_mode(&self, phase: pelorus_core::adaptive_execution::HeavyPhase) -> ExecutionMode {
        #[cfg(feature = "rayon")]
        {
            self.execution_planner.lock().mode_for(phase)
        }
        #[cfg(not(feature = "rayon"))]
        {
            let _ = phase;
            ExecutionMode::Sequential
        }
    }

    fn record_execution(
        &self,
        phase: pelorus_core::adaptive_execution::HeavyPhase,
        mode: ExecutionMode,
        normalized_duration: Real,
    ) {
        #[cfg(feature = "rayon")]
        if let Some(decision) = self.execution_planner.lock().record(
            phase,
            mode,
            pelorus_core::double(normalized_duration),
        ) {
            log::info!(
                "{}: using {} ({:.2}x faster)",
                phase.name(),
                decision.mode.name(),
                decision.speedup,
            );
        }
        #[cfg(not(feature = "rayon"))]
        let _ = (phase, mode, normalized_duration);
    }

    fn add_to_map(
        &mut self,
        cloud: &LocatedBufferView<PointXYZIT>,
        full_cloud: Option<&[PointXYZIT]>,
        pose: Isometry3<Real>,
        scan_id: usize,
        #[cfg(feature = "webgpu")] mut webgpu: Option<&mut pelorus_wgpu::Correspondence>,
    ) -> anyhow::Result<()> {
        #[allow(irrefutable_let_patterns)]
        let LocatedBufferView::Ram(cloud) = cloud else {
            anyhow::bail!("CPU add_to_map called with non-RAM buffer");
        };

        let mode = self.execution_mode(pelorus_core::adaptive_execution::HeavyPhase::MapUpdate);
        #[cfg(any(
            feature = "cuda",
            feature = "metal",
            feature = "vulkan",
            feature = "webgpu"
        ))]
        let updated_device = if let (Some(grid), Some(device)) =
            (&mut self.height_grid, &mut self.device_height_grid)
        {
            #[cfg(feature = "rayon")]
            let parallel_projection = self.parallel_height_projection;
            #[cfg(not(feature = "rayon"))]
            let parallel_projection = false;
            let scan = grid.stage_device_update(
                full_cloud.unwrap_or(cloud),
                &pose,
                mode,
                parallel_projection,
                &mut self.height_grid_tiles,
                &mut self.height_grid_pixels,
            );
            // The plane-map update can run while the device integrates the pixels.
            if let Err(error) = device.update(
                &self.height_grid_tiles,
                &self.height_grid_pixels,
                scan,
                #[cfg(feature = "webgpu")]
                webgpu.as_deref_mut(),
            ) {
                #[cfg(feature = "webgpu")]
                if matches!(device, DeviceHeightGrid::WebGpu) {
                    log::warn!("WebGPU height update disabled: {error:#}");
                    self.device_height_grid = None;
                } else {
                    return Err(error);
                }
                #[cfg(not(feature = "webgpu"))]
                return Err(error);
            }
            true
        } else {
            false
        };
        #[cfg(not(any(
            feature = "cuda",
            feature = "metal",
            feature = "vulkan",
            feature = "webgpu"
        )))]
        let updated_device = false;
        if let Some(normalized_duration) = self
            .map
            .add_with_execution_mode(cloud, &pose, scan_id, mode)
        {
            self.record_execution(
                pelorus_core::adaptive_execution::HeavyPhase::MapUpdate,
                mode,
                normalized_duration,
            );
        }
        if !updated_device && let Some(grid) = &mut self.height_grid {
            grid.update(full_cloud.unwrap_or(cloud), &pose, mode);
        }
        Ok(())
    }

    pub fn get_entire_map(&self) -> Vec<nalgebra::Point3<f32>> {
        self.map.get_entire_map()
    }

    pub fn clear_localmap(&mut self, backend: &ActiveBackend) {
        self.map.clear();
        if let Some(grid) = &mut self.height_grid {
            grid.clear();
        }
        match backend {
            ActiveBackend::Cpu => {}
            #[cfg(feature = "cuda")]
            ActiveBackend::Cuda(_) => pelorus_cuda::cleanup_map(),
            #[cfg(feature = "metal")]
            ActiveBackend::Metal(_) => pelorus_metal::cleanup_map(),
            #[cfg(feature = "vulkan")]
            ActiveBackend::Vulkan(_) => pelorus_vulkan::cleanup_map(),
        }
    }

    pub fn get_odometry_covariances(&self) -> ([Real; 36], [Real; 9]) {
        let pose_cov = self.get_output_pose_covariance(&Isometry3::identity());
        let mut vel_cov = [0.0; 9];
        for i in 0..3 {
            for j in 0..3 {
                vel_cov[i * 3 + j] = self.ekf.cov[(i + 12, j + 12)];
            }
        }
        (pose_cov, vel_cov)
    }

    pub fn get_output_pose_covariance(&self, lidar_to_output: &Isometry3<Real>) -> [Real; 36] {
        output_pose_covariance(&self.ekf, lidar_to_output)
    }

    /// Twist covariance of the IMU frame itself.
    pub fn get_twist_covariance_6x6(&self) -> [Real; 36] {
        self.get_output_twist_covariance(&crate::Registration::get_state(self).pose)
    }

    pub fn get_output_twist_covariance(&self, output_pose: &Isometry3<Real>) -> [Real; 36] {
        output_twist_covariance(&self.ekf, output_pose, &self.imu_processing.ekf_cov_gyr)
    }
}

pub(crate) fn output_pose_covariance(ekf: &Eqf, lidar_to_output: &Isometry3<Real>) -> [Real; 36] {
    let r_wi = ekf.state.rot.matrix();
    let r_il = ekf.state.offset_r_l_i.matrix();
    let r_lo = lidar_to_output.rotation.to_rotation_matrix();
    let t_lo = lidar_to_output.translation.vector;
    let t_io = ekf.state.offset_t_l_i + r_il * t_lo;
    let r_io = r_il * r_lo.matrix();

    // Output pose in the world frame, needed as the moment arm of the global
    // rotation error: p_out <- dp + exp(dtheta) p_out.
    let p_out = ekf.state.pos + r_wi * t_io;
    let r_out = r_wi * r_io;

    let mut jacobian = SMatrix::<Real, 6, 24>::zeros();
    jacobian
        .fixed_view_mut::<3, 3>(0, 0)
        .copy_from(&Matrix3::identity());
    jacobian
        .fixed_view_mut::<3, 3>(0, 3)
        .copy_from(&(-skew_symmetric_na(&(p_out - ekf.anchor))));
    jacobian
        .fixed_view_mut::<3, 3>(3, 3)
        .copy_from(&r_out.transpose());

    if ekf.extrinsic_est {
        // The extrinsic error is global too, so it enters the output pose exactly
        // like the navigation error: R_out <- exp(dtheta_ext) R_out.
        jacobian
            .fixed_view_mut::<3, 3>(0, 6)
            .copy_from(&(-skew_symmetric_na(&(p_out - ekf.anchor))));
        jacobian
            .fixed_view_mut::<3, 3>(0, 9)
            .copy_from(&Matrix3::identity());
        jacobian
            .fixed_view_mut::<3, 3>(3, 6)
            .copy_from(&r_out.transpose());
    }
    // Fixed extrinsics are exact. Their covariance block is only a placeholder
    // that keeps the filter covariance nonsingular, so it does not enter the
    // output pose.

    let cov = SMatrix::<Real, 24, 24>::from_fn(|row, col| ekf.cov[(row, col)]);
    let output_cov = jacobian * cov * jacobian.transpose();
    matrix6_to_array(output_cov)
}

/// Covariance of the twist [`crate::ImuEkfPrediction::body_twist`] reports for
/// `output_pose`. The angular velocity is one gyro sample minus the estimated
/// bias, so it carries the gyro noise `gyro_noise` (IMU frame) and the bias
/// uncertainty. The linear velocity carries the same through its lever arm.
pub(crate) fn output_twist_covariance(
    ekf: &Eqf,
    output_pose: &Isometry3<Real>,
    gyro_noise: &Matrix3<Real>,
) -> [Real; 36] {
    let r_ow = *output_pose.rotation.inverse().to_rotation_matrix().matrix();
    let r_wi = ekf.state.rot.matrix();
    let lever_arm = output_pose.translation.vector - ekf.state.pos;
    let lever_arm_hat = skew_symmetric_na(&lever_arm);

    // World-frame twist of the output frame, v_out = v - hat(r) w and
    // w = R_WI (gyro - bg). The equivariant velocity error is
    // v <- dv + exp(dtheta) v, so it picks up the rotation block through
    // -hat(v). The bias error is d_bg = R_WI (bg - bg_hat), so w moves by -d_bg.
    let mut jacobian = SMatrix::<Real, 6, 24>::zeros();
    jacobian
        .fixed_view_mut::<3, 3>(0, 3)
        .copy_from(&(-skew_symmetric_na(&ekf.state.vel)));
    jacobian
        .fixed_view_mut::<3, 3>(0, 12)
        .copy_from(&Matrix3::identity());
    jacobian
        .fixed_view_mut::<3, 3>(0, 15)
        .copy_from(&lever_arm_hat);
    jacobian
        .fixed_view_mut::<3, 3>(3, 15)
        .copy_from(&(-Matrix3::identity()));

    // The gyro noise enters w directly and v through the lever arm.
    let mut noise_jacobian = SMatrix::<Real, 6, 3>::zeros();
    noise_jacobian
        .fixed_view_mut::<3, 3>(0, 0)
        .copy_from(&(-lever_arm_hat));
    noise_jacobian
        .fixed_view_mut::<3, 3>(3, 0)
        .copy_from(&Matrix3::identity());
    let gyro_noise_world = r_wi * gyro_noise * r_wi.transpose();

    let cov = SMatrix::<Real, 24, 24>::from_fn(|row, col| ekf.cov[(row, col)]);
    let twist_cov_world = jacobian * cov * jacobian.transpose()
        + noise_jacobian * gyro_noise_world * noise_jacobian.transpose();

    let mut world_to_output = SMatrix::<Real, 6, 6>::zeros();
    world_to_output
        .fixed_view_mut::<3, 3>(0, 0)
        .copy_from(&r_ow);
    world_to_output
        .fixed_view_mut::<3, 3>(3, 3)
        .copy_from(&r_ow);
    matrix6_to_array(world_to_output * twist_cov_world * world_to_output.transpose())
}

fn matrix6_to_array(matrix: SMatrix<Real, 6, 6>) -> [Real; 36] {
    let mut out = [0.0; 36];
    for row in 0..6 {
        for col in 0..6 {
            out[row * 6 + col] = matrix[(row, col)];
        }
    }
    out
}

impl RegistrationState {
    pub async fn register_and_map_async(
        &mut self,
        scan: crate::RegistrationScan<'_>,
        ready_for_next: Option<&dyn crate::ReadyForNext>,
        eval: &mut RuntimeEvaluator,
        backend: &ActiveBackend,
        #[cfg(feature = "webgpu")] webgpu: Option<&mut pelorus_wgpu::Correspondence>,
    ) -> anyhow::Result<Option<crate::CloudRegisterResult>> {
        self.register_and_map_with_full_cloud(
            scan,
            None,
            ready_for_next,
            eval,
            backend,
            #[cfg(feature = "webgpu")]
            webgpu,
        )
        .await
    }

    pub(crate) async fn register_and_map_with_full_cloud(
        &mut self,
        scan: crate::RegistrationScan<'_>,
        full_cloud: Option<&[PointXYZIT]>,
        ready_for_next: Option<&dyn crate::ReadyForNext>,
        eval: &mut RuntimeEvaluator,
        backend: &ActiveBackend,
        #[cfg(feature = "webgpu")] mut webgpu: Option<&mut pelorus_wgpu::Correspondence>,
    ) -> anyhow::Result<Option<crate::CloudRegisterResult>> {
        #[cfg(feature = "webgpu")]
        if matches!(self.device_height_grid, Some(DeviceHeightGrid::WebGpu))
            && webgpu.as_ref().is_none_or(|gpu| gpu.failure().is_some())
        {
            self.device_height_grid = None;
        }
        let crate::RegistrationScan {
            cloud,
            imu_transform,
            lidar_timestamp,
            scan_id,
            map_only,
        } = scan;
        #[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
        {
            let backend = ::core::mem::replace(&mut self.height_grid_backend, ActiveBackend::Cpu);
            let host_queries = cloud.len() < 1536;
            let device = match backend {
                #[cfg(feature = "cuda")]
                ActiveBackend::Cuda(stream) => {
                    log::info!("Height grid: CUDA pixel storage, update and lookup");
                    Some(DeviceHeightGrid::Cuda(pelorus_cuda::CudaHeightGrid::new(
                        stream,
                        host_queries,
                    )))
                }
                #[cfg(feature = "metal")]
                ActiveBackend::Metal(stream) => {
                    // Shared-memory lookup avoids a GPU submission and wait on
                    // every filter iteration while pixel updates remain on Metal.
                    let host_queries = host_queries || stream.has_unified_memory();
                    log::info!("Height grid: Metal pixel storage, update and lookup");
                    Some(DeviceHeightGrid::Metal(
                        pelorus_metal::MetalHeightGrid::new(stream, host_queries),
                    ))
                }
                #[cfg(feature = "vulkan")]
                ActiveBackend::Vulkan(stream) => {
                    let grid = pelorus_vulkan::VulkanHeightGrid::with_stream(stream, host_queries)
                        .ok_or_else(|| {
                            anyhow::anyhow!("could not initialize Vulkan height grid")
                        })?;
                    log::info!("Height grid: Vulkan pixel storage, update and lookup");
                    Some(DeviceHeightGrid::Vulkan(grid))
                }
                _ => None,
            };
            if let Some(device) = device {
                if device.uses_host_queries() {
                    log::info!("Height grid: mapped pixel lookup");
                }
                self.device_height_grid = Some(device);
            }
        }
        let normalized_cloud = self.height_grid.as_ref().and_then(|grid| {
            #[allow(irrefutable_let_patterns)]
            let LocatedBufferView::Ram(points) = cloud else {
                return None;
            };
            grid.normalize_scan_intensity(full_cloud.unwrap_or(points))
        });
        let full_cloud = normalized_cloud.as_deref().or(full_cloud);
        let eval_cb = Arc::new(RwLock::new(&mut *eval));

        let map_empty = match backend {
            ActiveBackend::Cpu => self.map.is_empty(),
            #[cfg(feature = "cuda")]
            ActiveBackend::Cuda(_) => pelorus_cuda::get_map_size() == 0,
            #[cfg(feature = "metal")]
            ActiveBackend::Metal(_) => pelorus_metal::get_map_size() == 0,
            #[cfg(feature = "vulkan")]
            ActiveBackend::Vulkan(_) => pelorus_vulkan::get_map_size() == 0,
        };

        if map_only {
            Self::ensure_cloud_matches_backend(backend, cloud)?;
            match backend {
                ActiveBackend::Cpu => self.add_to_map(
                    cloud,
                    full_cloud,
                    imu_transform,
                    scan_id,
                    #[cfg(feature = "webgpu")]
                    webgpu.as_deref_mut(),
                )?,
                #[cfg(feature = "cuda")]
                ActiveBackend::Cuda(stream) => {
                    let LocatedBufferView::Cuda { buffer } = cloud else {
                        anyhow::bail!("CUDA backend requires CUDA buffer");
                    };
                    let transl = &imu_transform.translation.vector.into();
                    let rot_quat: pelorus_cuda::Quaternion = imu_transform.rotation.into();
                    pelorus_cuda::add_to_map(stream, buffer, transl, &rot_quat, scan_id);
                    // add_to_map is asynchronous. The next registration starts by
                    // reading the device-side map size on the host, so make the
                    // initial/map-only update visible before returning.
                    stream.sync();
                }
                #[cfg(feature = "metal")]
                ActiveBackend::Metal(stream) => {
                    let LocatedBufferView::Metal { buffer } = cloud else {
                        anyhow::bail!("Metal backend requires Metal buffer");
                    };
                    let transl = &imu_transform.translation.vector.into();
                    let rot_quat: pelorus_metal::Quaternion = imu_transform.rotation.into();
                    pelorus_metal::add_to_map(stream, buffer, transl, &rot_quat, scan_id);
                }
                #[cfg(feature = "vulkan")]
                ActiveBackend::Vulkan(stream) => {
                    let LocatedBufferView::Vulkan { buffer } = cloud else {
                        anyhow::bail!("Vulkan backend requires Vulkan buffer");
                    };
                    let transl = &imu_transform.translation.vector.into();
                    let rot_quat: pelorus_vulkan::Quaternion = imu_transform.rotation.into();
                    pelorus_vulkan::add_to_map(stream, buffer, transl, &rot_quat, scan_id);
                }
            }
            return Ok(None);
        }

        if !map_empty {
            #[allow(unreachable_patterns)]
            let extra: f32 = match backend {
                ActiveBackend::Cpu => 1.5,
                _ => 1.7,
            };
            let cloud_len_alloc = (extra * cloud.len() as f32).ceil() as usize;
            {
                eval_cb.write().start("ekf_correct").unwrap();
            }

            // Allocate / grow buffers based on the active backend
            match backend {
                ActiveBackend::Cpu => {
                    if self.planes_cpu_buffer.capacity() < cloud.len() {
                        // `reserve` counts from `len`, not `capacity`. Passing the
                        // capacity-relative amount can leave the buffer with less than
                        // `cloud.len()` capacity, which the `set_len(cloud.len())` in the
                        // GPU branches below would then overrun.
                        let additional =
                            cloud_len_alloc.saturating_sub(self.planes_cpu_buffer.len());
                        self.planes_cpu_buffer.reserve(additional);
                    }
                }
                #[cfg(feature = "cuda")]
                ActiveBackend::Cuda(stream) => {
                    if self.planes_cpu_buffer.capacity() < cloud.len() {
                        // `reserve` counts from `len`, not `capacity`. Passing the
                        // capacity-relative amount can leave the buffer with less than
                        // `cloud.len()` capacity, which the `set_len(cloud.len())` in the
                        // GPU branches below would then overrun.
                        let additional =
                            cloud_len_alloc.saturating_sub(self.planes_cpu_buffer.len());
                        self.planes_cpu_buffer.reserve(additional);
                    }
                    let needs_alloc = match &self.planes_gpu_buffer {
                        Some(GpuPlanesBuffer::Cuda(buf)) => buf.n < cloud.len(),
                        _ => true,
                    };
                    if needs_alloc {
                        self.planes_gpu_buffer = Some(GpuPlanesBuffer::Cuda(CudaBuffer::new(
                            stream,
                            std::mem::size_of::<PointXYZINormal>(),
                            cloud_len_alloc,
                        )));
                    }
                }
                #[cfg(feature = "metal")]
                ActiveBackend::Metal(stream) => {
                    if self.planes_cpu_buffer.capacity() < cloud.len() {
                        // `reserve` counts from `len`, not `capacity`. Passing the
                        // capacity-relative amount can leave the buffer with less than
                        // `cloud.len()` capacity, which the `set_len(cloud.len())` in the
                        // GPU branches below would then overrun.
                        let additional =
                            cloud_len_alloc.saturating_sub(self.planes_cpu_buffer.len());
                        self.planes_cpu_buffer.reserve(additional);
                    }
                    let needs_alloc = match &self.planes_gpu_buffer {
                        Some(GpuPlanesBuffer::Metal(buf)) => buf.n < cloud.len(),
                        _ => true,
                    };
                    if needs_alloc {
                        self.planes_gpu_buffer = Some(GpuPlanesBuffer::Metal(MetalBuffer::new(
                            stream,
                            std::mem::size_of::<pelorus_metal::PointNormal>(),
                            cloud_len_alloc,
                        )));
                    }
                }
                #[cfg(feature = "vulkan")]
                ActiveBackend::Vulkan(stream) => {
                    if self.planes_cpu_buffer.capacity() < cloud.len() {
                        // `reserve` counts from `len`, not `capacity`. Passing the
                        // capacity-relative amount can leave the buffer with less than
                        // `cloud.len()` capacity, which the `set_len(cloud.len())` in the
                        // GPU branches below would then overrun.
                        let additional =
                            cloud_len_alloc.saturating_sub(self.planes_cpu_buffer.len());
                        self.planes_cpu_buffer.reserve(additional);
                    }
                    if self.planes_vulkan_download_buffer.capacity() < cloud.len() {
                        let additional = cloud_len_alloc
                            .saturating_sub(self.planes_vulkan_download_buffer.len());
                        self.planes_vulkan_download_buffer.reserve(additional);
                    }
                    if self.planes_vulkan_download_buffer.len() < cloud.len() {
                        self.planes_vulkan_download_buffer
                            .resize(cloud_len_alloc, pelorus_vulkan::PointNormal::default());
                    }
                    let needs_alloc = match &self.planes_gpu_buffer {
                        Some(GpuPlanesBuffer::Vulkan(buf)) => buf.capacity() < cloud.len(),
                        _ => true,
                    };
                    if needs_alloc {
                        self.planes_gpu_buffer =
                            Some(GpuPlanesBuffer::Vulkan(pelorus_vulkan::VulkanBuffer::new(
                                stream,
                                std::mem::size_of::<pelorus_vulkan::PointNormal>(),
                                cloud_len_alloc,
                            )));
                    }
                }
            }
            Self::ensure_cloud_matches_backend(backend, cloud)?;
            Self::ensure_gpu_planes_buffer_matches_backend(backend, &self.planes_gpu_buffer)?;

            let planes_cpu_buffer_ptr = ::core::ptr::addr_of_mut!(self.planes_cpu_buffer);
            let planes_gpu_buffer_ptr = ::core::ptr::addr_of_mut!(self.planes_gpu_buffer);
            #[cfg(feature = "vulkan")]
            let planes_vulkan_download_buffer_ptr =
                ::core::ptr::addr_of_mut!(self.planes_vulkan_download_buffer);
            #[cfg(feature = "vulkan")]
            let planes_vulkan_counter_buffer_ptr =
                ::core::ptr::addr_of_mut!(self.planes_vulkan_counter_buffer);
            let map_ptr = ::core::ptr::addr_of!(self.map);
            let height_grid = self.height_grid.as_ref();
            #[cfg(any(
                feature = "cuda",
                feature = "metal",
                feature = "vulkan",
                feature = "webgpu"
            ))]
            let mut device_grid = self.device_height_grid.as_mut();
            #[cfg(any(
                feature = "cuda",
                feature = "metal",
                feature = "vulkan",
                feature = "webgpu"
            ))]
            let mut grid_queries = Vec::new();
            #[cfg(any(
                feature = "cuda",
                feature = "metal",
                feature = "vulkan",
                feature = "webgpu"
            ))]
            let mut grid_results = Vec::new();
            #[cfg(any(
                feature = "cuda",
                feature = "metal",
                feature = "vulkan",
                feature = "webgpu"
            ))]
            let mut grid_rows = Vec::new();
            #[cfg(any(
                feature = "cuda",
                feature = "metal",
                feature = "vulkan",
                feature = "webgpu"
            ))]
            let mut grid_world_points = Vec::new();
            #[cfg(feature = "rayon")]
            let execution_planner = Arc::clone(&self.execution_planner);

            #[cfg(not(any(feature = "cuda", feature = "metal", feature = "vulkan")))]
            let _ = planes_gpu_buffer_ptr;

            let eval_cb_inner = eval_cb.clone();
            let extrinsic_est = self.ekf.extrinsic_est;
            // Re-anchor before capturing: `correct` would otherwise move the anchor
            // after this closure had already captured the old value, and the
            // measurement Jacobian would be built about a different origin than the
            // one the filter is using.
            let anchor_pos = self.ekf.state.pos;
            self.ekf.set_anchor(anchor_pos);
            let anchor = self.ekf.anchor;

            // Later iterations reuse the coarse plane matches. Height residuals
            // and gradients are evaluated at the current pose on every iteration.
            let correspondence_searches = self.correspondence_searches.max(1);
            let mut model_iteration = 0usize;
            // Whether a search of this scan left matches to reuse.
            let mut searched = false;
            let mut fine_samples: Option<(Vec<PointXYZIT>, Vec<PointXYZIT>)> = None;

            #[cfg(feature = "webgpu")]
            if let Some(gpu) = webgpu.as_deref_mut() {
                let prepared = match cloud {
                    LocatedBufferView::Ram(points) if matches!(backend, ActiveBackend::Cpu) => {
                        gpu.prepare(&self.map, points)
                    }
                    _ => Err(anyhow::anyhow!("WebGPU requires a CPU map and cloud")),
                };
                if let Err(error) = prepared {
                    log::warn!("WebGPU disabled; using CPU correspondences: {error:#}");
                    gpu.disable(error);
                    webgpu = None;
                }
            }

            #[cfg(any(
                feature = "cuda",
                feature = "metal",
                feature = "vulkan",
                feature = "webgpu"
            ))]
            let mut height_query_error = None;
            #[cfg(any(
                feature = "cuda",
                feature = "metal",
                feature = "vulkan",
                feature = "webgpu"
            ))]
            let height_error = &mut height_query_error;
            #[cfg(feature = "webgpu")]
            let mut gpu_for_correction = webgpu.as_deref_mut();
            let correction = self.ekf.correct_async(
                self.laser_point_noise_cov,
                lidar_timestamp,
                self.ekf_max_iterations,
                eval_cb.clone(),
                async move |ekf_state: &crate::eqf::StateIKFom,
                            valid: &mut bool,
                            _converged: bool,
                            h: &mut faer::Col<crate::eqf::Real>,
                            h_x: &mut faer::Mat<crate::eqf::Real>,
                            num_measurements: &mut usize| {
                    let iteration = model_iteration;
                    model_iteration += 1;
                    let reuse = searched && iteration >= correspondence_searches;
                    if reuse {
                        eval_cb_inner
                            .write()
                            .start("ekf_correct/model/reuse")
                            .unwrap();
                    } else {
                        eval_cb_inner
                            .write()
                            .start("ekf_correct/model/planes")
                            .unwrap();
                    }
                    #[cfg(feature = "webgpu")]
                    let used_webgpu = if reuse {
                        false
                    } else if let Some(gpu) = gpu_for_correction.as_deref_mut() {
                        let pose = Isometry3::from_parts(
                            Translation3::from(ekf_state.pos),
                            *ekf_state.rot.quaternion(),
                        );
                        let offset = Isometry3::from_parts(
                            Translation3::from(ekf_state.offset_t_l_i),
                            *ekf_state.offset_r_l_i.quaternion(),
                        );
                        // The filter awaits this callback before touching its buffers again.
                        let out = unsafe { &mut *planes_cpu_buffer_ptr };
                        match gpu.query(&pose, &offset, out).await {
                            Ok(()) => true,
                            Err(error) => {
                                log::warn!("WebGPU disabled; using CPU correspondences: {error:#}");
                                gpu.disable(error);
                                gpu_for_correction = None;
                                if matches!(device_grid, Some(DeviceHeightGrid::WebGpu)) {
                                    device_grid = None;
                                }
                                false
                            }
                        }
                    } else {
                        false
                    };
                    #[cfg(not(feature = "webgpu"))]
                    let used_webgpu = false;
                    let mut eval_guard = eval_cb_inner.write();
                    let eval_actual = &mut **eval_guard;

                    // Try to retrieve previous GPU timing measurements (non-blocking)
                    let gpu_timings = match backend {
                        ActiveBackend::Cpu => None,
                        #[cfg(feature = "cuda")]
                        ActiveBackend::Cuda(_) => pelorus_cuda::try_get_gpu_timings(),
                        #[cfg(feature = "metal")]
                        ActiveBackend::Metal(_) => pelorus_metal::try_get_gpu_timings(),
                        #[cfg(feature = "vulkan")]
                        ActiveBackend::Vulkan(_) => pelorus_vulkan::try_get_gpu_timings(),
                    };
                    if let Some((planes_ms, add_to_map_ms)) = gpu_timings {
                        if planes_ms > 0.0 {
                            eval_actual.add_external_measurement(
                                "ekf_correct/model/planes/gpu",
                                planes_ms,
                            );
                        }
                        if add_to_map_ms > 0.0 {
                            eval_actual.add_external_measurement("map_update/gpu", add_to_map_ms);
                        }
                    }

                    // A search matches the points at the current state estimate. A reuse
                    // keeps the matches of the last search.
                    let planes: &mut Vec<PointXYZINormal> = match backend {
                        _ if reuse => unsafe { &mut *planes_cpu_buffer_ptr },
                        ActiveBackend::Cpu if used_webgpu => unsafe { &mut *planes_cpu_buffer_ptr },
                        ActiveBackend::Cpu => {
                            #[allow(irrefutable_let_patterns)]
                            let LocatedBufferView::Ram(cloud_pts) = cloud else {
                                *valid = false;
                                *num_measurements = 0;
                                return;
                            };
                            let planes_buf = unsafe { &mut *planes_cpu_buffer_ptr };
                            planes_buf.clear();
                            let map = unsafe { &*map_ptr };
                            // Match the GPU backends' f32 transform precision so CPU↔GPU
                            // plane selection stays numerically equivalent. GPU shaders do
                            // the lidar→imu→world transform in f32, with the state's
                            // quaternions cast to f32. Doing the same here keeps the
                            // query point, pd2 and score bit-close to the GPU path.
                            let offset_q_f32: nalgebra::UnitQuaternion<f32> =
                                (*ekf_state.offset_r_l_i.quaternion()).cast();
                            let offset_t_f32: nalgebra::Vector3<f32> =
                                ekf_state.offset_t_l_i.cast();
                            let pose_q_f32: nalgebra::UnitQuaternion<f32> =
                                (*ekf_state.pose().rotation().quaternion()).cast();
                            let pose_t_f32: nalgebra::Vector3<f32> = ekf_state
                                .pose()
                                .matrix()
                                .column(3)
                                .fixed_rows::<3>(0)
                                .into_owned()
                                .cast();

                            let point_to_plane = |point_local: &PointXYZIT| {
                                let p_l = nalgebra::Point3::new(
                                    point_local.x,
                                    point_local.y,
                                    point_local.z,
                                );
                                let p_imu = offset_q_f32 * p_l + offset_t_f32;
                                let p_world = pose_q_f32 * p_imu + pose_t_f32;
                                let query_point = PointXYZ::new(p_world.x, p_world.y, p_world.z);
                                let plane = map.plane_fit_from_distributions(&query_point)?;
                                let pd2 = plane[0] * p_world.x
                                    + plane[1] * p_world.y
                                    + plane[2] * p_world.z
                                    + plane[3];
                                let l2_sq = point_local.x * point_local.x
                                    + point_local.y * point_local.y
                                    + point_local.z * point_local.z;
                                let s = 1.0_f32
                                    - 0.9_f32 * pd2.abs() / l2_sq.max(1e-9_f32).sqrt().sqrt();
                                if s <= 0.9_f32 {
                                    None
                                } else {
                                    Some(PointXYZINormal::new(
                                        point_local.x,
                                        point_local.y,
                                        point_local.z,
                                        plane[3],
                                        plane[0],
                                        plane[1],
                                        plane[2],
                                    ))
                                }
                            };
                            #[cfg(feature = "rayon")]
                            let mode = execution_planner
                                .lock()
                                .mode_for(HeavyPhase::PlaneCorrespondence);
                            #[cfg(feature = "rayon")]
                            let started = pelorus_core::Instant::now();

                            #[cfg(feature = "rayon")]
                            match mode {
                                ExecutionMode::Sequential => {
                                    planes_buf.extend(cloud_pts.iter().filter_map(point_to_plane));
                                }
                                ExecutionMode::Rayon => {
                                    planes_buf.par_extend(
                                        cloud_pts.par_iter().filter_map(point_to_plane),
                                    );
                                }
                            }
                            #[cfg(not(feature = "rayon"))]
                            planes_buf.extend(cloud_pts.iter().filter_map(point_to_plane));
                            #[cfg(feature = "rayon")]
                            if let Some(decision) = execution_planner.lock().record(
                                HeavyPhase::PlaneCorrespondence,
                                mode,
                                started.elapsed().as_nanos() as f64 / cloud_pts.len().max(1) as f64,
                            ) {
                                log::info!(
                                    "{}: using {} ({:.2}x faster)",
                                    HeavyPhase::PlaneCorrespondence.name(),
                                    decision.mode.name(),
                                    decision.speedup,
                                );
                            }
                            planes_buf
                        }
                        #[cfg(feature = "cuda")]
                        ActiveBackend::Cuda(stream) => {
                            let planes_buf = unsafe { &mut *planes_cpu_buffer_ptr };
                            planes_buf.clear();
                            unsafe { planes_buf.set_len(cloud.len()) };
                            let planes_gpu = match unsafe { &mut *planes_gpu_buffer_ptr } {
                                Some(GpuPlanesBuffer::Cuda(buf)) => buf,
                                _ => {
                                    *valid = false;
                                    *num_measurements = 0;
                                    return;
                                }
                            };
                            let LocatedBufferView::Cuda { buffer } = cloud else {
                                *valid = false;
                                *num_measurements = 0;
                                return;
                            };
                            let pose_q: pelorus_cuda::Quaternion =
                                (*ekf_state.pose().rotation().quaternion()).into();
                            let offset_q: pelorus_cuda::Quaternion =
                                (*ekf_state.offset_r_l_i.quaternion()).into();
                            let pose_t = ekf_state
                                .pose()
                                .matrix()
                                .column(3)
                                .fixed_rows::<3>(0)
                                .into_owned();
                            let timings = pelorus_cuda::planes_cuda(
                                stream,
                                buffer,
                                &pelorus_cuda::Pose {
                                    position: pelorus_cuda::Vector3::new(
                                        pose_t.x, pose_t.y, pose_t.z,
                                    ),
                                    orientation: pose_q,
                                },
                                &pelorus_cuda::Pose {
                                    position: pelorus_cuda::Vector3::new(
                                        ekf_state.offset_t_l_i.x,
                                        ekf_state.offset_t_l_i.y,
                                        ekf_state.offset_t_l_i.z,
                                    ),
                                    orientation: offset_q,
                                },
                                planes_buf,
                                planes_gpu,
                            );
                            eval_actual.add_external_measurement(
                                "ekf_correct/model/planes/kernel_compact",
                                timings.kernel_compact_ms,
                            );
                            eval_actual.add_external_measurement(
                                "ekf_correct/model/planes/download",
                                timings.download_ms,
                            );
                            planes_buf
                        }
                        #[cfg(feature = "metal")]
                        ActiveBackend::Metal(stream) => {
                            let planes_buf = unsafe { &mut *planes_cpu_buffer_ptr };
                            planes_buf.clear();
                            unsafe { planes_buf.set_len(cloud.len()) };
                            let planes_gpu = match unsafe { &mut *planes_gpu_buffer_ptr } {
                                Some(GpuPlanesBuffer::Metal(buf)) => buf,
                                _ => {
                                    *valid = false;
                                    *num_measurements = 0;
                                    return;
                                }
                            };
                            let LocatedBufferView::Metal { buffer } = cloud else {
                                *valid = false;
                                *num_measurements = 0;
                                return;
                            };
                            let pose_q: pelorus_metal::Quaternion =
                                (*ekf_state.pose().rotation().quaternion()).into();
                            let offset_q: pelorus_metal::Quaternion =
                                (*ekf_state.offset_r_l_i.quaternion()).into();
                            let pose_t = ekf_state
                                .pose()
                                .matrix()
                                .column(3)
                                .fixed_rows::<3>(0)
                                .into_owned();
                            pelorus_metal::planes_metal(
                                stream,
                                buffer,
                                &pelorus_metal::Vector3::new(pose_t.x, pose_t.y, pose_t.z),
                                &pose_q,
                                &pelorus_metal::Vector3::new(
                                    ekf_state.offset_t_l_i.x,
                                    ekf_state.offset_t_l_i.y,
                                    ekf_state.offset_t_l_i.z,
                                ),
                                &offset_q,
                                planes_buf,
                                planes_gpu,
                            );
                            planes_buf
                        }
                        #[cfg(feature = "vulkan")]
                        ActiveBackend::Vulkan(stream) => {
                            let planes_buf = unsafe { &mut *planes_cpu_buffer_ptr };
                            planes_buf.clear();
                            unsafe { planes_buf.set_len(cloud.len()) };
                            let planes_gpu = match unsafe { &mut *planes_gpu_buffer_ptr } {
                                Some(GpuPlanesBuffer::Vulkan(buf)) => buf,
                                _ => {
                                    *valid = false;
                                    *num_measurements = 0;
                                    return;
                                }
                            };
                            let LocatedBufferView::Vulkan { buffer } = cloud else {
                                *valid = false;
                                *num_measurements = 0;
                                return;
                            };
                            let pose_q: pelorus_vulkan::Quaternion =
                                (*ekf_state.pose().rotation().quaternion()).into();
                            let offset_q: pelorus_vulkan::Quaternion =
                                (*ekf_state.offset_r_l_i.quaternion()).into();
                            let pose_t = ekf_state
                                .pose()
                                .matrix()
                                .column(3)
                                .fixed_rows::<3>(0)
                                .into_owned();
                            let timings = pelorus_vulkan::planes_vulkan(
                                stream,
                                buffer,
                                &pelorus_vulkan::Pose {
                                    position: pelorus_vulkan::Vector3::new(
                                        pose_t.x, pose_t.y, pose_t.z,
                                    ),
                                    orientation: pose_q,
                                },
                                &pelorus_vulkan::Pose {
                                    position: pelorus_vulkan::Vector3::new(
                                        ekf_state.offset_t_l_i.x,
                                        ekf_state.offset_t_l_i.y,
                                        ekf_state.offset_t_l_i.z,
                                    ),
                                    orientation: offset_q,
                                },
                                planes_buf,
                                planes_gpu,
                                pelorus_vulkan::VulkanPlaneReadback {
                                    points: unsafe { &mut *planes_vulkan_download_buffer_ptr },
                                    counter: unsafe { &mut *planes_vulkan_counter_buffer_ptr },
                                },
                            );
                            eval_actual.add_external_measurement(
                                "ekf_correct/model/planes/kernel_compact",
                                timings.kernel_compact_ms,
                            );
                            eval_actual.add_external_measurement(
                                "ekf_correct/model/planes/download",
                                timings.download_ms,
                            );
                            planes_buf
                        }
                    };

                    eval_actual
                        .stop(if reuse {
                            "ekf_correct/model/reuse"
                        } else {
                            "ekf_correct/model/planes"
                        })
                        .unwrap();
                    searched = !planes.is_empty();

                    if planes.is_empty() {
                        *valid = false;
                        *num_measurements = 0;
                        return;
                    }

                    *num_measurements = planes.len();

                    eval_actual.start("ekf_correct/model/jacobian").unwrap();

                    let lidar_to_world = || {
                        let imu_to_world = Isometry3::from_parts(
                            Translation3::from(ekf_state.pos),
                            *ekf_state.rot.quaternion(),
                        );
                        let lidar_to_imu = Isometry3::from_parts(
                            Translation3::from(ekf_state.offset_t_l_i),
                            *ekf_state.offset_r_l_i.quaternion(),
                        );
                        (imu_to_world * lidar_to_imu).cast::<f32>()
                    };
                    if fine_samples.is_none()
                        && let Some(grid) = height_grid.filter(|g| g.uses_informed_sampling())
                        && let LocatedBufferView::Ram(points) = cloud
                    {
                        let normals = planes.iter().fold(Matrix3::zeros(), |sum, point| {
                            let normal =
                                Vector3::new(point.normal_x, point.normal_y, point.normal_z);
                            sum + normal * normal.transpose()
                        });
                        let eigen = SymmetricEigen::new(normals);
                        let mut order = [0, 1, 2];
                        order.sort_unstable_by(|&a, &b| {
                            eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b])
                        });
                        let weakest = eigen.eigenvectors.column(order[0]);
                        let mut weak = weakest * weakest.transpose();
                        if eigen.eigenvalues[order[1]] < 10.0 * eigen.eigenvalues[order[0]]
                            && eigen.eigenvalues[order[1]] < 0.25 * eigen.eigenvalues[order[2]]
                        {
                            let second = eigen.eigenvectors.column(order[1]);
                            weak += second * second.transpose();
                        }
                        fine_samples = Some(grid.sample_informed(
                            full_cloud.unwrap_or(points),
                            &lidar_to_world(),
                            &weak,
                        ));
                    }
                    let rows = planes.len()
                        + fine_samples
                            .as_ref()
                            .map_or(0, |(geo, photo)| geo.len() + photo.len());
                    if rows > h.nrows() {
                        *h = faer::Col::<crate::eqf::Real>::zeros(cloud_len_alloc.max(rows));
                    }
                    if rows > h_x.nrows() {
                        *h_x = faer::Mat::<crate::eqf::Real>::zeros(cloud_len_alloc.max(rows), 12);
                    }

                    let mut write_measurement =
                        |i: usize, p_world: Vector3<Real>, grad: Vector3<Real>, residual: Real| {
                            // Anchor rotations near the robot to bound the moment arm.
                            let a_vec = skew_symmetric_na(&(p_world - anchor)) * grad;
                            for axis in 0..3 {
                                h_x[(i, axis)] = grad[axis];
                                h_x[(i, axis + 3)] = a_vec[axis];
                                h_x[(i, axis + 6)] = if extrinsic_est { a_vec[axis] } else { 0.0 };
                                h_x[(i, axis + 9)] = if extrinsic_est { grad[axis] } else { 0.0 };
                            }
                            h[i] = -residual;
                        };
                    let world_and_normal = |normal_point: &PointXYZINormal| {
                        let point_local = Vector3::new(
                            normal_point.x as Real,
                            normal_point.y as Real,
                            normal_point.z as Real,
                        );
                        let plane_normal = Vector3::new(
                            normal_point.normal_x as Real,
                            normal_point.normal_y as Real,
                            normal_point.normal_z as Real,
                        );
                        let p_imu =
                            ekf_state.offset_r_l_i.matrix() * point_local + ekf_state.offset_t_l_i;

                        let p_world = ekf_state.pose().transform(p_imu);
                        (
                            p_world,
                            plane_normal,
                            point_local.norm_squared() <= 12.0 * 12.0,
                        )
                    };
                    #[cfg(not(any(
                        feature = "cuda",
                        feature = "metal",
                        feature = "vulkan",
                        feature = "webgpu"
                    )))]
                    let device_active = false;
                    #[cfg(any(
                        feature = "cuda",
                        feature = "metal",
                        feature = "vulkan",
                        feature = "webgpu"
                    ))]
                    if let (Some(grid), Some(device)) = (height_grid, device_grid.as_deref_mut())
                        && !device.uses_host_queries()
                    {
                        grid_queries.clear();
                        grid_rows.clear();
                        grid_world_points.clear();
                        for (row, point) in planes.iter().enumerate() {
                            let (world, normal, in_range) = world_and_normal(point);
                            grid_world_points.push((world, normal, in_range));
                            if in_range
                                && let Some((query, axes)) =
                                    grid.device_query(&Point3::from(world.cast()), &normal.cast())
                            {
                                grid_queries.push(query);
                                grid_rows.push((row, axes));
                            }
                        }
                        if let Err(error) = device
                            .query(
                                &grid_queries,
                                &mut grid_results,
                                #[cfg(feature = "webgpu")]
                                gpu_for_correction.as_deref_mut(),
                            )
                            .await
                        {
                            #[cfg(feature = "webgpu")]
                            if matches!(device, DeviceHeightGrid::WebGpu) {
                                log::warn!("WebGPU height lookup disabled: {error:#}");
                                device_grid = None;
                                grid_rows.clear();
                                grid_world_points.clear();
                                if let Some(gpu) = gpu_for_correction.as_deref_mut() {
                                    gpu.disable(error);
                                }
                                gpu_for_correction = None;
                            } else {
                                *height_error = Some(error);
                                *valid = false;
                                return;
                            }
                            #[cfg(not(feature = "webgpu"))]
                            {
                                *height_error = Some(error);
                                *valid = false;
                                return;
                            }
                        }
                    }
                    #[cfg(any(
                        feature = "cuda",
                        feature = "metal",
                        feature = "vulkan",
                        feature = "webgpu"
                    ))]
                    let device_active = device_grid.is_some();
                    #[cfg(any(
                        feature = "cuda",
                        feature = "metal",
                        feature = "vulkan",
                        feature = "webgpu"
                    ))]
                    let mut device_matches = grid_rows.iter().zip(&grid_results).peekable();
                    #[cfg(any(
                        feature = "cuda",
                        feature = "metal",
                        feature = "vulkan",
                        feature = "webgpu"
                    ))]
                    let host_pixels = device_grid
                        .as_deref_mut()
                        .and_then(|device| device.host_pixels());
                    let mut grid_matches = 0;
                    for (i, normal_point) in planes.iter().enumerate() {
                        #[cfg(any(
                            feature = "cuda",
                            feature = "metal",
                            feature = "vulkan",
                            feature = "webgpu"
                        ))]
                        let (p_world, plane_normal, in_range) = grid_world_points
                            .get(i)
                            .copied()
                            .unwrap_or_else(|| world_and_normal(normal_point));
                        #[cfg(not(any(
                            feature = "cuda",
                            feature = "metal",
                            feature = "vulkan",
                            feature = "webgpu"
                        )))]
                        let (p_world, plane_normal, in_range) = world_and_normal(normal_point);
                        let plane_d = normal_point.intensity as Real;
                        let height =
                            height_grid
                                .filter(|_| !device_active && in_range)
                                .and_then(|grid| {
                                    grid.query(&Point3::from(p_world.cast()), &plane_normal.cast())
                                });
                        #[cfg(any(
                            feature = "cuda",
                            feature = "metal",
                            feature = "vulkan",
                            feature = "webgpu"
                        ))]
                        let height = if let (Some(grid), Some(pixels)) = (height_grid, host_pixels)
                        {
                            if in_range {
                                grid.device_query(
                                    &Point3::from(p_world.cast()),
                                    &plane_normal.cast(),
                                )
                                .and_then(|(query, axes)| query.evaluate(pixels, axes))
                            } else {
                                None
                            }
                        } else if device_matches.peek().is_some_and(|((row, _), _)| *row == i) {
                            let ((_, axes), &[residual, du, dv, valid]) =
                                device_matches.next().unwrap();
                            (valid != 0.0).then(|| HeightMatch {
                                residual,
                                gradient: *axes * Vector3::new(du, dv, 1.0),
                            })
                        } else {
                            height
                        };
                        let (norm, residual) = if let Some(height) = height {
                            grid_matches += 1;
                            // Scale both the Jacobian and innovation consistently
                            // with the unit normals of the coarse plane constraints.
                            let scale = height.gradient.norm().recip();
                            (
                                (height.gradient * scale).cast(),
                                (height.residual * scale) as Real,
                            )
                        } else {
                            (plane_normal, plane_normal.dot(&p_world) + plane_d)
                        };

                        write_measurement(i, p_world, norm, residual);
                    }
                    let mut fine_counts = [0, 0];
                    if let (Some(grid), Some((geo, photo))) = (height_grid, &fine_samples) {
                        let pose = lidar_to_world();
                        for (kind, points) in [geo, photo].into_iter().enumerate() {
                            for point in points {
                                let world = pose * Point3::new(point.x, point.y, point.z);
                                let measured = (kind == 1).then_some(point.intensity);
                                let Some(matched) = grid.query_fine(&world, measured) else {
                                    continue;
                                };
                                // Photometric differences are normalized to 0..1. Convert
                                // them to metres using the upstream intensity scale.
                                // Fine geometry retains its correlated-row attenuation.
                                let scale = if kind == 1 { 0.0015 * 255.0 } else { 0.25 };
                                let residual = matched.residual * scale;
                                let gradient = matched.gradient * scale;
                                let weight = if kind == 1 {
                                    (0.1 / residual.abs().max(0.1)).sqrt()
                                } else {
                                    (0.015 / residual.abs().max(0.015)).sqrt()
                                        * (0.35 / gradient.norm().max(0.35))
                                };
                                write_measurement(
                                    *num_measurements,
                                    world.coords.cast(),
                                    (gradient * weight).cast(),
                                    (residual * weight) as Real,
                                );
                                *num_measurements += 1;
                                fine_counts[kind] += 1;
                            }
                        }
                    }
                    if iteration == 0
                        && scan_id.is_multiple_of(100)
                        && let Some(grid) = height_grid
                    {
                        log::info!(
                            "height grid: scan {scan_id}, {} of {} matches, {} tiles",
                            grid_matches,
                            planes.len(),
                            grid.tile_count(),
                        );
                        if grid.uses_informed_sampling() {
                            log::info!(
                                "informed samples: scan {scan_id}, {} geometry, {} intensity",
                                fine_counts[0],
                                fine_counts[1],
                            );
                        }
                    }
                    eval_actual.stop("ekf_correct/model/jacobian").unwrap();
                },
            );
            correction.await;
            #[cfg(any(
                feature = "cuda",
                feature = "metal",
                feature = "vulkan",
                feature = "webgpu"
            ))]
            if let Some(error) = height_query_error {
                return Err(error);
            }
            eval_cb.write().stop("ekf_correct").unwrap();
        };

        let t_i_l = Isometry3::from_parts(
            Translation3::from(self.ekf.state.offset_t_l_i),
            *self.ekf.state.offset_r_l_i.quaternion(),
        );

        let t_w_i = Isometry3::from_parts(
            Translation3::from(self.ekf.state.pos),
            *self.ekf.state.rot.quaternion(),
        );

        let mut t_w_l = t_w_i * t_i_l;
        let mut t_w_b = t_w_l * self.base_to_lidar.inverse();

        {
            let mut eval_guard = eval_cb.write();
            let eval_actual = &mut **eval_guard;
            eval_actual.start("map_update").unwrap();
        }

        match backend {
            ActiveBackend::Cpu => self.add_to_map(
                cloud,
                full_cloud,
                t_w_l,
                scan_id,
                #[cfg(feature = "webgpu")]
                webgpu.as_deref_mut(),
            )?,
            #[cfg(feature = "cuda")]
            ActiveBackend::Cuda(stream) => {
                let LocatedBufferView::Cuda { buffer } = cloud else {
                    anyhow::bail!("CUDA backend requires CUDA buffer");
                };
                let rot_quat: pelorus_cuda::Quaternion = t_w_l.rotation.into();
                pelorus_cuda::add_to_map(
                    stream,
                    buffer,
                    &t_w_l.translation.vector.into(),
                    &rot_quat,
                    scan_id,
                );
                stream.sync();
            }
            #[cfg(feature = "metal")]
            ActiveBackend::Metal(stream) => {
                let LocatedBufferView::Metal { buffer } = cloud else {
                    anyhow::bail!("Metal backend requires Metal buffer");
                };
                let transl = &t_w_l.translation.vector.into();
                let rot_quat: pelorus_metal::Quaternion = t_w_l.rotation.into();
                // No `stream.sync()` here, matching the Vulkan arm. The map
                // build enqueues its kernels and returns; nothing on the CPU
                // reads their results, and the next `planes_metal` is enqueued
                // on the same queue, which Metal executes in submission order.
                // Waiting here instead put the whole GPU map rebuild on the
                // critical path — it was ~2.9 ms of the 4.2 ms `map_update`
                // stage, the most expensive stage in the pipeline.
                pelorus_metal::add_to_map(stream, buffer, transl, &rot_quat, scan_id);
            }
            #[cfg(feature = "vulkan")]
            ActiveBackend::Vulkan(stream) => {
                let LocatedBufferView::Vulkan { buffer } = cloud else {
                    anyhow::bail!("Vulkan backend requires Vulkan buffer");
                };
                let transl = &t_w_l.translation.vector.into();
                let rot_quat: pelorus_vulkan::Quaternion = t_w_l.rotation.into();
                pelorus_vulkan::add_to_map(stream, buffer, transl, &rot_quat, scan_id);
            }
        }
        {
            let mut eval_guard = eval_cb.write();
            let eval_actual = &mut **eval_guard;
            eval_actual.stop("map_update").unwrap();
        }

        // Before the next scan is released, so its prediction already sees the
        // moved frame.
        if matches!(backend, ActiveBackend::Cpu)
            && let Some(shift) = self.recenter()
        {
            t_w_l.translation.vector -= shift;
            t_w_b.translation.vector -= shift;
        }

        if let Some(ready) = ready_for_next {
            ready.ready(scan_id as u64);
        }

        Ok(Some(crate::CloudRegisterResult {
            pose: t_w_l,
            base_pose: t_w_b,
            avg_iterations: None,
        }))
    }
}

impl crate::Registration for RegistrationState {
    fn register_and_map(
        &mut self,
        scan: crate::RegistrationScan<'_>,
        ready_for_next: Option<&dyn crate::ReadyForNext>,
        eval: &mut RuntimeEvaluator,
        backend: &ActiveBackend,
    ) -> anyhow::Result<Option<crate::CloudRegisterResult>> {
        pelorus_core::complete_synchronously(self.register_and_map_async(
            scan,
            ready_for_next,
            eval,
            backend,
            #[cfg(feature = "webgpu")]
            None,
        ))
    }

    fn requested_register_and_map_cloud_type(&self) -> LocatedBufferView<PointXYZ> {
        LocatedBufferView::Ram(Vec::new())
    }

    fn get_state(&self) -> crate::ImuEkfPrediction {
        crate::ImuEkfPrediction {
            pose: Isometry3::from_parts(
                Translation3::from(self.ekf.state.pos),
                *self.ekf.state.rot.quaternion(),
            ),
            linear_velocity: self.ekf.state.vel,
            angular_velocity: self.imu_processing.angvel_last,
            lidar_imu_extrinsic: Isometry3::from_parts(
                Translation3::from(self.ekf.state.offset_t_l_i),
                *self.ekf.state.offset_r_l_i.quaternion(),
            ),
            accel_bias: self.ekf.state.ba,
            gyro_bias: self.ekf.state.bg,
        }
    }

    fn undistort(
        &mut self,
        scan: crate::UndistortScan<'_>,
        kinematic: KinematicModel,
        constraint_std: Real,
    ) {
        let mode = self.execution_mode(pelorus_core::adaptive_execution::HeavyPhase::PointDeskew);
        let measurement =
            self.imu_processing
                .undistort(&mut self.ekf, scan, kinematic, constraint_std, mode);
        if let Some(normalized_duration) = measurement {
            self.record_execution(
                pelorus_core::adaptive_execution::HeavyPhase::PointDeskew,
                mode,
                normalized_duration,
            );
        }
    }

    fn imu_ekf_predict(
        &mut self,
        acc: [Real; 3],
        gyro: [Real; 3],
        dt: Real,
    ) -> crate::ImuEkfPrediction {
        self.imu_processing
            .predict(&mut self.ekf, acc, gyro, dt)
            .unwrap()
    }

    fn init_imu_ekf(&mut self, message_buffer: &[crate::ImuMsg]) -> Vector3<Real> {
        self.imu_processing
            .initialize(message_buffer, &mut self.ekf)
    }

    fn set_base_to_lidar(&mut self, base_to_lidar: Isometry3<Real>) {
        self.base_to_lidar = base_to_lidar;
        self.ekf.base_to_lidar = base_to_lidar;
        self.imu_processing.set_base_to_lidar(&base_to_lidar);
        // The world frame starts as the base frame, so the scan plane's normal
        // in it is the lidar's z axis seen from the base.
        if let Some(planar) = self.ekf.planar {
            debug_assert!(
                !self.ekf.initialized,
                "the base frame of a planar lidar is set before the filter starts"
            );
            let up = base_to_lidar.rotation * Vector3::z();
            self.ekf.planar = Some(crate::eqf::Planar::new(up, planar.leveling()));
            self.map.set_planar(up.cast());
        }
    }
}

#[cfg(test)]
mod covariance_tests {
    use super::*;

    #[test]
    fn enabled_extrinsic_pose_covariance_uses_the_eqf_anchor() {
        let mut ekf = Eqf::new(9.81, Isometry3::identity());
        ekf.extrinsic_est = true;
        ekf.anchor = Vector3::new(90.0, -40.0, 7.0);
        ekf.state.pos = Vector3::new(100.0, -35.0, 8.0);
        ekf.state.offset_t_l_i = Vector3::new(0.2, -0.1, 0.05);
        ekf.cov = faer::Mat::<crate::eqf::Real>::zeros(24, 24);
        ekf.cov[(6, 6)] = 1.0;

        let covariance = output_pose_covariance(&ekf, &Isometry3::identity());
        let p_out = ekf.state.pos + ekf.state.rot.matrix() * ekf.state.offset_t_l_i;
        let jacobian_column = -skew_symmetric_na(&(p_out - ekf.anchor)).column(0);
        let expected = jacobian_column * jacobian_column.transpose();

        for row in 0..3 {
            for col in 0..3 {
                assert!(
                    (covariance[row * 6 + col] - expected[(row, col)]).abs()
                        < crate::tolerance(1e-12),
                    "anchored extrinsic covariance mismatch at ({row}, {col})"
                );
            }
        }
    }

    #[test]
    fn fixed_extrinsic_placeholder_does_not_enter_the_pose_covariance() {
        let mut ekf = Eqf::new(9.81, Isometry3::identity());
        ekf.extrinsic_est = false;
        ekf.state.offset_t_l_i = Vector3::new(0.2, -0.1, 0.05);
        ekf.cov = faer::Mat::<crate::eqf::Real>::zeros(24, 24);
        for index in 6..12 {
            ekf.cov[(index, index)] = 1.0;
        }
        let lidar_to_output = Isometry3::from_parts(
            Translation3::new(-0.38, 0.0, -0.29),
            UnitQuaternion::from_euler_angles(0.0, 0.0, ::core::f64::consts::FRAC_PI_2),
        );

        let covariance = output_pose_covariance(&ekf, &lidar_to_output.cast());

        assert!(covariance.iter().all(|value| value.abs() < 1e-12));
    }

    #[test]
    fn twist_covariance_carries_gyro_noise_and_bias_into_a_yawed_lever_arm_frame() {
        let mut ekf = Eqf::new(9.81, Isometry3::identity());
        ekf.cov = faer::Mat::<crate::eqf::Real>::zeros(24, 24);
        for index in 15..18 {
            ekf.cov[(index, index)] = 0.5;
        }
        let gyro_noise = Matrix3::from_diagonal(&Vector3::new(0.25, 0.25, 1.0));
        // Output 1 m ahead of the IMU along world x, yawed 90 degrees.
        let output_pose = Isometry3::from_parts(
            Translation3::new(1.0, 0.0, 0.0),
            UnitQuaternion::from_euler_angles(0.0, 0.0, ::core::f64::consts::FRAC_PI_2),
        );

        let covariance = output_twist_covariance(&ekf, &output_pose.cast(), &gyro_noise);
        let at = |row: usize, col: usize| covariance[row * 6 + col];

        // World angular variances are (0.75, 0.75, 1.5). Yawing swaps x and y.
        assert!((at(3, 3) - 0.75).abs() < crate::tolerance(1e-12));
        assert!((at(4, 4) - 0.75).abs() < crate::tolerance(1e-12));
        assert!((at(5, 5) - 1.5).abs() < crate::tolerance(1e-12));
        // v_out = -hat(r) w with r = x: only w_y and w_z move it, along world
        // y and z. The yawed frame's x axis is world y.
        assert!((at(0, 0) - 1.5).abs() < crate::tolerance(1e-12));
        assert!(at(1, 1).abs() < crate::tolerance(1e-12));
        assert!((at(2, 2) - 0.75).abs() < crate::tolerance(1e-12));
        for row in 0..6 {
            for col in 0..6 {
                assert!((at(row, col) - at(col, row)).abs() < crate::tolerance(1e-12));
            }
        }
    }
}

#[cfg(test)]
mod origin_tests {
    use super::*;
    use crate::Registration;

    #[test]
    fn recentering_keeps_the_world_pose_and_the_anchor_offset() {
        let mut map = IVoxHashMap::new(0.5, 1024, IVoxNearbyType::Nearby26, 0.01);
        map.enable_multiresolution(1024, 0.01);
        let mut state = RegistrationState::new(
            map,
            &ImuParameters::default(),
            &Isometry3::identity(),
            &Isometry3::identity(),
            RegistrationSettings::new(9.81, 0.001, 4),
            None,
        );
        state.ekf.state.pos = Vector3::new(130.3, -70.6, 2.0);
        state.ekf.anchor = Vector3::new(129.0, -71.0, 1.5);
        let world_before = state.origin.to_world(&state.get_state().pose);
        let anchor_offset = state.ekf.state.pos - state.ekf.anchor;

        assert!(state.recenter().is_some());

        let world_after = state.origin.to_world(&state.get_state().pose);
        let moved = world_after.translation.vector - world_before.translation.vector;
        assert!(moved.norm() < 1e-4, "{moved}");
        assert!(state.ekf.state.pos.iter().all(|p| p.abs() <= 1.0));
        assert!((state.ekf.state.pos - state.ekf.anchor - anchor_offset).norm() < 1e-4);
        // Close to the origin nothing moves.
        assert!(state.recenter().is_none());
    }
}

#[cfg(all(test, feature = "webgpu"))]
mod webgpu_height_tests {
    use super::*;
    use crate::{Registration, RegistrationScan};

    fn state() -> RegistrationState {
        let map = IVoxHashMap::new(0.5, 10000, IVoxNearbyType::Nearby26, 0.1);
        let mut state = RegistrationState::new(
            map,
            &ImuParameters::default(),
            &Isometry3::identity(),
            &Isometry3::identity(),
            RegistrationSettings::new(9.81, 0.001, 4),
            None,
        );
        let mut config = pelorus_core::LioConfig::defaults();
        config.cpu_only = true;
        config.map_height_grid = true;
        state.enable_height_grid(&config);
        state
    }

    #[test]
    #[ignore = "requires a compute adapter"]
    fn height_registration_survives_device_loss_and_synchronous_fallback() {
        futures_lite::future::block_on(async {
            let mut gpu = pelorus_wgpu::Correspondence::new().await.unwrap();
            gpu.enable_height_grid().await.unwrap();
            let mut accelerated = state();
            accelerated.enable_webgpu_height_grid().unwrap();
            let mut cpu = state();
            let mut eval_cpu = RuntimeEvaluator::new();
            let mut eval_gpu = RuntimeEvaluator::new();
            for scan_id in 0..8 {
                let mut points = Vec::new();
                for i in -18..=18 {
                    for j in -18..=18 {
                        let a = i as f32 * 0.02;
                        let b = j as f32 * 0.02;
                        for p in [
                            Point3::new(a, b, 2.0 + 0.1 * a * a),
                            Point3::new(a, 2.0 + 0.1 * b * b, b),
                            Point3::new(2.0 + 0.1 * a * a, a, b),
                        ] {
                            points.push(PointXYZIT::from_p(p, 0.0, 0.0));
                        }
                    }
                }
                let cloud = LocatedBufferView::Ram(points);
                let scan = || RegistrationScan {
                    cloud: &cloud,
                    imu_transform: Isometry3::identity(),
                    lidar_timestamp: pelorus_core::Stamp::from_secs(scan_id as f64 * 0.1),
                    scan_id,
                    map_only: scan_id == 0,
                };
                if scan_id == 5 {
                    gpu.disable("simulated device loss");
                }
                let actual = if scan_id > 5 {
                    accelerated
                        .register_and_map(scan(), None, &mut eval_gpu, &ActiveBackend::Cpu)
                        .unwrap()
                } else {
                    accelerated
                        .register_and_map_async(
                            scan(),
                            None,
                            &mut eval_gpu,
                            &ActiveBackend::Cpu,
                            Some(&mut gpu),
                        )
                        .await
                        .unwrap()
                };
                let expected = cpu
                    .register_and_map(scan(), None, &mut eval_cpu, &ActiveBackend::Cpu)
                    .unwrap();
                assert_eq!(actual.is_some(), expected.is_some());
                assert!(
                    (accelerated.get_state().pose.translation.vector
                        - cpu.get_state().pose.translation.vector)
                        .norm()
                        < 0.002
                );
                if scan_id > 0 {
                    assert!(!accelerated.planes_cpu_buffer.is_empty());
                }
                if scan_id < 5 {
                    assert!(gpu.failure().is_none());
                }
                if scan_id >= 5 {
                    assert!(accelerated.device_height_grid.is_none());
                }
            }
        });
    }
}
