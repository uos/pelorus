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
#[cfg(feature = "rocm")]
use pelorus_rocm::RocmBuffer;
#[cfg(feature = "vulkan")]
use pelorus_vulkan::VulkanBuffer;

pub enum GpuPlanesBuffer {
    #[cfg(feature = "cuda")]
    Cuda(CudaBuffer),
    #[cfg(feature = "rocm")]
    Rocm(RocmBuffer),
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
    /// Where the scan preprocessing of the registration runs, the brightness
    /// normalization of photometric registration.
    pub preprocessing_backend: pelorus_core::PreprocessingBackend,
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
            preprocessing_backend: defaults.sync_params.preprocessing_backend,
        }
    }
}

/// How far the robot may move from the computation frame's origin before the
/// frame follows it. An `f32` resolves 7.6 µm at this distance.
pub const RECENTER_DISTANCE: Real = 64.0;

pub struct RegistrationState {
    /// Where the computation frame of the filter and the map sits in the world.
    pub origin: Origin,
    pub ekf: Eqf,
    pub imu_processing: ImuProcessing,
    pub map: IVoxHashMap,
    pub laser_point_noise_cov: Real,
    pub ekf_max_iterations: usize,
    pub correspondence_searches: usize,
    pub base_to_lidar: Isometry3<Real>,
    pub planes_cpu_buffer: Vec<PointXYZINormal>,
    pub planes_gpu_buffer: Option<GpuPlanesBuffer>,
    /// Raw intensity scale and whether synchronization already normalized the
    /// scan, while photometric registration is enabled.
    intensity: Option<(f32, bool)>,
    /// Where the brightness normalization of the full scan runs.
    preprocessing_backend: pelorus_core::PreprocessingBackend,
    /// Normalized full scan of the current registration, reused across scans.
    normalized_scan: pelorus_localmap::NormalizedScan,
    /// Intensity images of the device map, when a device holds the map.
    #[cfg(device_backend)]
    pub device_intensity: Option<crate::device_intensity::DeviceIntensity>,
    /// Where the intensity images live when WebGPU accelerates the CPU map.
    #[cfg(feature = "webgpu")]
    webgpu_images: WebGpuImages,
    /// Whether the WebGPU images normalized the intensities of the current
    /// scan, which the host holds raw.
    #[cfg(feature = "webgpu")]
    webgpu_normalized: bool,
    #[cfg(feature = "rayon")]
    execution_planner: Arc<Mutex<AdaptiveExecutionPlanner>>,
    #[cfg(feature = "vulkan")]
    pub planes_vulkan_download_buffer: Vec<pelorus_vulkan::PointNormal>,
    #[cfg(feature = "vulkan")]
    pub planes_vulkan_counter_buffer: [u32; 3],
}

impl RegistrationState {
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
            #[cfg(feature = "rocm")]
            ActiveBackend::Rocm(_) => {
                if !matches!(cloud, LocatedBufferView::Rocm { .. }) {
                    anyhow::bail!("ROCm backend requires ROCm buffer");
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
            #[cfg(feature = "rocm")]
            ActiveBackend::Rocm(_) => {
                if !matches!(planes_gpu_buffer, Some(GpuPlanesBuffer::Rocm(_))) {
                    anyhow::bail!("ROCm backend: GPU planes buffer not allocated");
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
            preprocessing_backend,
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
            laser_point_noise_cov,
            ekf_max_iterations,
            correspondence_searches,
            base_to_lidar: *base_to_lidar,
            planes_cpu_buffer: Vec::new(),
            planes_gpu_buffer: None,
            intensity: None,
            preprocessing_backend,
            normalized_scan: Default::default(),
            #[cfg(device_backend)]
            device_intensity: None,
            #[cfg(feature = "webgpu")]
            webgpu_images: WebGpuImages::Unused,
            #[cfg(feature = "webgpu")]
            webgpu_normalized: false,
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

    /// Add photometric rows to the registration. The map must hold intensity
    /// images, see `IVoxHashMap::enable_intensity`.
    pub fn enable_intensity(&mut self, scale: f32, preprocessed: bool) {
        self.intensity = Some((scale, preprocessed));
    }

    async fn add_to_map(
        &mut self,
        cloud: &LocatedBufferView<PointXYZIT>,
        full_cloud: Option<&[PointXYZIT]>,
        pose: Isometry3<Real>,
        scan_id: usize,
        #[cfg(feature = "webgpu")] webgpu: Option<&mut pelorus_wgpu::Correspondence>,
    ) -> anyhow::Result<()> {
        #[allow(irrefutable_let_patterns)]
        let LocatedBufferView::Ram(cloud) = cloud else {
            anyhow::bail!("CPU add_to_map called with non-RAM buffer");
        };

        let mode = self.execution_mode(pelorus_core::adaptive_execution::HeavyPhase::MapUpdate);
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
        if self.intensity.is_some() {
            // The images take the full scan, the distributions keep their own input.
            let points = full_cloud.unwrap_or(cloud);
            #[cfg(feature = "webgpu")]
            if self
                .integrate_webgpu_images(webgpu, points, &pose, scan_id)
                .await
            {
                return Ok(());
            }
            // The CPU map takes over from WebGPU images that normalized the scan.
            #[cfg(feature = "webgpu")]
            if self.webgpu_normalized
                && let Some(normalization) = self
                    .intensity
                    .and_then(|(scale, preprocessed)| ScanNormalization::new(scale, preprocessed))
            {
                let mut normalized = NormalizedScan::default();
                let points = normalize_scan_intensity(points, normalization, &mut normalized);
                self.map.integrate_intensity(points, &pose);
                return Ok(());
            }
            self.map.integrate_intensity(points, &pose);
        }
        Ok(())
    }

    /// Image-level cells the map moved by in total, which key the WebGPU images.
    #[cfg(feature = "webgpu")]
    fn image_shift(&self) -> Option<[i32; 3]> {
        let factor =
            (f64::from(self.map.origin_cell()) / self.map.image_resolution()).round() as i64;
        let cells = self
            .origin
            .cells
            .map(|cells| i32::try_from(cells.checked_mul(factor)?).ok());
        Some([cells[0]?, cells[1]?, cells[2]?])
    }

    /// Move the intensity images onto the WebGPU device when it accelerates
    /// this map. The CPU map then keeps none.
    #[cfg(feature = "webgpu")]
    async fn activate_webgpu_images(&mut self, webgpu: Option<&mut pelorus_wgpu::Correspondence>) {
        let Some(gpu) = webgpu else {
            return;
        };
        if self.webgpu_images != WebGpuImages::Unused || self.intensity.is_none() {
            return;
        }
        let Some(settings) = self.map.intensity_settings().copied() else {
            return;
        };
        match gpu
            .enable_intensity(settings, self.map.image_resolution())
            .await
        {
            Ok(()) => {
                self.map.clear_intensity_images();
                self.webgpu_images = WebGpuImages::Active;
            }
            Err(error) => {
                log::warn!("intensity images stay on the CPU, WebGPU refused them: {error:#}");
                self.webgpu_images = WebGpuImages::Refused;
            }
        }
    }

    /// The CPU map takes the intensity images back from WebGPU for good. They
    /// rebuild from the scans that follow.
    #[cfg(feature = "webgpu")]
    fn lose_webgpu_images(&mut self) {
        if self.webgpu_images == WebGpuImages::Active {
            log::warn!("WebGPU lost the intensity images, the CPU map rebuilds them from now on");
            self.webgpu_images = WebGpuImages::Lost;
        }
    }

    /// Integrate a scan into the WebGPU images. False when the CPU map has to.
    #[cfg(feature = "webgpu")]
    async fn integrate_webgpu_images(
        &mut self,
        webgpu: Option<&mut pelorus_wgpu::Correspondence>,
        points: &[PointXYZIT],
        pose: &Isometry3<Real>,
        scan_id: usize,
    ) -> bool {
        if self.webgpu_images != WebGpuImages::Active {
            return false;
        }
        let (Some(gpu), Some(shift)) =
            (webgpu.filter(|gpu| gpu.has_intensity()), self.image_shift())
        else {
            self.lose_webgpu_images();
            return false;
        };
        match gpu
            .integrate_intensity(&self.map, points, &pose.cast(), scan_id, shift)
            .await
        {
            Ok(()) => true,
            Err(error) => {
                log::warn!("WebGPU disabled, using CPU correspondences: {error:#}");
                gpu.disable(error);
                self.lose_webgpu_images();
                false
            }
        }
    }

    pub fn get_entire_map(&self) -> Vec<nalgebra::Point3<f32>> {
        self.map.get_entire_map()
    }

    pub fn clear_localmap(&mut self, backend: &ActiveBackend) {
        self.map.clear();
        // The next scan sets up fresh WebGPU images, so none of the old
        // trajectory survive the reset.
        #[cfg(feature = "webgpu")]
        if self.webgpu_images == WebGpuImages::Active {
            self.webgpu_images = WebGpuImages::Unused;
            self.webgpu_normalized = false;
        }
        match backend {
            ActiveBackend::Cpu => {}
            #[cfg(feature = "cuda")]
            ActiveBackend::Cuda(_) => pelorus_cuda::cleanup_map(),
            #[cfg(feature = "rocm")]
            ActiveBackend::Rocm(_) => pelorus_rocm::cleanup_map(),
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

/// Where the intensity images of a WebGPU-accelerated CPU map live.
#[cfg(feature = "webgpu")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WebGpuImages {
    /// No device offered to take them yet.
    Unused,
    Active,
    /// The device lost them, the CPU map keeps them for good.
    Lost,
    /// The device could not hold them, the CPU map keeps them for good.
    Refused,
}

/// The lidar pose in the map of a filter state.
fn lidar_to_world(state: &crate::eqf::StateIKFom) -> Isometry3<f64> {
    (Isometry3::from_parts(Translation3::from(state.pos), *state.rot.quaternion())
        * Isometry3::from_parts(
            Translation3::from(state.offset_t_l_i),
            *state.offset_r_l_i.quaternion(),
        ))
    .cast()
}

/// What one filter iteration asks of the WebGPU device.
#[cfg(feature = "webgpu")]
struct WebGpuIteration<'a> {
    /// The IMU pose and the lidar offset of a correspondence search.
    search: Option<(Isometry3<f64>, Isometry3<f64>)>,
    planes: &'a mut Vec<PointXYZINormal>,
    /// The full scan, the lidar pose and the image shift of photometric rows.
    photometric: Option<(&'a [PointXYZIT], Isometry3<f64>, [i32; 3])>,
    samples: &'a mut Option<Vec<IntensitySample>>,
}

/// The correspondences and photometric rows of one filter iteration, which
/// read back together. The samples are chosen on the first iteration of a scan.
#[cfg(feature = "webgpu")]
async fn webgpu_iteration(
    gpu: &mut pelorus_wgpu::Correspondence,
    iteration: WebGpuIteration<'_>,
) -> anyhow::Result<Option<Vec<Option<PhotometricResidual>>>> {
    let WebGpuIteration {
        search,
        planes,
        photometric,
        samples,
    } = iteration;
    if let Some((points, pose, shift)) = &photometric
        && samples.is_none()
    {
        *samples = Some(gpu.sample_intensity(points, pose, *shift).await?);
    }
    let mut rows = Vec::new();
    gpu.iterate(pelorus_wgpu::Iteration {
        planes: search
            .as_ref()
            .map(|(pose, offset)| pelorus_wgpu::PlanesRequest {
                pose,
                offset,
                out: planes,
            }),
        rows: photometric
            .as_ref()
            .map(|(_, pose, shift)| pelorus_wgpu::RowsRequest {
                pose,
                shift: *shift,
                out: &mut rows,
            }),
    })
    .await?;
    Ok(photometric.is_some().then_some(rows))
}

/// The scan of one registration as photometric registration reads it.
struct IntensityScan<'a, 'g> {
    /// The deskewed scan before downsampling.
    full_cloud: Option<&'a [PointXYZIT]>,
    cloud: &'a LocatedBufferView<PointXYZIT>,
    backend: &'a ActiveBackend,
    #[cfg(feature = "webgpu")]
    webgpu: Option<&'g mut pelorus_wgpu::Correspondence>,
    #[cfg(not(feature = "webgpu"))]
    webgpu: ::core::marker::PhantomData<&'g ()>,
}

impl RegistrationState {
    /// Bring the intensities of the full scan onto the 0..1 scale of
    /// photometric registration and hand the scan to the device images.
    /// The normalization runs where `preprocessing_backend` puts it. On the
    /// device, the images normalize the scan they hold, and the host scan
    /// keeps its raw intensities. The device images are the ones of the native
    /// backend or the WebGPU ones. Otherwise the CPU normalizes into `out`.
    /// The scan the caller passed in stays as it is either way. Returns the
    /// full scan the registration reads on the host.
    fn prepare_intensity_scan<'a>(
        &mut self,
        scan: IntensityScan<'a, '_>,
        out: &'a mut NormalizedScan,
    ) -> Option<&'a [PointXYZIT]> {
        let IntensityScan {
            full_cloud,
            cloud,
            backend,
            webgpu,
        } = scan;
        #[allow(irrefutable_let_patterns)]
        let points = match (full_cloud, cloud) {
            (Some(points), _) => Some(points),
            (None, LocatedBufferView::Ram(points)) => Some(&points[..]),
            #[allow(unreachable_patterns)]
            _ => None,
        };
        let normalization = self
            .intensity
            .and_then(|(scale, preprocessed)| ScanNormalization::new(scale, preprocessed));
        let on_backend = self.preprocessing_backend == pelorus_core::PreprocessingBackend::Backend;
        #[cfg(feature = "webgpu")]
        {
            self.webgpu_normalized = false;
        }
        #[cfg(device_backend)]
        if let Some(images) = &mut self.device_intensity {
            if on_backend {
                images.load_scan(backend, points.unwrap_or(&[]), normalization);
                return full_cloud;
            }
            let normalized = normalization.zip(points).map(|(normalization, points)| {
                normalize_scan_intensity(points, normalization, out)
            });
            images.load_scan(backend, normalized.or(full_cloud).unwrap_or(&[]), None);
            return normalized.or(full_cloud);
        }
        // The WebGPU images take the scan with `prepare_intensity` during
        // the registration, which keeps a scan loaded here.
        #[cfg(feature = "webgpu")]
        if let (true, WebGpuImages::Active, Some(gpu), Some(normalization), Some(points)) = (
            on_backend,
            self.webgpu_images,
            webgpu.filter(|gpu| gpu.has_intensity()),
            normalization,
            points,
        ) {
            match gpu.load_intensity_scan(points, normalization) {
                Ok(()) => {
                    self.webgpu_normalized = true;
                    return full_cloud;
                }
                Err(error) => {
                    log::warn!("the CPU normalizes the scan intensities, WebGPU failed: {error:#}")
                }
            }
        }
        let _ = (backend, on_backend);
        #[cfg(not(feature = "webgpu"))]
        let _ = webgpu;
        normalization
            .zip(points)
            .map(|(normalization, points)| normalize_scan_intensity(points, normalization, out))
            .or(full_cloud)
    }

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

    /// Register and map a scan. `full_cloud` is the deskewed scan before
    /// downsampling, which photometric registration uses when enabled.
    pub(crate) async fn register_and_map_with_full_cloud(
        &mut self,
        scan: crate::RegistrationScan<'_>,
        full_cloud: Option<&[PointXYZIT]>,
        ready_for_next: Option<&dyn crate::ReadyForNext>,
        eval: &mut RuntimeEvaluator,
        backend: &ActiveBackend,
        #[cfg(feature = "webgpu")] webgpu: Option<&mut pelorus_wgpu::Correspondence>,
    ) -> anyhow::Result<Option<crate::CloudRegisterResult>> {
        // Photometric registration compares intensities on one 0..1 scale. The
        // buffers leave self for the registration, which borrows self mutably.
        let mut normalized_scan = ::core::mem::take(&mut self.normalized_scan);
        // The WebGPU images take the scan once they are on the device.
        #[cfg(feature = "webgpu")]
        let mut webgpu = webgpu;
        #[cfg(feature = "webgpu")]
        if matches!(backend, ActiveBackend::Cpu) {
            self.activate_webgpu_images(webgpu.as_deref_mut()).await;
        }
        let started = self.intensity.is_some() && eval.start("intensity_normalize").is_ok();
        let full_cloud = self.prepare_intensity_scan(
            IntensityScan {
                full_cloud,
                cloud: scan.cloud,
                backend,
                #[cfg(feature = "webgpu")]
                webgpu: webgpu.as_deref_mut(),
                #[cfg(not(feature = "webgpu"))]
                webgpu: ::core::marker::PhantomData,
            },
            &mut normalized_scan,
        );
        if started {
            let _ = eval.stop("intensity_normalize");
        }
        let result = self
            .register_and_map_scan(
                scan,
                full_cloud,
                ready_for_next,
                eval,
                backend,
                #[cfg(feature = "webgpu")]
                webgpu,
            )
            .await;
        self.normalized_scan = normalized_scan;
        result
    }

    /// `register_and_map_with_full_cloud` after the intensity normalization.
    async fn register_and_map_scan(
        &mut self,
        scan: crate::RegistrationScan<'_>,
        full_cloud: Option<&[PointXYZIT]>,
        ready_for_next: Option<&dyn crate::ReadyForNext>,
        eval: &mut RuntimeEvaluator,
        backend: &ActiveBackend,
        #[cfg(feature = "webgpu")] mut webgpu: Option<&mut pelorus_wgpu::Correspondence>,
    ) -> anyhow::Result<Option<crate::CloudRegisterResult>> {
        let crate::RegistrationScan {
            cloud,
            imu_transform,
            lidar_timestamp,
            scan_id,
            map_only,
        } = scan;
        let eval_cb = Arc::new(RwLock::new(&mut *eval));

        let map_empty = match backend {
            ActiveBackend::Cpu => self.map.is_empty(),
            #[cfg(feature = "cuda")]
            ActiveBackend::Cuda(_) => pelorus_cuda::get_map_size() == 0,
            #[cfg(feature = "rocm")]
            ActiveBackend::Rocm(_) => pelorus_rocm::get_map_size() == 0,
            #[cfg(feature = "metal")]
            ActiveBackend::Metal(_) => pelorus_metal::get_map_size() == 0,
            #[cfg(feature = "vulkan")]
            ActiveBackend::Vulkan(_) => pelorus_vulkan::get_map_size() == 0,
        };

        if map_only {
            Self::ensure_cloud_matches_backend(backend, cloud)?;
            match backend {
                ActiveBackend::Cpu => {
                    self.add_to_map(
                        cloud,
                        full_cloud,
                        imu_transform,
                        scan_id,
                        #[cfg(feature = "webgpu")]
                        webgpu.as_deref_mut(),
                    )
                    .await?
                }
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
                #[cfg(feature = "rocm")]
                ActiveBackend::Rocm(stream) => {
                    let LocatedBufferView::Rocm { buffer } = cloud else {
                        anyhow::bail!("ROCm backend requires ROCm buffer");
                    };
                    let transl = &imu_transform.translation.vector.into();
                    let rot_quat: pelorus_rocm::Quaternion = imu_transform.rotation.into();
                    pelorus_rocm::add_to_map(stream, buffer, transl, &rot_quat, scan_id);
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
            #[cfg(device_backend)]
            if let (Some(images), Some(points)) = (&mut self.device_intensity, full_cloud) {
                images.integrate(backend, points, &imu_transform.cast(), scan_id);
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

            if self.planes_cpu_buffer.capacity() < cloud.len() {
                // `reserve` counts from `len`, not `capacity`. Passing the
                // capacity-relative amount can leave the buffer with less than
                // `cloud.len()` capacity, which the `set_len(cloud.len())` in the
                // GPU branches below would then overrun.
                let additional = cloud_len_alloc.saturating_sub(self.planes_cpu_buffer.len());
                self.planes_cpu_buffer.reserve(additional);
            }
            // Allocate / grow the device buffers of the active backend.
            match backend {
                ActiveBackend::Cpu => {}
                #[cfg(feature = "cuda")]
                ActiveBackend::Cuda(stream) => {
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
                #[cfg(feature = "rocm")]
                ActiveBackend::Rocm(stream) => {
                    let needs_alloc = match &self.planes_gpu_buffer {
                        Some(GpuPlanesBuffer::Rocm(buf)) => buf.n < cloud.len(),
                        _ => true,
                    };
                    if needs_alloc {
                        self.planes_gpu_buffer = Some(GpuPlanesBuffer::Rocm(RocmBuffer::new(
                            stream,
                            std::mem::size_of::<PointXYZINormal>(),
                            cloud_len_alloc,
                        )));
                    }
                }
                #[cfg(feature = "metal")]
                ActiveBackend::Metal(stream) => {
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
            let intensity_enabled = self.intensity.is_some();
            // With a device map, the images live on the device. The filter
            // awaits this callback before the map changes.
            #[cfg(device_backend)]
            let device_images = self
                .device_intensity
                .as_mut()
                .map(|images| images as *mut crate::device_intensity::DeviceIntensity);
            let mut intensity_samples: Option<Vec<IntensitySample>> = None;
            #[cfg(feature = "webgpu")]
            let webgpu_images = self.webgpu_images == WebGpuImages::Active;
            #[cfg(feature = "webgpu")]
            let image_shift = self.image_shift();
            #[cfg(feature = "rayon")]
            let execution_planner = Arc::clone(&self.execution_planner);

            #[cfg(not(device_backend))]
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

            // The first iterations search correspondences, the later ones reuse
            // the matches of the last search and only recompute the residuals.
            let correspondence_searches = self.correspondence_searches.max(1);
            let mut model_iteration = 0usize;
            // Whether a search of this scan left matches to reuse.
            let mut searched = false;

            #[cfg(feature = "webgpu")]
            if let Some(gpu) = webgpu.as_deref_mut() {
                let prepared = match cloud {
                    LocatedBufferView::Ram(points) if matches!(backend, ActiveBackend::Cpu) => {
                        // The full scan goes first, so the device downsamples
                        // it while the host builds the map snapshot.
                        let images = if intensity_enabled && webgpu_images {
                            gpu.prepare_intensity(full_cloud.unwrap_or(points))
                        } else {
                            Ok(())
                        };
                        images.and_then(|()| gpu.prepare(&self.map, points))
                    }
                    _ => Err(anyhow::anyhow!("WebGPU requires a CPU map and cloud")),
                };
                if let Err(error) = prepared {
                    log::warn!("WebGPU disabled, using CPU correspondences: {error:#}");
                    gpu.disable(error);
                    webgpu = None;
                }
            }
            // The filter borrows the device, the map update takes it back.
            #[cfg(feature = "webgpu")]
            let webgpu_slot = &mut webgpu;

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
                    // Correspondences and photometric rows of the WebGPU
                    // device, awaited before the evaluator lock is taken.
                    #[cfg(feature = "webgpu")]
                    let (used_webgpu, webgpu_rows) = match webgpu_slot.as_deref_mut() {
                        Some(gpu) => {
                            let search = (!reuse).then(|| {
                                (
                                    Isometry3::from_parts(
                                        Translation3::from(ekf_state.pos),
                                        *ekf_state.rot.quaternion(),
                                    ),
                                    Isometry3::from_parts(
                                        Translation3::from(ekf_state.offset_t_l_i),
                                        *ekf_state.offset_r_l_i.quaternion(),
                                    ),
                                )
                            });
                            let photometric = match (intensity_enabled && webgpu_images, image_shift)
                            {
                                (true, Some(shift)) => {
                                    #[allow(irrefutable_let_patterns)]
                                    let points = match (full_cloud, cloud) {
                                        (Some(points), _) => points,
                                        (None, LocatedBufferView::Ram(points)) => &points[..],
                                        #[allow(unreachable_patterns)]
                                        _ => &[],
                                    };
                                    Some((points, lidar_to_world(ekf_state), shift))
                                }
                                _ => None,
                            };
                            let searching = search.is_some();
                            // The filter awaits this callback before touching its buffers again.
                            let iteration = WebGpuIteration {
                                search,
                                planes: unsafe { &mut *planes_cpu_buffer_ptr },
                                photometric,
                                samples: &mut intensity_samples,
                            };
                            match webgpu_iteration(gpu, iteration).await {
                                Ok(rows) => (searching, rows),
                                Err(error) => {
                                    log::warn!(
                                        "WebGPU disabled, using CPU correspondences: {error:#}"
                                    );
                                    gpu.disable(error);
                                    *webgpu_slot = None;
                                    (false, None)
                                }
                            }
                        }
                        None => (false, None),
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
                        #[cfg(feature = "rocm")]
                        ActiveBackend::Rocm(_) => pelorus_rocm::try_get_gpu_timings(),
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
                            let mut match_planes = || {
                                let started = pelorus_core::Instant::now();
                                match mode {
                                    ExecutionMode::Sequential => {
                                        planes_buf
                                            .extend(cloud_pts.iter().filter_map(point_to_plane));
                                    }
                                    ExecutionMode::Rayon => {
                                        planes_buf.par_extend(
                                            cloud_pts.par_iter().filter_map(point_to_plane),
                                        );
                                    }
                                }
                                started.elapsed()
                            };
                            // The first search of a scan also selects the photometric
                            // points at the same state, so both run side by side.
                            #[cfg(feature = "rayon")]
                            let elapsed = if intensity_enabled && intensity_samples.is_none() {
                                let points = full_cloud.unwrap_or(cloud_pts);
                                let pose = lidar_to_world(ekf_state);
                                let (elapsed, samples) = rayon::join(match_planes, || {
                                    map.sample_intensity(points, &pose)
                                });
                                intensity_samples = Some(samples);
                                elapsed
                            } else {
                                match_planes()
                            };
                            #[cfg(not(feature = "rayon"))]
                            planes_buf.extend(cloud_pts.iter().filter_map(point_to_plane));
                            #[cfg(feature = "rayon")]
                            if let Some(decision) = execution_planner.lock().record(
                                HeavyPhase::PlaneCorrespondence,
                                mode,
                                elapsed.as_nanos() as f64 / cloud_pts.len().max(1) as f64,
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
                        #[cfg(feature = "rocm")]
                        ActiveBackend::Rocm(stream) => {
                            let planes_buf = unsafe { &mut *planes_cpu_buffer_ptr };
                            planes_buf.clear();
                            unsafe { planes_buf.set_len(cloud.len()) };
                            let planes_gpu = match unsafe { &mut *planes_gpu_buffer_ptr } {
                                Some(GpuPlanesBuffer::Rocm(buf)) => buf,
                                _ => {
                                    *valid = false;
                                    *num_measurements = 0;
                                    return;
                                }
                            };
                            let LocatedBufferView::Rocm { buffer } = cloud else {
                                *valid = false;
                                *num_measurements = 0;
                                return;
                            };
                            let pose_q: pelorus_rocm::Quaternion =
                                (*ekf_state.pose().rotation().quaternion()).into();
                            let offset_q: pelorus_rocm::Quaternion =
                                (*ekf_state.offset_r_l_i.quaternion()).into();
                            let pose_t = ekf_state
                                .pose()
                                .matrix()
                                .column(3)
                                .fixed_rows::<3>(0)
                                .into_owned();
                            let timings = pelorus_rocm::planes_rocm(
                                stream,
                                buffer,
                                &pelorus_rocm::Pose {
                                    position: pelorus_rocm::Vector3::new(
                                        pose_t.x, pose_t.y, pose_t.z,
                                    ),
                                    orientation: pose_q,
                                },
                                &pelorus_rocm::Pose {
                                    position: pelorus_rocm::Vector3::new(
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
                                &pelorus_metal::PlanePoses {
                                    pose_t: pelorus_metal::Vector3::new(
                                        pose_t.x, pose_t.y, pose_t.z,
                                    ),
                                    pose_r: pose_q,
                                    offset_t: pelorus_metal::Vector3::new(
                                        ekf_state.offset_t_l_i.x,
                                        ekf_state.offset_t_l_i.y,
                                        ekf_state.offset_t_l_i.z,
                                    ),
                                    offset_r: offset_q,
                                },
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

                    if planes.len() > h.nrows() {
                        *h = faer::Col::<crate::eqf::Real>::zeros(cloud_len_alloc);
                    }
                    if planes.len() > h_x.nrows() {
                        *h_x = faer::Mat::<crate::eqf::Real>::zeros(cloud_len_alloc, 12);
                    }

                    for (i, normal_point) in planes.iter().enumerate() {
                        let point_local = Vector3::new(
                            normal_point.x as Real,
                            normal_point.y as Real,
                            normal_point.z as Real,
                        );
                        let norm = Vector3::new(
                            normal_point.normal_x as Real,
                            normal_point.normal_y as Real,
                            normal_point.normal_z as Real,
                        );
                        let plane_d = normal_point.intensity as Real;

                        let p_imu =
                            ekf_state.offset_r_l_i.matrix() * point_local + ekf_state.offset_t_l_i;

                        let p_world = ekf_state.pose().transform(p_imu);
                        let pd2 = norm.dot(&p_world) + plane_d;

                        // Anchor the global rotation error near the robot to keep
                        // the moment arm bounded by sensor range.
                        let a_vec = skew_symmetric_na(&(p_world - anchor)) * norm;

                        h_x[(i, 0)] = norm.x;
                        h_x[(i, 1)] = norm.y;
                        h_x[(i, 2)] = norm.z;

                        h_x[(i, 3)] = a_vec.x;
                        h_x[(i, 4)] = a_vec.y;
                        h_x[(i, 5)] = a_vec.z;

                        if extrinsic_est {
                            h_x[(i, 6)] = a_vec.x;
                            h_x[(i, 7)] = a_vec.y;
                            h_x[(i, 8)] = a_vec.z;

                            h_x[(i, 9)] = norm.x;
                            h_x[(i, 10)] = norm.y;
                            h_x[(i, 11)] = norm.z;
                        } else {
                            for col in 6..12 {
                                h_x[(i, col)] = 0.0;
                            }
                        }

                        h[i] = -pd2;
                    }
                    if intensity_enabled {
                        // Photometric rows in the voxels whose intensity texture
                        // runs along the directions the planes constrain least.
                        // The points are chosen once per scan at the predicted pose.
                        // The filter awaits this callback before the map changes.
                        let map = unsafe { &*map_ptr };
                        let lidar_to_world = lidar_to_world(ekf_state);
                        let samples = intensity_samples.get_or_insert_with(|| {
                            #[allow(irrefutable_let_patterns)]
                            let points = match (full_cloud, cloud) {
                                (Some(points), _) => points,
                                (None, LocatedBufferView::Ram(points)) => &points[..],
                                #[allow(unreachable_patterns)]
                                _ => &[],
                            };
                            #[cfg(device_backend)]
                            if let Some(images) = device_images {
                                return unsafe { &mut *images }.sample(
                                    backend,
                                    points,
                                    &lidar_to_world,
                                );
                            }
                            map.sample_intensity(points, &lidar_to_world)
                        });
                        // Larger buffers keep the plane rows written above.
                        let rows = *num_measurements + samples.len();
                        if rows > h.nrows() {
                            let mut grown =
                                faer::Col::<crate::eqf::Real>::zeros(cloud_len_alloc.max(rows));
                            for i in 0..*num_measurements {
                                grown[i] = h[i];
                            }
                            *h = grown;
                        }
                        if rows > h_x.nrows() {
                            let mut grown =
                                faer::Mat::<crate::eqf::Real>::zeros(cloud_len_alloc.max(rows), 12);
                            for i in 0..*num_measurements {
                                for col in 0..12 {
                                    grown[(i, col)] = h_x[(i, col)];
                                }
                            }
                            *h_x = grown;
                        }
                        #[cfg(device_backend)]
                        let device_rows = device_images.map(|images| {
                            unsafe { &mut *images }.rows(backend, samples, &lidar_to_world)
                        });
                        #[cfg(not(device_backend))]
                        let device_rows: Option<Vec<Option<PhotometricResidual>>> = None;
                        #[cfg(feature = "webgpu")]
                        let device_rows = device_rows.or(webgpu_rows);
                        for (k, sample) in samples.iter().enumerate() {
                            let world = (lidar_to_world * sample.point).coords;
                            let row = match &device_rows {
                                Some(rows) => rows[k],
                                None => map.photometric_row(&world, sample),
                            };
                            let Some(row) = row else {
                                continue;
                            };
                            let i = *num_measurements;
                            let grad: Vector3<Real> = row.gradient.cast();
                            let a_vec = skew_symmetric_na(&(world.cast::<Real>() - anchor)) * grad;
                            for axis in 0..3 {
                                h_x[(i, axis)] = grad[axis];
                                h_x[(i, axis + 3)] = a_vec[axis];
                                h_x[(i, axis + 6)] = if extrinsic_est { a_vec[axis] } else { 0.0 };
                                h_x[(i, axis + 9)] = if extrinsic_est { grad[axis] } else { 0.0 };
                            }
                            h[i] = -row.residual as Real;
                            *num_measurements += 1;
                        }
                        if iteration == 0 && scan_id.is_multiple_of(100) {
                            #[cfg(device_backend)]
                            let image_count = device_images.map_or_else(
                                || map.intensity_image_count(),
                                |images| unsafe { &*images }.image_count(),
                            );
                            #[cfg(not(device_backend))]
                            let image_count = map.intensity_image_count();
                            #[cfg(feature = "webgpu")]
                            let image_count = match webgpu_slot.as_deref() {
                                Some(gpu) if webgpu_images => gpu.intensity_image_count(),
                                _ => image_count,
                            };
                            log::info!(
                                "intensity: scan {scan_id}, {} planes, {} photometric of {} samples, {} images",
                                planes.len(),
                                *num_measurements - planes.len(),
                                samples.len(),
                                image_count,
                            );
                        }
                    }
                    eval_actual.stop("ekf_correct/model/jacobian").unwrap();
                },
            );
            correction.await;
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
            ActiveBackend::Cpu => {
                self.add_to_map(
                    cloud,
                    full_cloud,
                    t_w_l,
                    scan_id,
                    #[cfg(feature = "webgpu")]
                    webgpu,
                )
                .await?
            }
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
            #[cfg(feature = "rocm")]
            ActiveBackend::Rocm(stream) => {
                let LocatedBufferView::Rocm { buffer } = cloud else {
                    anyhow::bail!("ROCm backend requires ROCm buffer");
                };
                let rot_quat: pelorus_rocm::Quaternion = t_w_l.rotation.into();
                pelorus_rocm::add_to_map(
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
        #[cfg(device_backend)]
        if let (Some(images), Some(points)) = (&mut self.device_intensity, full_cloud) {
            images.integrate(backend, points, &t_w_l.cast(), scan_id);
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
