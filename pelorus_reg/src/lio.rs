//! The per-scan lidar-inertial odometry step shared by every Pelorus front end.
//!
//! [`LioCore::step`] takes one synchronized and deskewed scan, predicts its pose
//! from the IMU, registers it against the local map and returns the corrected
//! pose with its covariances. Every driver of the CLI runs this step, so they
//! produce the same trajectory for the same input.

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use pelorus_core::Instant;
use pelorus_core::Real;
use pelorus_core::sync::Mutex;

use log::info;
use nalgebra::{Isometry3, Translation3, UnitQuaternion};
use pelorus_core::timing::RuntimeEvaluator;
use pelorus_core::{ImuMsg, LioConfig, Origin, PointXYZIT, SyncProcessedCloud};
use pelorus_sync::LocatedBufferView;
use ros_pointcloud2::ros::{HeaderMsg, TimeMsg};

use crate::backend::ActiveBackend;
use crate::pipeline::Pipeline;
use crate::registration::RegistrationState;
use crate::{CloudRegisterResult, ImuEkfPrediction, Registration, RegistrationScan};

/// A registered scan and everything the outputs of a front end need from it.
#[derive(Debug)]
pub struct LioScan {
    pub scan_id: u64,
    /// When the scan entered the synchronizer.
    pub received_at: Instant,
    /// Header of the incoming cloud.
    pub cloud_header: HeaderMsg,
    /// Stamp of the corrected pose: the absolute end of the scan.
    pub odom_time: TimeMsg,
    /// `odom_time` as a stamp.
    pub current_cloud_time: pelorus_core::Stamp,
    /// IMU messages of the scan interval.
    pub imu_buffer: Vec<ImuMsg>,
    /// The full-resolution deskewed cloud, when preprocessing kept one.
    pub passthrough: Option<Vec<PointXYZIT>>,
    pub register_pose: CloudRegisterResult,
    pub ekf_state: ImuEkfPrediction,
    /// Reported pose: the base link when one is configured, the lidar otherwise.
    /// Like every pose of the scan it is in the computation frame at `origin`.
    pub t_world: Isometry3<Real>,
    /// IMU-predicted lidar pose the registration started from.
    pub init_guess_lidar: Isometry3<Real>,
    /// Where the computation frame of this scan's poses sits in the world.
    pub origin: Origin,
    /// Row-major 6x6 pose covariance of `t_world`.
    pub pose_covariance: [Real; 36],
    /// Row-major 6x6 twist covariance of `t_world`.
    pub twist_covariance: [Real; 36],
}

/// Why a scan coasted on the IMU instead of being registered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoastReason {
    /// The platform stands still and the zero-velocity updates hold the
    /// state. See [`crate::standstill`].
    Standstill,
}

/// Outcome of [`LioCore::step`].
#[derive(Debug)]
pub enum LioStep {
    Registered(Box<LioScan>),
    /// The scan only extended the map, for example during initialization.
    MapOnly {
        scan_id: u64,
    },
    /// The scan was deskewed but the IMU bridges it, so it skipped the
    /// registration and the state stays on the IMU prediction. See
    /// [`crate::standstill`].
    Coasted {
        scan_id: u64,
        /// IMU messages of the scan interval, which the IMU-rate outputs
        /// still need.
        imu_buffer: Vec<ImuMsg>,
        /// End of the scan.
        time: pelorus_core::Stamp,
        reason: CoastReason,
    },
    Failed {
        scan_id: u64,
        error: anyhow::Error,
    },
}

/// Registration state, map and pose bookkeeping of one odometry run.
///
/// Construct it on the thread that runs the steps, because GPU backends bind
/// their streams there. The GPU backends keep one process-wide map, which the
/// first core initializes.
pub struct LioCore {
    config: LioConfig,
    pipeline: Pipeline,
    map: Arc<Mutex<RegistrationState>>,
    active_backend: ActiveBackend,
    #[cfg(feature = "webgpu")]
    webgpu: Option<pelorus_wgpu::Correspondence>,
    t_world: Isometry3<Real>,
    t_last_current: Isometry3<Real>,
    /// Whether `t_world` holds a registered pose yet.
    t_world_registered: bool,
    /// The computation frame `t_world` is in.
    origin: Origin,
    last_scan_time: Option<pelorus_core::Stamp>,
    eval: RuntimeEvaluator,
    /// The device buffers CUDA and ROCm upload scans into in turn, so an upload
    /// never waits for the registration of the scan before. None on the other
    /// backends.
    device_cloud_bufs: Option<[LocatedBufferView<PointXYZIT>; 2]>,
    /// The slot of `device_cloud_bufs` the next upload takes.
    device_cloud_buf_idx: usize,
    /// Reusable buffer for the point cloud on the GPU.
    persistent_cloud_buf: LocatedBufferView<PointXYZIT>,
    /// The deskewed cloud of the last step on the CPU. The CPU backend registers it.
    ram_cloud: LocatedBufferView<PointXYZIT>,
    /// Longest time without a registered scan while standing still, in
    /// seconds, when standing still lets scans coast.
    standstill_interval: Option<f64>,
    /// Stamp of the last registered scan.
    last_registered: Option<pelorus_core::Stamp>,
    /// End stamp of the previous scan, where the interval of the current one
    /// begins.
    previous_scan_end: Option<pelorus_core::Stamp>,
}

/// A registration during a standstill that moves the predicted pose further
/// than this, in metres, ends the standstill.
const STANDSTILL_MOTION: f64 = 0.05;

impl LioCore {
    pub fn new(config: LioConfig, pipeline: Pipeline) -> Self {
        let map = pipeline.map();
        let active_backend = ActiveBackend::detect(&config);
        // TODO avoid casting f32, maybe res needs f64?
        match &active_backend {
            ActiveBackend::Cpu => {}
            #[cfg(feature = "cuda")]
            ActiveBackend::Cuda(_) if pelorus_cuda::get_map_size() > 0 => {}
            #[cfg(feature = "rocm")]
            ActiveBackend::Rocm(_) if pelorus_rocm::get_map_size() > 0 => {}
            #[cfg(feature = "cuda")]
            ActiveBackend::Cuda(stream) => {
                pelorus_cuda::init_map_with_mode(
                    stream,
                    config.map_capacity,
                    config.map_resolution as f32,
                    config.dist_update_sensitivity,
                    config.neighbor_max_range as f32,
                    pelorus_cuda::NeighborType::Neighbor26,
                    config.map_multiresolution,
                );
            }
            #[cfg(feature = "rocm")]
            ActiveBackend::Rocm(stream) => {
                pelorus_rocm::init_map_with_mode(
                    stream,
                    config.map_capacity,
                    config.map_resolution as f32,
                    config.dist_update_sensitivity,
                    config.neighbor_max_range as f32,
                    pelorus_rocm::NeighborType::Neighbor26,
                    config.map_multiresolution,
                );
            }
            #[cfg(feature = "metal")]
            ActiveBackend::Metal(_) if pelorus_metal::get_map_size() > 0 => {}
            #[cfg(feature = "metal")]
            ActiveBackend::Metal(stream) => pelorus_metal::init_map_with_mode(
                stream,
                config.map_capacity,
                config.map_resolution as f32,
                config.dist_update_sensitivity,
                config.neighbor_max_range as f32,
                pelorus_metal::NeighborType::Neighbor26,
                config.map_multiresolution,
            ),
            #[cfg(feature = "vulkan")]
            ActiveBackend::Vulkan(_) if pelorus_vulkan::get_map_size() > 0 => {}
            #[cfg(feature = "vulkan")]
            ActiveBackend::Vulkan(stream) => pelorus_vulkan::init_map_with_mode(
                stream,
                config.map_capacity,
                config.map_resolution as f32,
                config.dist_update_sensitivity,
                config.neighbor_max_range as f32,
                pelorus_vulkan::NeighborType::Neighbor26,
                config.map_multiresolution,
            ),
        }

        #[cfg(device_backend)]
        {
            map.lock().device_intensity =
                crate::device_intensity::DeviceIntensity::new(&active_backend, &config);
        }
        let device_cloud_bufs = None;
        #[cfg(feature = "cuda")]
        let device_cloud_bufs = if let ActiveBackend::Cuda(stream) = &active_backend {
            Some([(); 2].map(|()| LocatedBufferView::alloc_points_cuda(stream, 100_000)))
        } else {
            device_cloud_bufs
        };
        #[cfg(feature = "rocm")]
        let device_cloud_bufs = if let ActiveBackend::Rocm(stream) = &active_backend {
            Some([(); 2].map(|()| LocatedBufferView::alloc_points_rocm(stream, 100_000)))
        } else {
            device_cloud_bufs
        };

        let persistent_cloud_buf = match &active_backend {
            ActiveBackend::Cpu => LocatedBufferView::Ram(Vec::new()),
            #[cfg(feature = "cuda")]
            ActiveBackend::Cuda(_) => LocatedBufferView::Ram(Vec::new()),
            #[cfg(feature = "rocm")]
            ActiveBackend::Rocm(_) => LocatedBufferView::Ram(Vec::new()),
            #[cfg(feature = "metal")]
            ActiveBackend::Metal(stream) => LocatedBufferView::Metal {
                buffer: pelorus_metal::MetalBuffer::new(stream, size_of::<PointXYZIT>(), 100_000),
            },
            #[cfg(feature = "vulkan")]
            ActiveBackend::Vulkan(stream) => LocatedBufferView::Vulkan {
                buffer: pelorus_vulkan::VulkanBuffer::new(stream, size_of::<PointXYZIT>(), 100_000),
            },
        };

        Self {
            pipeline,
            map,
            active_backend,
            #[cfg(feature = "webgpu")]
            webgpu: None,
            t_world: Isometry3::identity(),
            t_last_current: Isometry3::identity(),
            t_world_registered: false,
            origin: Origin::default(),
            last_scan_time: None,
            eval: RuntimeEvaluator::new(),
            device_cloud_bufs,
            device_cloud_buf_idx: 0,
            persistent_cloud_buf,
            ram_cloud: LocatedBufferView::Ram(Vec::new()),
            // Without an IMU no zero-velocity update holds the state.
            standstill_interval: {
                let standstill = config.imu_params.standstill;
                (standstill.enabled && !config.imu_params.lidar_only)
                    .then(|| pelorus_core::double(standstill.lidar_interval))
            },
            last_registered: None,
            previous_scan_end: None,
            config,
        }
    }

    /// The configuration, with the base-to-lidar extrinsic the registration uses.
    pub fn config(&self) -> &LioConfig {
        &self.config
    }

    pub fn pipeline(&self) -> &Pipeline {
        &self.pipeline
    }

    pub fn map(&self) -> &Arc<Mutex<RegistrationState>> {
        &self.map
    }

    pub fn active_backend(&self) -> &ActiveBackend {
        &self.active_backend
    }

    /// Timings of the scans so far, including synchronization and preprocessing.
    pub fn eval(&self) -> &RuntimeEvaluator {
        &self.eval
    }

    pub fn eval_mut(&mut self) -> &mut RuntimeEvaluator {
        &mut self.eval
    }

    /// The deskewed cloud of the last step, on the CPU.
    pub fn deskewed_cloud(&self) -> &[PointXYZIT] {
        match &self.ram_cloud {
            LocatedBufferView::Ram(points) => points,
            #[allow(unreachable_patterns)]
            _ => &[],
        }
    }

    /// The cloud the last step registered, on the backend that registered it.
    pub fn registered_cloud(&self) -> &LocatedBufferView<PointXYZIT> {
        registered_cloud_of(
            &self.active_backend,
            &self.ram_cloud,
            &self.device_cloud_bufs,
            self.device_cloud_buf_idx,
            &self.persistent_cloud_buf,
        )
    }

    /// Predict, register and map one synchronized scan.
    ///
    /// `ready_for_next` receives the scan id once the map is updated, which
    /// releases a threaded synchronizer to the next scan.
    pub fn step(
        &mut self,
        processed: SyncProcessedCloud,
        ready_for_next: Option<&dyn crate::ReadyForNext>,
    ) -> LioStep {
        pelorus_core::complete_synchronously(self.step_inner(processed, ready_for_next, false))
    }

    /// Async scan processing; enables browser GPU readbacks when configured.
    pub async fn step_async(
        &mut self,
        processed: SyncProcessedCloud,
        ready_for_next: Option<&dyn crate::ReadyForNext>,
    ) -> LioStep {
        self.step_inner(processed, ready_for_next, true).await
    }

    #[cfg(feature = "webgpu")]
    pub async fn enable_webgpu(&mut self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.config.cpu_only,
            "registration is set to run on the CPU"
        );
        anyhow::ensure!(
            matches!(self.active_backend, ActiveBackend::Cpu),
            "a native GPU backend is already active"
        );
        {
            let state = self.map.lock();
            anyhow::ensure!(
                state.map.multiresolution_snapshot().is_some()
                    || state.map.single_resolution_snapshot().is_some(),
                "WebGPU requires a multiresolution or single-resolution Nearby26 map"
            );
        }
        self.webgpu = Some(pelorus_wgpu::Correspondence::new().await?);
        Ok(())
    }

    #[cfg(feature = "webgpu")]
    pub fn webgpu_status(&self) -> Result<&str, String> {
        let gpu = self
            .webgpu
            .as_ref()
            .ok_or_else(|| "WebGPU is not enabled".to_owned())?;
        match gpu.failure() {
            Some(error) => Err(error),
            None => Ok(gpu.adapter_name()),
        }
    }

    /// Whether [`preprocess_webgpu`](Self::preprocess_webgpu) runs steps on
    /// the WebGPU device: it is enabled and `preprocessing.backend` puts the
    /// preprocessing on the backend.
    #[cfg(feature = "webgpu")]
    pub fn webgpu_preprocesses(&self, params: &pelorus_core::SyncParameters) -> bool {
        params.preprocessing_backend == pelorus_core::PreprocessingBackend::Backend
            && self
                .webgpu
                .as_ref()
                .is_some_and(|gpu| gpu.failure().is_none())
    }

    /// Preprocess a cloud as [`pelorus_sync::Preprocessor::process`] does,
    /// with the photometric normalization and the downsampling on the WebGPU
    /// device when [`webgpu_preprocesses`](Self::webgpu_preprocesses). The
    /// readbacks are awaited, nothing blocks a browser. A step the device
    /// fails runs on the CPU. The photometric normalization matches the CPU
    /// bit for bit. The downsampling can choose other medoids where points
    /// of a voxel share a time, see the pelorus_wgpu README.
    #[cfg(feature = "webgpu")]
    pub async fn preprocess_webgpu(
        &mut self,
        preprocessor: &mut pelorus_sync::Preprocessor,
        labeled: pelorus_sync::LabeledPointCloud2Msg,
    ) -> Option<pelorus_sync::FilteredCloudMsg> {
        if !self.webgpu_preprocesses(preprocessor.params()) {
            return preprocessor.process(labeled);
        }
        let params = preprocessor.params();
        let photometric = params.photometric.clone();
        let (point_skip, voxel_size) = (params.downsample.point_skip, params.downsample.voxel_size);
        let mut decoded = preprocessor.decode(labeled)?;
        let mut device_ms = None;
        if let (Some(config), Some(points), Some(gpu)) = (
            photometric,
            decoded.photometric_points(),
            self.webgpu.as_mut(),
        ) {
            let started = Instant::now();
            let block = pelorus_sync::photometric::device_params(points.len(), &config);
            match gpu.normalize_photometric(points, &block).await {
                Ok(()) => device_ms = Some(milliseconds_since(started)),
                Err(error) => {
                    log::warn!(
                        "photometric preprocessing runs on the CPU, WebGPU failed: {error:#}"
                    )
                }
            }
        }
        let filtered = preprocessor.filter(decoded, device_ms)?;
        let mut downsampled = None;
        if let Some(gpu) = self.webgpu.as_mut() {
            let started = Instant::now();
            match gpu
                .downsample(filtered.points(), point_skip, voxel_size)
                .await
            {
                Ok(points) => {
                    downsampled = Some(pelorus_sync::DeviceDownsampled {
                        points,
                        milliseconds: milliseconds_since(started),
                    })
                }
                Err(error) => {
                    log::warn!("downsampling runs on the CPU, WebGPU failed: {error:#}")
                }
            }
        }
        preprocessor.finish(filtered, downsampled)
    }

    // A scan updates the map atomically for the predictor thread, as in the
    // synchronous path. The only await is the WebGPU readback, and no other task
    // contends for the map in the meantime.
    #[cfg_attr(feature = "std", expect(clippy::await_holding_lock))]
    async fn step_inner(
        &mut self,
        processed: SyncProcessedCloud,
        ready_for_next: Option<&dyn crate::ReadyForNext>,
        _use_webgpu: bool,
    ) -> LioStep {
        let SyncProcessedCloud {
            scan_id,
            received_at,
            cloud,
            passthrough,
            imu_buffer,
            header: cloud_header,
            end_of_frame_guess,
            runtime_eval,
            should_map_only,
            lidar_end_time_abs: odom_time,
            ..
        } = processed;

        if self.config.base_to_lidar_tf_override {
            self.config.base_to_lidar = self.map.lock().base_to_lidar;
        }
        self.eval.merge(&runtime_eval);

        match &self.active_backend {
            ActiveBackend::Cpu => {}
            // Uploads and kernels are enqueued on the same stream, so the slots
            // can be reused without a host sync here.
            #[cfg(feature = "cuda")]
            ActiveBackend::Cuda(stream) => {
                let buf = next_device_cloud_buf(
                    &mut self.device_cloud_bufs,
                    &mut self.device_cloud_buf_idx,
                );
                buf.realloc_if_needed_cuda(stream, cloud.len());
                buf.upload_from_slice_cuda(stream, cloud.as_slice());
            }
            #[cfg(feature = "rocm")]
            ActiveBackend::Rocm(stream) => {
                let buf = next_device_cloud_buf(
                    &mut self.device_cloud_bufs,
                    &mut self.device_cloud_buf_idx,
                );
                buf.realloc_if_needed_rocm(stream, cloud.len());
                buf.upload_from_slice_rocm(stream, cloud.as_slice());
            }
            #[cfg(feature = "metal")]
            ActiveBackend::Metal(stream) => {
                // Metal uses shared memory. Sync before overwriting to avoid races.
                stream.sync();
                self.persistent_cloud_buf
                    .realloc_if_needed_metal(stream, cloud.len());
                self.persistent_cloud_buf
                    .upload_from_slice_metal(stream, cloud.as_slice());
            }
            #[cfg(feature = "vulkan")]
            ActiveBackend::Vulkan(stream) => {
                stream.sync();
                self.persistent_cloud_buf
                    .realloc_if_needed_vulkan(stream, cloud.len());
                self.persistent_cloud_buf
                    .upload_from_slice_vulkan(stream, cloud.as_slice());
            }
        }
        self.ram_cloud = LocatedBufferView::Ram(cloud);

        let orig_time = cloud_header.stamp;
        let current_cloud_time = pelorus_core::Stamp::from_msg(&odom_time);
        if let Some(existing_last_scan_time) = self.last_scan_time
            && current_cloud_time < existing_last_scan_time
        {
            self.reset_map();
        }

        self.last_scan_time = Some(pelorus_core::Stamp::from_msg(&orig_time));

        let standing_still = self.standing_still(current_cloud_time);
        self.previous_scan_end = Some(current_cloud_time);
        if !should_map_only && standing_still {
            if let Some(ready) = ready_for_next {
                ready.ready(scan_id);
            }
            return LioStep::Coasted {
                scan_id,
                imu_buffer,
                time: current_cloud_time,
                reason: CoastReason::Standstill,
            };
        }

        let init_guess_lidar = self.init_guess_lidar(&end_of_frame_guess);

        let registration_result = {
            let mut map = self.map.lock();
            let cloud_for_reg = registered_cloud_of(
                &self.active_backend,
                &self.ram_cloud,
                &self.device_cloud_bufs,
                self.device_cloud_buf_idx,
                &self.persistent_cloud_buf,
            );
            match map
                .register_and_map_with_full_cloud(
                    RegistrationScan {
                        cloud: cloud_for_reg,
                        imu_transform: init_guess_lidar,
                        lidar_timestamp: current_cloud_time,
                        scan_id: scan_id as usize,
                        map_only: should_map_only,
                    },
                    passthrough.as_deref(),
                    ready_for_next,
                    &mut self.eval,
                    &self.active_backend,
                    #[cfg(feature = "webgpu")]
                    if _use_webgpu {
                        self.webgpu.as_mut().filter(|gpu| gpu.failure().is_none())
                    } else {
                        None
                    },
                )
                .await
            {
                Ok(Some(pose)) => Ok(Some((pose, map.get_state(), map.origin))),
                Ok(None) => Ok(None),
                Err(err) => Err(err),
            }
        };

        let (register_pose, ekf_state, origin) = match registration_result {
            Ok(Some(result)) => result,
            Ok(None) => return LioStep::MapOnly { scan_id },
            Err(error) => return LioStep::Failed { scan_id, error },
        };

        // The registration may have moved the computation frame. The previous
        // pose and the guess follow it, so the motion between scans stays.
        let mut init_guess_lidar = init_guess_lidar;
        if origin.cells != self.origin.cells {
            let shift: [i64; 3] =
                core::array::from_fn(|axis| origin.cells[axis] - self.origin.cells[axis]);
            let metres = origin.shift_in_metres(shift);
            self.t_world.translation.vector -= metres;
            init_guess_lidar.translation.vector -= metres;
        }
        self.origin = origin;

        self.last_registered = Some(current_cloud_time);
        if self.config.imu_params.standstill.enabled {
            let mut map = self.map.lock();
            // How far the registration moved the IMU prediction.
            let correction_translation = pelorus_core::double(
                (init_guess_lidar.inverse() * register_pose.pose)
                    .translation
                    .vector
                    .norm(),
            );
            if map.imu_processing.standstill_since().is_some()
                && correction_translation > STANDSTILL_MOTION
            {
                // The zero-velocity updates held a pose the platform has left.
                log::debug!(
                    "standstill: ended by a registration that moved the pose {:.3}m",
                    correction_translation
                );
                map.imu_processing.end_standstill();
            }
            let speed = pelorus_core::double(map.ekf.state.vel.norm());
            map.imu_processing
                .registered_speed(current_cloud_time, speed);
        }

        let old_t_world = self.t_world;
        self.t_world = if self.config.base_link_frame.is_some() {
            register_pose.base_pose
        } else {
            register_pose.pose
        };
        // transformation from the last pose to the current pose in the local frame
        self.t_last_current = old_t_world.inverse() * self.t_world;
        self.t_world_registered = true;

        let (pose_covariance, twist_covariance) = {
            let guard = self.map.lock();
            let lidar_to_child = if self.config.base_link_frame.is_some() {
                self.config.base_to_lidar.inverse()
            } else {
                Isometry3::identity()
            };
            (
                guard.get_output_pose_covariance(&lidar_to_child),
                guard.get_output_twist_covariance(&self.t_world),
            )
        };

        LioStep::Registered(Box::new(LioScan {
            scan_id,
            received_at,
            cloud_header,
            odom_time,
            current_cloud_time,
            imu_buffer,
            // The full scan goes out only on request. Intensity alone keeps it
            // for the images.
            passthrough: passthrough
                .filter(|_| self.config.sync_params.downsample.bypass_output_downsample),
            register_pose,
            ekf_state,
            t_world: self.t_world,
            init_guess_lidar,
            origin,
            pose_covariance,
            twist_covariance,
        }))
    }

    /// When the current standstill began. `None` while moving or without
    /// zero-velocity updates.
    pub fn standstill_since(&self) -> Option<pelorus_core::Stamp> {
        if !self.config.imu_params.standstill.enabled {
            return None;
        }
        self.map.lock().imu_processing.standstill_since()
    }

    /// Whether the scan ending at `time` lies within a standstill and may
    /// coast on the zero-velocity updates.
    fn standing_still(&self, time: pelorus_core::Stamp) -> bool {
        let (Some(interval), Some(begin), Some(last)) = (
            self.standstill_interval,
            self.previous_scan_end,
            self.last_registered,
        ) else {
            return false;
        };
        let since = self.map.lock().imu_processing.standstill_since();
        since.is_some_and(|since| since <= begin) && (time.0 - last.0) as f64 * 1e-9 < interval
    }

    /// The lidar pose to start the registration from.
    ///
    /// The synchronizer's prediction is the IMU pose T_W_I. Without a
    /// translation the last motion is reused, keeping the predicted rotation
    /// when there is one.
    fn init_guess_lidar(&self, end_of_frame_guess: &Isometry3<Real>) -> Isometry3<Real> {
        let position = end_of_frame_guess.translation.vector;
        let orientation = end_of_frame_guess.rotation.quaternion();
        let rotation = || {
            UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(
                orientation.w,
                orientation.i,
                orientation.j,
                orientation.k,
            ))
        };
        if position.x == 0.0 && position.y == 0.0 && position.z == 0.0 {
            let (world_lidar, last_current_lidar) = lidar_motion(
                self.t_world_registered.then_some(&self.t_world),
                &self.t_last_current,
                self.config.base_link_frame.is_some(),
                &self.config.base_to_lidar,
            );
            // sync did not return a orientation (for example when not using IMU at all), use the last difference as guess
            if orientation.w == 1.0
                && orientation.i == 0.0
                && orientation.j == 0.0
                && orientation.k == 0.0
            {
                world_lidar * last_current_lidar
            } else {
                // there is an orientation calculated by sync for undeskewing the cloud, so we can use that
                world_lidar * Isometry3::from_parts(last_current_lidar.translation, rotation())
            }
        } else {
            let translation = Translation3::new(position.x, position.y, position.z);
            // init_guess from sync is IMU pose T_W_I. Convert to lidar pose T_W_L.
            Isometry3::from_parts(translation, rotation()) * self.pipeline.ext()
        }
    }

    /// Scan time ran backwards: start over with an empty map.
    fn reset_map(&mut self) {
        let mut map = self.map.lock();
        map.clear_localmap(&self.active_backend);

        info!("Resetting map");
        #[cfg(device_backend)]
        let config = &self.config;
        match &self.active_backend {
            ActiveBackend::Cpu => {}
            #[cfg(feature = "cuda")]
            ActiveBackend::Cuda(stream) => pelorus_cuda::init_map_with_mode(
                stream,
                config.map_capacity,
                config.map_resolution as f32,
                config.dist_update_sensitivity,
                config.neighbor_max_range as f32,
                pelorus_cuda::NeighborType::Neighbor26,
                config.map_multiresolution,
            ),
            #[cfg(feature = "rocm")]
            ActiveBackend::Rocm(stream) => pelorus_rocm::init_map_with_mode(
                stream,
                config.map_capacity,
                config.map_resolution as f32,
                config.dist_update_sensitivity,
                config.neighbor_max_range as f32,
                pelorus_rocm::NeighborType::Neighbor26,
                config.map_multiresolution,
            ),
            #[cfg(feature = "metal")]
            ActiveBackend::Metal(stream) => pelorus_metal::init_map_with_mode(
                stream,
                config.map_capacity,
                config.map_resolution as f32,
                config.dist_update_sensitivity,
                config.neighbor_max_range as f32,
                pelorus_metal::NeighborType::Neighbor26,
                config.map_multiresolution,
            ),
            #[cfg(feature = "vulkan")]
            ActiveBackend::Vulkan(stream) => pelorus_vulkan::init_map_with_mode(
                stream,
                config.map_capacity,
                config.map_resolution as f32,
                config.dist_update_sensitivity,
                config.neighbor_max_range as f32,
                pelorus_vulkan::NeighborType::Neighbor26,
                config.map_multiresolution,
            ),
        };
        #[cfg(device_backend)]
        {
            map.device_intensity =
                crate::device_intensity::DeviceIntensity::new(&self.active_backend, &self.config);
        }
        drop(map);
        self.t_world = Isometry3::identity();
        self.t_last_current = Isometry3::identity();
        self.t_world_registered = false;
    }

    /// Quiesce the backend and release this core's GPU buffers.
    ///
    /// The process-wide GPU map stays for other cores. The library front ends
    /// release it through the backend session count, and a process that runs a
    /// single core releases it with [`shutdown_process`](Self::shutdown_process).
    pub fn shutdown(self) {
        self.release();
    }

    /// [`shutdown`](Self::shutdown), then release the process-wide GPU map and
    /// backend state as well.
    pub fn shutdown_process(self) {
        let active_backend = self.release();
        match &active_backend {
            ActiveBackend::Cpu => {}
            #[cfg(feature = "cuda")]
            ActiveBackend::Cuda(_) => pelorus_cuda::cleanup_map(),
            #[cfg(feature = "rocm")]
            ActiveBackend::Rocm(_) => pelorus_rocm::cleanup_map(),
            #[cfg(feature = "metal")]
            ActiveBackend::Metal(_) => pelorus_metal::cleanup_map(),
            #[cfg(feature = "vulkan")]
            // Releases the map *and* the downsample state, so the device and
            // instance are destroyed when `active_backend` drops rather than
            // being left alive for the NVIDIA driver's atexit handler to race
            // against its own worker threads.
            ActiveBackend::Vulkan(_) => pelorus_vulkan::shutdown(),
        }
    }

    fn release(mut self) -> ActiveBackend {
        // Ensure backend work is quiesced and map state is released before GPU
        // buffers/contexts in this thread are dropped.
        self.active_backend.stream_sync();
        // Release GPU buffers before the backend tears the device down. Every
        // child object has to be gone before the device is destroyed.
        self.pipeline.release_gpu_buffers();
        #[cfg(feature = "vulkan")]
        if matches!(self.active_backend, ActiveBackend::Vulkan(_)) {
            drop(::core::mem::replace(
                &mut self.persistent_cloud_buf,
                LocatedBufferView::Ram(Vec::new()),
            ));
        }
        drop(self.device_cloud_bufs.take());
        let Self { active_backend, .. } = self;
        active_backend
    }
}

/// The last lidar pose and the lidar motion of the last step, from `t_world`
/// and `t_last_current`.
///
/// Those follow the output frame, which is the base when one is configured,
/// while the map takes lidar poses. Before the first registration
/// (`t_world` is `None`) the filter has the base at the world origin, which puts
/// the lidar at `base_to_lidar`.
fn lidar_motion(
    t_world: Option<&Isometry3<Real>>,
    t_last_current: &Isometry3<Real>,
    output_is_base: bool,
    base_to_lidar: &Isometry3<Real>,
) -> (Isometry3<Real>, Isometry3<Real>) {
    let output_to_lidar = if output_is_base {
        *base_to_lidar
    } else {
        Isometry3::identity()
    };
    let world_lidar = match t_world {
        Some(t_world) => t_world * output_to_lidar,
        None => *base_to_lidar,
    };
    let last_current_lidar = output_to_lidar.inverse() * t_last_current * output_to_lidar;
    (world_lidar, last_current_lidar)
}

#[cfg(feature = "webgpu")]
fn milliseconds_since(started: Instant) -> Real {
    started.elapsed().as_secs_f64() as Real * 1000.0
}

/// The cloud the last step registered: the CPU cloud on the CPU, the slot of
/// the last upload on CUDA and ROCm, the one device buffer otherwise.
fn registered_cloud_of<'a>(
    backend: &ActiveBackend,
    ram_cloud: &'a LocatedBufferView<PointXYZIT>,
    device_bufs: &'a Option<[LocatedBufferView<PointXYZIT>; 2]>,
    next_slot: usize,
    persistent: &'a LocatedBufferView<PointXYZIT>,
) -> &'a LocatedBufferView<PointXYZIT> {
    if matches!(backend, ActiveBackend::Cpu) {
        return ram_cloud;
    }
    match device_bufs {
        Some(bufs) => &bufs[(next_slot + bufs.len() - 1) % bufs.len()],
        None => persistent,
    }
}

/// The slot of `bufs` the next upload takes, advancing `idx` past it.
#[cfg(any(feature = "cuda", feature = "rocm"))]
fn next_device_cloud_buf<'a>(
    bufs: &'a mut Option<[LocatedBufferView<PointXYZIT>; 2]>,
    idx: &mut usize,
) -> &'a mut LocatedBufferView<PointXYZIT> {
    let bufs = bufs.as_mut().expect("missing device cloud buffers");
    let slot = *idx;
    *idx = (slot + 1) % bufs.len();
    &mut bufs[slot]
}
