//! Low-latency, output-only IMU propagation.

use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{Receiver, Sender, SyncSender},
    },
    thread,
};

use nalgebra::{Isometry3, Translation3, UnitQuaternion, Vector3};
use pelorus_core::{ImuMsg, ImuParameters, LioConfig, Origin};
use ros_pointcloud2::prelude::TimeMsg;

use crate::{
    ImuEkfPrediction,
    eqf::Eqf,
    imu::{ImuPredictionContext, ImuProcessing},
    registration::{RegistrationState, output_pose_covariance, output_twist_covariance},
};

const COMMAND_CAPACITY: usize = 16_384;
const OUTPUT_CAPACITY: usize = 4_096;
const HISTORY_CAPACITY: usize = 32_768;

#[derive(Clone, Debug)]
pub struct RealtimePrediction {
    pub stamp: TimeMsg,
    pub pose: Isometry3<f64>,
    pub linear_velocity_body: Vector3<f64>,
    pub angular_velocity_body: Vector3<f64>,
    pub pose_covariance: [f64; 36],
    pub twist_covariance: [f64; 36],
}

#[derive(Clone)]
struct CorrectedSnapshot {
    state: crate::eqf::StateIKFom,
    covariance: faer::Mat<crate::eqf::Real>,
    /// Origin used to interpret the covariance error coordinates.
    anchor: nalgebra::Vector3<f64>,
    extrinsic_est: bool,
    initialized: bool,
    planar: Option<crate::eqf::Planar>,
    last_time: pelorus_core::Stamp,
    context: ImuPredictionContext,
    /// The computation frame the state is in.
    origin: Origin,
}

enum Command {
    Imu(ImuMsg),
    PrepareExport(CorrectedSnapshot, Vec<ImuMsg>, SyncSender<()>),
    Corrected(CorrectedSnapshot, SyncSender<()>),
    SetBaseToLidar(Isometry3<f64>, SyncSender<()>),
    SetStartupTf(
        Option<Isometry3<f64>>,
        Option<Isometry3<f64>>,
        SyncSender<()>,
    ),
    Shutdown,
}

pub struct RealtimePredictorHandle {
    command_tx: SyncSender<Command>,
    paused: Arc<AtomicBool>,
    pending_corrections: Arc<AtomicUsize>,
}

impl RealtimePredictorHandle {
    pub fn startup_tf_callback(
        &self,
    ) -> impl Fn(Option<Isometry3<f64>>, Option<Isometry3<f64>>) + Send + Sync + use<> {
        let tx = self.command_tx.clone();
        move |imu, base| {
            let (done_tx, done_rx) = std::sync::mpsc::sync_channel(0);
            if tx.send(Command::SetStartupTf(imu, base, done_tx)).is_ok() {
                let _ = done_rx.recv();
            }
        }
    }
    pub fn new(config: &LioConfig) -> (Self, Receiver<RealtimePrediction>) {
        Self::new_with_export(config, None)
    }

    pub fn new_with_export(
        config: &LioConfig,
        export_tx: Option<Sender<RealtimePrediction>>,
    ) -> (Self, Receiver<RealtimePrediction>) {
        let (command_tx, command_rx) = std::sync::mpsc::sync_channel(COMMAND_CAPACITY);
        let (output_tx, output_rx) = std::sync::mpsc::sync_channel(OUTPUT_CAPACITY);
        let paused = Arc::new(AtomicBool::new(true));
        let pending_corrections = Arc::new(AtomicUsize::new(0));
        let worker_paused = Arc::clone(&paused);
        let worker_pending_corrections = Arc::clone(&pending_corrections);
        let worker_config = config.clone();
        thread::spawn(move || {
            worker(
                command_rx,
                output_tx,
                export_tx,
                worker_paused,
                worker_pending_corrections,
                worker_config,
            )
        });
        (
            Self {
                command_tx,
                paused,
                pending_corrections,
            },
            output_rx,
        )
    }

    pub fn imu_callback(&self) -> pelorus_sync::RealtimeImuCallback {
        let tx = self.command_tx.clone();
        Arc::new(move |imu| {
            // This stream is output-only: it must never backpressure sensor ingress.
            let _ = tx.try_send(Command::Imu(imu));
        })
    }

    pub fn lidar_barrier_callback(&self) -> pelorus_sync::RealtimeLidarBarrierCallback {
        let paused = Arc::clone(&self.paused);
        let pending_corrections = Arc::clone(&self.pending_corrections);
        Arc::new(move || {
            pending_corrections.fetch_add(1, Ordering::AcqRel);
            paused.store(true, Ordering::Release);
        })
    }

    /// Release the barrier for a consumed scan that produced no correction
    /// (startup map accumulation or failed registration). Such a scan must not
    /// leave live IMU prediction paused forever.
    pub fn discarded(&self) {
        let previous = self
            .pending_corrections
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                Some(n.saturating_sub(1))
            })
            .unwrap_or(0);
        if previous <= 1 {
            self.paused.store(false, Ordering::Release);
        }
    }

    fn snapshot(registration: &RegistrationState) -> CorrectedSnapshot {
        CorrectedSnapshot {
            state: registration.ekf.state,
            covariance: registration.ekf.cov.clone(),
            anchor: registration.ekf.anchor,
            extrinsic_est: registration.ekf.extrinsic_est,
            initialized: registration.ekf.initialized,
            planar: registration.ekf.planar,
            last_time: registration.ekf.last_time,
            context: registration.imu_processing.prediction_context(),
            origin: registration.origin,
        }
    }

    /// Produce all prediction-only export samples preceding this correction.
    pub fn prepare_export(&self, registration: &RegistrationState, imu_msgs: &[ImuMsg]) {
        let snapshot = Self::snapshot(registration);
        let (completed_tx, completed_rx) = std::sync::mpsc::sync_channel(0);
        if self
            .command_tx
            .send(Command::PrepareExport(
                snapshot,
                imu_msgs.to_vec(),
                completed_tx,
            ))
            .is_err()
        {
            return;
        }
        let _ = completed_rx.recv();
    }

    /// Install a coherent post-correction state. Buffered IMUs are replayed by
    /// the worker before live publication resumes.
    pub fn corrected(&self, registration: &RegistrationState) {
        let snapshot = Self::snapshot(registration);
        let (completed_tx, completed_rx) = std::sync::mpsc::sync_channel(0);
        if self
            .command_tx
            .send(Command::Corrected(snapshot, completed_tx))
            .is_err()
        {
            return;
        }
        // Ensure replay is complete before registration advances again.
        let _ = completed_rx.recv();
    }

    pub fn set_base_to_lidar(&self, base_to_lidar: Isometry3<f64>) {
        let (completed_tx, completed_rx) = std::sync::mpsc::sync_channel(0);
        if self
            .command_tx
            .send(Command::SetBaseToLidar(base_to_lidar, completed_tx))
            .is_err()
        {
            return;
        }
        let _ = completed_rx.recv();
    }
}

impl Drop for RealtimePredictorHandle {
    fn drop(&mut self) {
        let _ = self.command_tx.try_send(Command::Shutdown);
    }
}

struct WorkerState {
    ekf: Eqf,
    imu: ImuProcessing,
    seeded: bool,
    history: VecDeque<ImuMsg>,
    params: ImuParameters,
    base_to_lidar: Isometry3<f64>,
    output_base: bool,
    /// The computation frame the state is in.
    origin: Origin,
}

fn worker(
    command_rx: Receiver<Command>,
    output_tx: SyncSender<RealtimePrediction>,
    export_tx: Option<Sender<RealtimePrediction>>,
    paused: Arc<AtomicBool>,
    pending_corrections: Arc<AtomicUsize>,
    config: LioConfig,
) {
    let lidar_to_imu = Isometry3::from_parts(
        Translation3::from(config.imu_params.initial_translation_lidar_to_imu),
        UnitQuaternion::from_matrix(&config.imu_params.initial_rotation_lidar_to_imu),
    );
    let mut state = WorkerState {
        ekf: Eqf::new(config.sync_params.imu.gravity, config.base_to_lidar),
        imu: ImuProcessing::new(
            &config.imu_params,
            config.sync_params.imu.gravity,
            &lidar_to_imu,
            &config.base_to_lidar,
        ),
        seeded: false,
        history: VecDeque::new(),
        params: config.imu_params,
        base_to_lidar: config.base_to_lidar,
        output_base: config.base_link_frame.is_some(),
        origin: Origin::default(),
    };
    let mut export_state = export_tx.as_ref().map(|_| WorkerState {
        ekf: Eqf::new(config.sync_params.imu.gravity, config.base_to_lidar),
        imu: ImuProcessing::new(
            &config.imu_params,
            config.sync_params.imu.gravity,
            &lidar_to_imu,
            &config.base_to_lidar,
        ),
        seeded: false,
        history: VecDeque::new(),
        params: config.imu_params,
        base_to_lidar: config.base_to_lidar,
        output_base: config.base_link_frame.is_some(),
        origin: Origin::default(),
    });

    while let Ok(command) = command_rx.recv() {
        match command {
            Command::Imu(imu) => {
                push_history(&mut state.history, imu.clone());
                if state.seeded
                    && !paused.load(Ordering::Acquire)
                    && let Some(prediction) = state.predict(&imu)
                {
                    let _ = output_tx.try_send(prediction);
                }
            }
            Command::PrepareExport(snapshot, imu_msgs, completed) => {
                if let (Some(export_state), Some(export_tx)) =
                    (export_state.as_mut(), export_tx.as_ref())
                {
                    if export_state.seeded {
                        let interval_end = snapshot.last_time;
                        let interval: Vec<_> = imu_msgs
                            .iter()
                            .filter(|imu| {
                                let stamp = pelorus_core::Stamp::from_msg(&imu.stamp);
                                stamp > export_state.ekf.last_time && stamp < interval_end
                            })
                            .cloned()
                            .collect();
                        for imu in interval {
                            if let Some(prediction) = export_state.predict(&imu) {
                                let _ = export_tx.send(prediction);
                            }
                        }
                    }
                    export_state.install(snapshot.clone());
                }
                let _ = completed.send(());
            }

            Command::Corrected(snapshot, completed) => {
                state.install(snapshot);
                let previous_pending = pending_corrections
                    .try_update(Ordering::AcqRel, Ordering::Acquire, |pending| {
                        Some(pending.saturating_sub(1))
                    })
                    .unwrap_or(0);
                let remaining_corrections = previous_pending.saturating_sub(1);
                if remaining_corrections == 0 {
                    let replay: Vec<_> = state
                        .history
                        .iter()
                        .filter(|imu| {
                            pelorus_core::Stamp::from_msg(&imu.stamp) > state.ekf.last_time
                        })
                        .cloned()
                        .collect();
                    let mut latest = None;
                    for imu in replay {
                        latest = state.predict(&imu).or(latest);
                    }
                    if let Some(prediction) = latest {
                        let _ = output_tx.try_send(prediction);
                    }
                    paused.store(false, Ordering::Release);
                }
                let _ = completed.send(());
            }
            Command::SetBaseToLidar(base_to_lidar, completed) => {
                state.set_base_to_lidar(base_to_lidar);
                if let Some(export_state) = export_state.as_mut() {
                    export_state.set_base_to_lidar(base_to_lidar);
                }
                let _ = completed.send(());
            }
            Command::SetStartupTf(imu, base, completed) => {
                for worker in ::core::iter::once(&mut state).chain(export_state.iter_mut()) {
                    if let Some(imu) = imu {
                        worker.imu.set_lidar_to_imu(&imu);
                        worker.ekf.state.offset_t_l_i = imu.translation.vector;
                        worker.ekf.state.offset_r_l_i = crate::eqf::SO3::try_from_mat(
                            imu.rotation.to_rotation_matrix().matrix(),
                        )
                        .unwrap();
                    }
                    if let Some(base) = base {
                        worker.set_base_to_lidar(base);
                    }
                }
                let _ = completed.send(());
            }
            Command::Shutdown => break,
        }
    }
}

fn push_history(history: &mut VecDeque<ImuMsg>, imu: ImuMsg) {
    history.push_back(imu);
    while history.len() > HISTORY_CAPACITY {
        history.pop_front();
    }
}

impl WorkerState {
    fn set_base_to_lidar(&mut self, base_to_lidar: Isometry3<f64>) {
        self.base_to_lidar = base_to_lidar;
        self.ekf.base_to_lidar = base_to_lidar;
        self.imu.set_base_to_lidar(&base_to_lidar);
    }

    fn install(&mut self, snapshot: CorrectedSnapshot) {
        self.ekf.state = snapshot.state;
        self.ekf.cov = snapshot.covariance;
        self.ekf.anchor = snapshot.anchor;
        self.ekf.extrinsic_est = snapshot.extrinsic_est;
        self.ekf.initialized = snapshot.initialized;
        self.ekf.planar = snapshot.planar;
        self.ekf.last_time = snapshot.last_time;
        self.imu.restore_prediction_context(&snapshot.context);
        self.seeded = snapshot.context.ekf_inited;
        self.origin = snapshot.origin;
    }

    fn predict(&mut self, tail: &ImuMsg) -> Option<RealtimePrediction> {
        let context = self.imu.prediction_context();
        let head = &context.last_imu;
        let head_stamp = pelorus_core::Stamp::from_msg(&head.stamp);
        let tail_stamp = pelorus_core::Stamp::from_msg(&tail.stamp);
        let dt = tail_stamp.secs_since(self.ekf.last_time.max(head_stamp));
        if !dt.is_finite() || dt <= 0.0 {
            return None;
        }
        let mean_acc = self.imu.mean_acc_norm();
        if mean_acc <= f64::EPSILON {
            return None;
        }
        let gravity = self.imu.gravity();
        let acc = [
            (head.linear_acceleration[0] + tail.linear_acceleration[0]) * 0.5 * gravity / mean_acc,
            (head.linear_acceleration[1] + tail.linear_acceleration[1]) * 0.5 * gravity / mean_acc,
            (head.linear_acceleration[2] + tail.linear_acceleration[2]) * 0.5 * gravity / mean_acc,
        ];
        let gyro = [
            (head.angular_velocity[0] + tail.angular_velocity[0]) * 0.5,
            (head.angular_velocity[1] + tail.angular_velocity[1]) * 0.5,
            (head.angular_velocity[2] + tail.angular_velocity[2]) * 0.5,
        ];
        self.imu.predict(&mut self.ekf, acc, gyro, dt).ok()?;
        self.ekf.correct_kinematics(
            self.params.kinematic_model,
            Vector3::from(tail.angular_velocity),
            self.params.kinematic_constraint_std,
        );
        self.imu.update_realtime_tail(tail, self.ekf.state);
        Some(self.output(tail.stamp))
    }

    fn output(&self, stamp: TimeMsg) -> RealtimePrediction {
        let state = ImuEkfPrediction {
            pose: Isometry3::from_parts(
                Translation3::from(self.ekf.state.pos),
                *self.ekf.state.rot.quaternion(),
            ),
            linear_velocity: self.ekf.state.vel,
            angular_velocity: self.imu.angvel_last,
            lidar_imu_extrinsic: Isometry3::from_parts(
                Translation3::from(self.ekf.state.offset_t_l_i),
                *self.ekf.state.offset_r_l_i.quaternion(),
            ),
            accel_bias: self.ekf.state.ba,
            gyro_bias: self.ekf.state.bg,
        };
        let lidar_pose = state.pose * state.lidar_imu_extrinsic;
        let pose = if self.output_base {
            lidar_pose * self.base_to_lidar.inverse()
        } else {
            lidar_pose
        };
        let lidar_to_output = if self.output_base {
            self.base_to_lidar.inverse()
        } else {
            Isometry3::identity()
        };
        let (linear_velocity_body, angular_velocity_body) = state.body_twist(&pose);
        RealtimePrediction {
            stamp,
            pose: self.origin.to_world(&pose),
            linear_velocity_body,
            angular_velocity_body,
            pose_covariance: output_pose_covariance(&self.ekf, &lidar_to_output),
            twist_covariance: output_twist_covariance(&self.ekf, &pose, &self.imu.ekf_cov_gyr),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn map_only_startup_does_not_block_live_imu_odometry() {
        // Not Earth's, so that a fixed 9.81 anywhere would move the platform.
        let gravity = 3.71;
        let mut config = LioConfig::default();
        config.sync_params.imu.gravity = gravity;
        config.imu_params.initial_rotation_lidar_to_imu = nalgebra::Matrix3::identity();
        config.imu_params.kinematic_model = pelorus_core::KinematicModel::Full3D;
        let (tx, rx) = std::sync::mpsc::sync_channel(1024);
        let (out_tx, out_rx) = std::sync::mpsc::sync_channel(1024);
        let paused = Arc::new(AtomicBool::new(true));
        let pending = Arc::new(AtomicUsize::new(0));
        let predictor = RealtimePredictorHandle {
            command_tx: tx.clone(),
            paused: Arc::clone(&paused),
            pending_corrections: Arc::clone(&pending),
        };
        let barrier = predictor.lidar_barrier_callback();
        barrier();
        assert_eq!(pending.load(Ordering::Acquire), 1);
        predictor.discarded();
        assert_eq!(pending.load(Ordering::Acquire), 0);
        barrier();
        let handle = thread::spawn(move || worker(rx, out_tx, None, paused, pending, config));
        let mut imu = ImuMsg {
            stamp: pelorus_core::Stamp::from_secs(1.0).to_msg(),
            linear_acceleration: [0.0, 0.0, gravity],
            ..Default::default()
        };
        let ekf = Eqf::new(gravity, Isometry3::identity());
        let snapshot = CorrectedSnapshot {
            state: ekf.state,
            covariance: ekf.cov,
            anchor: ekf.anchor,
            extrinsic_est: false,
            initialized: true,
            planar: None,
            last_time: pelorus_core::Stamp::from_secs(1.0),
            context: ImuPredictionContext {
                last_imu: imu.clone(),
                mean_acc: Vector3::new(0.0, 0.0, gravity),
                angvel_last: Vector3::zeros(),
                ekf_inited: true,
            },
            origin: Origin::default(),
        };
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel(0);
        tx.send(Command::Corrected(snapshot, done_tx)).unwrap();
        done_rx.recv().unwrap();
        for i in 1..=400 {
            imu.stamp = pelorus_core::Stamp::from_secs(1.0 + i as f64 / 400.0).to_msg();
            tx.send(Command::Imu(imu.clone())).unwrap();
            let prediction = out_rx
                .recv_timeout(std::time::Duration::from_secs(2))
                .expect("live IMU prediction without any LiDAR command");
            assert_eq!(
                pelorus_core::Stamp::from_msg(&prediction.stamp),
                pelorus_core::Stamp::from_msg(&imu.stamp)
            );
            assert!(
                prediction
                    .pose
                    .translation
                    .vector
                    .iter()
                    .all(|v| v.abs() < 1e-9)
            );
        }
        tx.send(Command::Shutdown).unwrap();
        handle.join().unwrap();
    }
}
