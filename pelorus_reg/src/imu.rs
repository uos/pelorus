use alloc::vec;
use pelorus_core::Real;

use log::warn;
use nalgebra::*;
use pelorus_core::log_debouncer::should_log_once_default;
use pelorus_core::{
    ImuMsg, ImuParameters, KinematicModel, PointXYZIT, Stamp, adaptive_execution::ExecutionMode,
    double,
};
#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::eqf::Eqf;
use crate::standstill::StandstillDetector;
pub type SE3 = crate::eqf::SE3;
pub type SO3 = crate::eqf::SO3;

// Initial state covariance. Changes with prediction (increase) and correction (decrease)
const COV1: Real = 0.00001;
const COV2: Real = 0.0001;
const COV3: Real = 0.001;

// Conservative eligibility limits, not a proof that the platform is stationary.
const STARTUP_GYRO_RATE_LIMIT: Real = 0.05; // rad/s
const MOVING_START_GRAVITY_VARIANCE: Real = 1.0; // (m/s^2)^2, deliberately uncertain
const STARTUP_ACCEL_VARIANCE_LIMIT: Real = 0.01; // (m/s^2)^2

pub struct ImuProcessing {
    ekf_inited: bool,
    last_imu: crate::ImuMsg,
    cov_acc: Vector3<Real>,
    cov_acc_bias: Vector3<Real>,
    cov_gyr: Vector3<Real>,
    cov_gyr_bias: Vector3<Real>,
    mean_acc: Vector3<Real>,
    mean_gyr: Vector3<Real>,
    lidar_to_imu_t: Vector3<Real>,
    lidar_to_imu_r: Matrix3<Real>,
    lidar_to_base_t: Vector3<Real>,
    lidar_to_base_r: Matrix3<Real>,
    pub angvel_last: Vector3<Real>,
    acc_s_last: Vector3<Real>,
    imu_state: crate::eqf::StateIKFom,
    /// Magnitude of gravity in m/s^2. The mean reading at rest is scaled to it.
    gravity: Real,
    pub ekf_cov_gyr_bias: Matrix3<Real>,
    pub ekf_cov_acc_bias: Matrix3<Real>,
    pub ekf_cov_acc: Matrix3<Real>,
    pub ekf_cov_gyr: Matrix3<Real>,
    pub wheel_odom_cov_override: Option<Real>,
    /// Judges standstill when zero-velocity updates are enabled.
    standstill: Option<StandstillDetector>,
    /// Variance of the zero-velocity measurement, in (m/s)^2.
    standstill_variance: Real,
}

#[cfg(feature = "threads")]
#[derive(Clone)]
pub(crate) struct ImuPredictionContext {
    pub last_imu: crate::ImuMsg,
    pub mean_acc: Vector3<Real>,
    pub angvel_last: Vector3<Real>,
    pub ekf_inited: bool,
}

impl Default for ImuProcessing {
    fn default() -> Self {
        let params = ImuParameters::default();
        Self {
            ekf_inited: false,
            cov_acc: params.cov_acc,
            cov_gyr: params.cov_gyr,
            last_imu: crate::ImuMsg::default(),
            mean_acc: Vector3::zeros(),
            mean_gyr: Vector3::zeros(),
            lidar_to_imu_t: Vector3::zeros(),
            lidar_to_imu_r: Matrix3::identity(),
            lidar_to_base_t: Vector3::zeros(),
            lidar_to_base_r: Matrix3::identity(),
            ekf_cov_gyr_bias: Matrix3::zeros(),
            ekf_cov_acc_bias: Matrix3::zeros(),
            ekf_cov_acc: Matrix3::zeros(),
            ekf_cov_gyr: Matrix3::zeros(),
            wheel_odom_cov_override: None,
            cov_acc_bias: params.cov_acc_bias,
            cov_gyr_bias: params.cov_gyr_bias,
            angvel_last: Vector3::zeros(),
            acc_s_last: Vector3::zeros(),
            imu_state: crate::eqf::StateIKFom::default(),
            gravity: crate::eqf::GRAVITY_DEFAULT,
            standstill: None,
            standstill_variance: 0.0,
        }
    }
}

#[derive(Clone, Debug, Copy)]
struct Pose6D {
    offset_time: Real,
    acc: nalgebra::Vector3<Real>,
    gyr: nalgebra::Vector3<Real>,
    vel: nalgebra::Vector3<Real>,
    pose: SE3,
}

impl Pose6D {
    pub fn new(
        offset_time: Real,
        acc: nalgebra::Vector3<Real>,
        gyr: nalgebra::Vector3<Real>,
        vel: nalgebra::Vector3<Real>,
        pose: SE3,
    ) -> Self {
        Self {
            offset_time,
            acc,
            gyr,
            vel,
            pose,
        }
    }
}

impl ImuProcessing {
    #[cfg(feature = "threads")]
    pub(crate) fn prediction_context(&self) -> ImuPredictionContext {
        ImuPredictionContext {
            last_imu: self.last_imu.clone(),
            mean_acc: self.mean_acc,
            angvel_last: self.angvel_last,
            ekf_inited: self.ekf_inited,
        }
    }

    #[cfg(feature = "threads")]
    pub(crate) fn restore_prediction_context(&mut self, context: &ImuPredictionContext) {
        self.last_imu = context.last_imu.clone();
        self.mean_acc = context.mean_acc;
        self.angvel_last = context.angvel_last;
        self.ekf_inited = context.ekf_inited;
    }

    #[cfg(feature = "threads")]
    pub(crate) fn update_realtime_tail(
        &mut self,
        tail: &crate::ImuMsg,
        state: crate::eqf::StateIKFom,
    ) {
        self.last_imu = tail.clone();
        self.imu_state = state;
        self.angvel_last = tail.gyro() - state.bg;
    }

    /// Follows the computation frame that moved by `metres`.
    pub(crate) fn shift(&mut self, metres: &Vector3<Real>) {
        self.imu_state.pos -= metres;
    }

    #[cfg(feature = "threads")]
    pub(crate) fn mean_acc_norm(&self) -> Real {
        self.mean_acc.norm()
    }

    #[cfg(feature = "threads")]
    pub(crate) fn gravity(&self) -> Real {
        self.gravity
    }

    /// `gravity` is its magnitude in m/s^2 where the platform is.
    pub fn new(
        params: &ImuParameters,
        gravity: Real,
        lidar_to_imu: &Isometry3<Real>,
        base_to_lidar: &Isometry3<Real>,
    ) -> Self {
        let mut s = Self {
            gravity,
            ..Self::default()
        };

        s.ekf_cov_acc[(0, 0)] = params.cov_acc[0];
        s.ekf_cov_acc[(1, 1)] = params.cov_acc[1];
        s.ekf_cov_acc[(2, 2)] = params.cov_acc[2];

        s.ekf_cov_gyr[(0, 0)] = params.cov_gyr[0];
        s.ekf_cov_gyr[(1, 1)] = params.cov_gyr[1];
        s.ekf_cov_gyr[(2, 2)] = params.cov_gyr[2];

        s.ekf_cov_gyr_bias[(0, 0)] = params.cov_gyr_bias[0];
        s.ekf_cov_gyr_bias[(1, 1)] = params.cov_gyr_bias[1];
        s.ekf_cov_gyr_bias[(2, 2)] = params.cov_gyr_bias[2];

        s.ekf_cov_acc_bias[(0, 0)] = params.cov_acc_bias[0];
        s.ekf_cov_acc_bias[(1, 1)] = params.cov_acc_bias[1];
        s.ekf_cov_acc_bias[(2, 2)] = params.cov_acc_bias[2];

        s.cov_acc = params.cov_acc;
        s.cov_gyr = params.cov_gyr;
        s.cov_gyr_bias = params.cov_gyr_bias;
        s.cov_acc_bias = params.cov_acc_bias;
        s.wheel_odom_cov_override = params.wheel_odom_cov_override;
        if params.standstill.enabled {
            s.standstill = Some(StandstillDetector::new(params.standstill));
            s.standstill_variance = params.standstill.velocity_std * params.standstill.velocity_std;
        }

        s.lidar_to_imu_r = *lidar_to_imu.rotation.to_rotation_matrix().matrix();
        s.lidar_to_imu_t = lidar_to_imu.translation.vector;

        let lidar_to_base = base_to_lidar.inverse();
        s.lidar_to_base_r = *lidar_to_base.rotation.to_rotation_matrix().matrix();
        s.lidar_to_base_t = lidar_to_base.translation.vector;

        s
    }

    /// When the current standstill began, `None` while moving or without
    /// zero-velocity updates.
    pub fn standstill_since(&self) -> Option<Stamp> {
        self.standstill.as_ref().and_then(StandstillDetector::since)
    }

    /// The registered scan stamped `time` measured `speed` in m/s, which may
    /// arm the standstill detection.
    pub fn registered_speed(&mut self, time: Stamp, speed: f64) {
        if let Some(detector) = self.standstill.as_mut() {
            detector.registered(time, speed);
        }
    }

    /// End the current standstill, because a registration found the platform
    /// moved.
    pub fn end_standstill(&mut self) {
        if let Some(detector) = self.standstill.as_mut() {
            detector.end();
        }
    }

    pub fn set_lidar_to_imu(&mut self, lidar_to_imu: &Isometry3<Real>) {
        self.lidar_to_imu_r = *lidar_to_imu.rotation.to_rotation_matrix().matrix();
        self.lidar_to_imu_t = lidar_to_imu.translation.vector;
    }

    pub fn set_base_to_lidar(&mut self, base_to_lidar: &Isometry3<Real>) {
        let lidar_to_base = base_to_lidar.inverse();
        self.lidar_to_base_r = *lidar_to_base.rotation.to_rotation_matrix().matrix();
        self.lidar_to_base_t = lidar_to_base.translation.vector;
    }

    pub fn initialize(&mut self, msgs: &[ImuMsg], ekf: &mut crate::eqf::Eqf) -> Vector3<Real> {
        let mut n = 1.0;
        self.last_imu = crate::ImuMsg::default();
        self.mean_acc = msgs[0].acc();
        self.mean_gyr = msgs[0].gyro();

        for msg in msgs {
            let cur_acc: Vector3<Real> = msg.acc();
            let cur_gyr: Vector3<Real> = msg.gyro();

            self.mean_acc += (cur_acc - self.mean_acc) / n;
            self.mean_gyr += (cur_gyr - self.mean_gyr) / n;

            self.cov_acc = self.cov_acc * (n - 1.0) / n
                + (cur_acc - self.mean_acc).component_mul(&(cur_acc - self.mean_acc)) * (n - 1.0)
                    / (n * n);
            self.cov_gyr = self.cov_gyr * (n - 1.0) / n
                + (cur_gyr - self.mean_gyr).component_mul(&(cur_gyr - self.mean_gyr)) * (n - 1.0)
                    / (n * n);

            n += 1.0;
        }

        // A rotating startup is not a zero-rate observation. Only use the
        // initial mean as bias when this short window is plausibly quiet.
        // Slow constant motion remains indistinguishable from bias using IMU alone.
        let quiet_gyro = msgs
            .iter()
            .all(|m| m.gyro().norm() <= STARTUP_GYRO_RATE_LIMIT);
        let accel_variance = msgs.iter().fold(Vector3::zeros(), |sum, m| {
            let delta = m.acc() - self.mean_acc;
            sum + delta.component_mul(&delta)
        }) / msgs.len() as Real;
        let quiet_accel = accel_variance
            .iter()
            .all(|v| *v <= STARTUP_ACCEL_VARIANCE_LIMIT);
        if quiet_gyro && quiet_accel {
            ekf.state.bg = self.mean_gyr;
        } else {
            ekf.state.bg = Vector3::zeros();
            warn!(
                "IMU startup is not quiet; keeping zero gyro-bias prior instead of treating rotation as bias"
            );
            // 2D mode keeps the gravity of this window as level for the whole
            // run, so a moving start tilts it for good.
            if ekf.planar.is_some_and(|planar| planar.levels_at_start()) {
                warn!(
                    "The IMU was not at rest during imu.initial_setup. 2D mode levels the IMU with the gravity of this window for the whole run. Let the platform stand still for longer at startup, or set imu.planar_leveling = Disable if the recording starts in motion."
                );
            }
        }
        ekf.state.offset_t_l_i = self.lidar_to_imu_t;
        ekf.state.offset_r_l_i = SO3::try_from_mat(&self.lidar_to_imu_r).unwrap();

        // Initialize R_W_I so the world frame aligns with the base frame (not the IMU or lidar frame).
        // self.lidar_to_base_r is R_L_B, the inverse of the configured base_to_lidar.
        let r_b_l = self.lidar_to_base_r.transpose();
        let r_l_i = self.lidar_to_imu_r.transpose();
        let r_w_i_mat = r_b_l * r_l_i;
        ekf.state.rot = SO3::try_from_mat(&r_w_i_mat).unwrap();

        let p_l_b = self.lidar_to_base_t;
        let p_i_b = self.lidar_to_imu_r * p_l_b + self.lidar_to_imu_t;
        ekf.state.pos = -(ekf.state.rot.matrix() * p_i_b);

        let g_imu = -self.mean_acc / self.mean_acc.norm() * self.gravity;
        ekf.state.grav = ekf.state.rot.matrix() * g_imu;

        // This covariance is being written fresh, so it is expressed about whatever
        // origin we declare here. Anchor on the robot so it means what the diagonal
        // below says it means.
        ekf.anchor = ekf.state.pos;
        ekf.cov = faer::Mat::<Real>::identity(24, 24);

        // 24-dim state: pos(0-2), rot(3-5), offset_R(6-8), offset_T(9-11), vel(12-14), bg(15-17), ba(18-20), grav(21-23)
        // bg bias covariance (15-17)
        ekf.cov[(15, 15)] = COV2;
        ekf.cov[(16, 16)] = COV2;
        ekf.cov[(17, 17)] = COV2;

        ekf.cov[(18, 18)] = COV3;
        ekf.cov[(19, 19)] = COV3;
        ekf.cov[(20, 20)] = COV3;

        // grav covariance (21-23)
        // Startup acceleration is not a precise gravity observation under motion.
        let gravity_cov = if quiet_gyro && quiet_accel {
            COV1
        } else {
            MOVING_START_GRAVITY_VARIANCE
        };
        ekf.cov[(21, 21)] = gravity_cov;
        ekf.cov[(22, 22)] = gravity_cov;
        ekf.cov[(23, 23)] = gravity_cov;

        self.last_imu = msgs[msgs.len() - 1].clone();

        self.ekf_inited = true;
        ekf.initialized = true;

        self.mean_acc
    }

    pub fn undistort(
        &mut self,
        ekf: &mut Eqf,
        scan: crate::UndistortScan<'_>,
        kinematic: KinematicModel,
        constraint_std: Real,
        execution_mode: ExecutionMode,
    ) -> Option<Real> {
        let crate::UndistortScan {
            imu_msgs,
            odom_msgs,
            last_cloud_end_time,
            cloud_begin_time,
            cloud_end_time,
            cloud,
            cloud_passthrough,
            deskew,
        } = scan;
        debug_assert!(!imu_msgs.is_empty());
        debug_assert!(last_cloud_end_time.is_set());
        debug_assert!(cloud_begin_time.is_set());
        debug_assert!(cloud_end_time.is_set());

        let gravity = self.gravity;
        let mean_acc = self.mean_acc.norm();

        self.imu_state = ekf.state;

        let mut imu_poses = vec![Pose6D::new(
            0.0,
            self.acc_s_last,
            self.angvel_last,
            ekf.state.vel,
            ekf.state.pose(),
        )];

        let mut angvel_avr_x = 0.0;
        let mut angvel_avr_y = 0.0;
        let mut angvel_avr_z = 0.0;

        let mut acc_avr_x = 0.0;
        let mut acc_avr_y = 0.0;
        let mut acc_avr_z = 0.0;

        let mut all_imus = ::core::iter::once(&self.last_imu).chain(imu_msgs.iter());

        let mut head = all_imus.next()?;

        // Keep odometry corrections in lockstep with IMU prediction.
        ekf.last_time = last_cloud_end_time;
        let mut odom_iter = odom_msgs.iter().peekable();

        for tail in all_imus {
            let head_stamp = Stamp::from_msg(&head.stamp);
            let tail_stamp = Stamp::from_msg(&tail.stamp);

            if head_stamp == tail_stamp {
                if should_log_once_default("imu_same_stamp_skip") {
                    warn!("Found the same stamps from IMU, skipping a msg");
                }
                head = tail;
                continue;
            }

            debug_assert!(head_stamp < tail_stamp);

            let (head_gyro, tail_gyro) = (head.gyro(), tail.gyro());
            let (head_acc, tail_acc) = (head.acc(), tail.acc());
            angvel_avr_x = (head_gyro[0] + tail_gyro[0]) * 0.5;
            angvel_avr_y = (head_gyro[1] + tail_gyro[1]) * 0.5;
            angvel_avr_z = (head_gyro[2] + tail_gyro[2]) * 0.5;

            acc_avr_x = (head_acc[0] + tail_acc[0]) * 0.5 * gravity / mean_acc;
            acc_avr_y = (head_acc[1] + tail_acc[1]) * 0.5 * gravity / mean_acc;
            acc_avr_z = (head_acc[2] + tail_acc[2]) * 0.5 * gravity / mean_acc;

            let avr_x = [acc_avr_x, acc_avr_y, acc_avr_z];
            let angvel_avr = [angvel_avr_x, angvel_avr_y, angvel_avr_z];

            // Process events in timestamp order: advance to each odometry sample,
            // correct there, and only then finish the interval at the IMU sample.
            while let Some(odom) = odom_iter.peek() {
                let odom_time = Stamp::from_msg(&odom.stamp);
                if odom_time > tail_stamp {
                    break;
                }

                let dt_pred = odom_time.secs_since(ekf.last_time);
                if dt_pred > 0.0 {
                    _ = self.predict(ekf, avr_x, angvel_avr, dt_pred);
                    ekf.correct_kinematics(kinematic, tail.gyro(), constraint_std);
                } else if dt_pred < 0.0 {
                    if should_log_once_default("skip_odom_non_positive_dt") {
                        warn!("Skipping stale odom sample with dt: {dt_pred:.6}");
                    }
                    odom_iter.next();
                    continue;
                }
                ekf.correct_with_body_velocities(
                    *(*odom),
                    kinematic,
                    self.wheel_odom_cov_override,
                    Vector3::new(angvel_avr_x, angvel_avr_y, angvel_avr_z),
                );
                odom_iter.next();
            }

            let dt_to_tail = tail_stamp.secs_since(ekf.last_time);
            if dt_to_tail > 0.0 {
                _ = self.predict(ekf, avr_x, angvel_avr, dt_to_tail);
                ekf.correct_kinematics(kinematic, tail.gyro(), constraint_std);
            }

            if let Some(detector) = self.standstill.as_mut()
                && ekf.last_time == tail_stamp
            {
                let gyro = tail.gyro() - ekf.state.bg;
                let accel = tail.acc() * (gravity / mean_acc);
                if detector.observe(
                    tail_stamp,
                    gyro.map(double).into(),
                    accel.map(double).into(),
                ) {
                    ekf.correct_zero_velocity(self.standstill_variance);
                }
            }

            self.imu_state = ekf.state;

            let tail_ang_vel: Vector3<Real> = tail.gyro();
            let tail_lin_acc: Vector3<Real> = tail.acc();
            self.angvel_last = tail_ang_vel - self.imu_state.bg;
            self.acc_s_last = self.imu_state.pose().rotation().matrix()
                * ((tail_lin_acc * gravity / mean_acc) - self.imu_state.ba)
                + self.imu_state.grav;

            // A zero acceleration mean indicates missing initialization data.
            debug_assert!(!self.acc_s_last.iter().any(|a| a.is_nan()));

            let offs_t = tail_stamp.secs_since(cloud_begin_time);
            imu_poses.push(Pose6D::new(
                offs_t,
                self.acc_s_last,
                self.angvel_last,
                self.imu_state.vel,
                self.imu_state.pose(),
            ));

            head = tail;
        }

        self.last_imu = imu_msgs[imu_msgs.len() - 1].clone();

        let avr_x = [acc_avr_x, acc_avr_y, acc_avr_z];
        let angvel_avr = [angvel_avr_x, angvel_avr_y, angvel_avr_z];

        while let Some(odom) = odom_iter.peek() {
            let odom_time = Stamp::from_msg(&odom.stamp);
            if odom_time > cloud_end_time {
                break;
            }

            let dt_pred = odom_time.secs_since(ekf.last_time);
            if dt_pred > 0.0 {
                _ = self.predict(ekf, avr_x, angvel_avr, dt_pred);
                let gyro = Vector3::new(angvel_avr_x, angvel_avr_y, angvel_avr_z);
                ekf.correct_kinematics(kinematic, gyro, constraint_std);
            } else if dt_pred < 0.0 {
                if should_log_once_default("skip_odom_non_positive_dt") {
                    warn!("Skipping stale odom sample with dt: {dt_pred:.6}");
                }
                odom_iter.next();
                continue;
            }

            ekf.correct_with_body_velocities(
                *(*odom),
                kinematic,
                self.wheel_odom_cov_override,
                Vector3::new(angvel_avr_x, angvel_avr_y, angvel_avr_z),
            );
            odom_iter.next();
        }

        let dt = cloud_end_time.secs_since(ekf.last_time);
        assert!(dt >= 0.0);
        let _ = self.predict(ekf, avr_x, angvel_avr, dt);
        let gyro = Vector3::new(angvel_avr_x, angvel_avr_y, angvel_avr_z);
        ekf.correct_kinematics(kinematic, gyro, constraint_std);
        self.imu_state = ekf.state;

        if deskew {
            let imu_state_pose_translation = self.imu_state.pose().translation();
            let imu_state_pose_rotation_t = self.imu_state.pose().rotation().matrix().transpose();
            let imu_state_lidar_to_imu_t = self.imu_state.offset_t_l_i;
            let imu_state_lidar_to_imu_r = self.imu_state.offset_r_l_i.matrix();
            let imu_state_lidar_to_imu_r_t = imu_state_lidar_to_imu_r.transpose();
            let imu_poses_for_downsampled = imu_poses.clone();
            let point_count =
                cloud.len() + cloud_passthrough.as_ref().map_or(0, |points| points.len());

            let deskew = |point: &mut PointXYZIT| {
                // For each point, find the correct IMU pose interval.
                // binary_search_by finds the index of the first pose with a timestamp >= the point's timestamp.

                let tail_idx = imu_poses_for_downsampled
                    .binary_search_by(|p| {
                        p.offset_time
                            .partial_cmp(&(point.timestamp as Real))
                            .unwrap_or(::core::cmp::Ordering::Less)
                    })
                    .unwrap_or_else(|e| e);

                if tail_idx == 0 || tail_idx >= imu_poses_for_downsampled.len() {
                    // point is before the first pose or after the last.
                    return;
                }
                let head_idx = tail_idx - 1;

                let head = &imu_poses_for_downsampled[head_idx];
                let tail = &imu_poses_for_downsampled[tail_idx];

                let mut dt = point.timestamp as Real - head.offset_time;
                if dt < 0.0 {
                    dt = 0.0;
                }

                let r_i = head
                    .pose
                    .rotation()
                    .group_mul(crate::eqf::SO3::exp(tail.gyr * dt))
                    .matrix();

                let t_ei = head.pose.translation() + head.vel * dt + 0.5 * tail.acc * dt * dt
                    - imu_state_pose_translation;

                let p_imu_frame = imu_state_lidar_to_imu_r
                    * Vector3::new(point.x as Real, point.y as Real, point.z as Real)
                    + imu_state_lidar_to_imu_t;

                let p_compensate = imu_state_lidar_to_imu_r_t
                    * (imu_state_pose_rotation_t * (r_i * p_imu_frame + t_ei)
                        - imu_state_lidar_to_imu_t);

                point.x = p_compensate.x as f32;
                point.y = p_compensate.y as f32;
                point.z = p_compensate.z as f32;
            };

            let started = pelorus_core::Instant::now();
            #[cfg(feature = "rayon")]
            match execution_mode {
                ExecutionMode::Sequential => {
                    cloud.iter_mut().for_each(deskew);
                    if let Some(passthrough) = cloud_passthrough {
                        passthrough.iter_mut().for_each(deskew);
                    }
                }
                ExecutionMode::Rayon => rayon::scope(move |scope| {
                    scope.spawn(move |_| {
                        cloud.par_iter_mut().for_each(deskew);
                    });
                    if let Some(passthrough) = cloud_passthrough {
                        scope.spawn(move |_| {
                            passthrough.par_iter_mut().for_each(deskew);
                        });
                    }
                }),
            }
            #[cfg(not(feature = "rayon"))]
            {
                let _ = execution_mode;
                cloud.iter_mut().for_each(deskew);
                if let Some(passthrough) = cloud_passthrough {
                    passthrough.iter_mut().for_each(deskew);
                }
            }
            return Some(started.elapsed().as_nanos() as Real / point_count.max(1) as Real);
        }
        None
    }

    pub fn predict(
        &self,
        ekf: &mut Eqf,
        acc: [Real; 3],
        gyro: [Real; 3],
        dt: Real,
    ) -> anyhow::Result<crate::ImuEkfPrediction> {
        let inp = crate::eqf::InputIKFom {
            acc: Vector3::new(acc[0], acc[1], acc[2]),
            gyro: Vector3::new(gyro[0], gyro[1], gyro[2]),
        };

        let q = {
            let mut q = faer::Mat::<Real>::zeros(12, 12);
            for i in 0..3 {
                for j in 0..3 {
                    q[(i, j)] = self.ekf_cov_gyr[(i, j)];
                }
            }
            for i in 0..3 {
                for j in 0..3 {
                    q[(3 + i, 3 + j)] = self.ekf_cov_acc[(i, j)];
                }
            }
            for i in 0..3 {
                for j in 0..3 {
                    q[(6 + i, 6 + j)] = self.ekf_cov_gyr_bias[(i, j)];
                }
            }
            for i in 0..3 {
                for j in 0..3 {
                    q[(9 + i, 9 + j)] = self.ekf_cov_acc_bias[(i, j)];
                }
            }

            q
        };

        if !self.ekf_inited {
            anyhow::bail!("EKF not initialized");
        }

        ekf.predict(dt, &q, &inp);

        Ok(crate::ImuEkfPrediction {
            pose: Isometry3::from_parts(
                Translation3::from(ekf.state.pose().translation()),
                *ekf.state.pose().rotation().quaternion(),
            ),
            linear_velocity: ekf.state.vel,
            angular_velocity: self.angvel_last,
            lidar_imu_extrinsic: Isometry3::from_parts(
                Translation3::from(ekf.state.offset_t_l_i),
                *ekf.state.offset_r_l_i.quaternion(),
            ),
            accel_bias: ekf.state.ba,
            gyro_bias: ekf.state.bg,
        })
    }
}

#[cfg(test)]
mod startup_bias_tests {
    use super::*;
    fn initialize(samples: Vec<ImuMsg>) -> Eqf {
        let mut imu = ImuProcessing::default();
        let mut ekf = Eqf::new(9.81, Isometry3::identity());
        imu.initialize(&samples, &mut ekf);
        ekf
    }
    fn samples(gyro: [Real; 3]) -> Vec<ImuMsg> {
        (0..40)
            .map(|i| ImuMsg {
                stamp: Stamp::from_secs(1.0 + i as f64 / 400.0).to_msg(),
                linear_acceleration: [0.0, 0.0, 9.81],
                angular_velocity: gyro,
                ..Default::default()
            })
            .collect()
    }
    #[test]
    fn quiet_start_preserves_bias_estimate() {
        let expected = Vector3::new(0.003, -0.002, 0.001);
        let ekf = initialize(samples([expected.x, expected.y, expected.z]));
        assert!((ekf.state.bg - expected).norm() < 1e-12);
        for i in 21..24 {
            assert_eq!(ekf.cov[(i, i)], COV1);
        }
    }
    #[test]
    fn rotating_start_does_not_become_gyro_bias() {
        let ekf = initialize(samples([0.52, -0.09, -0.17]));
        assert_eq!(ekf.state.bg, Vector3::zeros());
        for i in 21..24 {
            assert_eq!(ekf.cov[(i, i)], MOVING_START_GRAVITY_VARIANCE);
        }
        assert!((ekf.state.grav.norm() - 9.81).abs() < 1e-10);
    }
    #[test]
    fn accelerating_start_does_not_seed_bias() {
        let mut input = samples([0.003, 0.0, 0.0]);
        for (i, m) in input.iter_mut().enumerate() {
            m.linear_acceleration[0] = if i % 2 == 0 { 1.0 } else { -1.0 };
        }
        assert_eq!(initialize(input).state.bg, Vector3::zeros());
    }

    /// The speed after 0.1 s of 1 m/s^2 forwards, from an IMU whose readings
    /// at rest are `scale` times gravity.
    fn speed_gained(gravity: Real, scale: Real) -> Vector3<Real> {
        let mut imu = ImuProcessing::new(
            &ImuParameters::default(),
            gravity,
            &Isometry3::identity(),
            &Isometry3::identity(),
        );
        let mut ekf = Eqf::new(gravity, Isometry3::identity());
        let reading = |time: f64, forwards: Real| ImuMsg {
            stamp: Stamp::from_secs(time).to_msg(),
            linear_acceleration: [forwards * scale, 0.0, gravity * scale],
            ..Default::default()
        };
        let rest: Vec<_> = (0..=40)
            .map(|i| reading(1.0 + i as f64 / 400.0, 0.0))
            .collect();
        imu.initialize(&rest, &mut ekf);
        assert!((ekf.state.grav.norm() - gravity).abs() < crate::tolerance(1e-9));

        // The first reading is halfway up to the full acceleration.
        let moving: Vec<_> = (1..=40)
            .map(|i| reading(1.1 + i as f64 / 400.0, 1.0))
            .collect();
        imu.undistort(
            &mut ekf,
            crate::UndistortScan {
                imu_msgs: &moving,
                odom_msgs: &[],
                last_cloud_end_time: Stamp::from_secs(1.1),
                cloud_begin_time: Stamp::from_secs(1.1),
                cloud_end_time: Stamp::from_secs(1.2),
                cloud: &mut vec![],
                cloud_passthrough: None,
                deskew: false,
            },
            KinematicModel::Full3D,
            1.0,
            ExecutionMode::Sequential,
        );
        ekf.state.vel
    }

    #[test]
    fn accelerations_keep_their_size_under_any_gravity() {
        let expected = Vector3::new(0.1 - 0.5 / 400.0, 0.0, 0.0);
        for gravity in [9.81, 3.71, 1.62] {
            // Readings in m/s^2, and in units of gravity.
            for scale in [1.0, 1.0 / gravity] {
                let speed = speed_gained(gravity, scale);
                assert!(
                    (speed - expected).norm() < crate::tolerance(1e-6),
                    "gravity {gravity}, scale {scale}: {speed}"
                );
            }
        }
    }
}
