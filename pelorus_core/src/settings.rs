//! The configuration types of Pelorus.
//!
//! The build script resolves `default.rl` into these types as well, so they
//! refer to the crate only through `crate::Real` and the items of this file.

use alloc::string::String;
use alloc::vec::Vec;
use nalgebra::{Isometry3, Matrix3, Point2, Vector2, Vector3};
use serde::{Deserialize, Serialize};

use crate::Real;

/// How parallel work runs. See `adaptive_execution`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ExecutionPolicy {
    #[default]
    Auto,
    SingleCore,
    Rayon,
}

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    Default,
    serde::Serialize,
    serde::Deserialize,
)]
pub enum MadgwickSetting {
    CreateOrientationOnly,
    FilterAccelerationOnly,
    #[default]
    FilterAccelerationAndCreateOrientation,
    Disable,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, Copy)]
pub enum LidarVendor {
    Velodyne,
    Livox,
    LivoxMid360,
    #[default]
    Ouster,
    /// microseconds?
    Robosense,
    Hesai,
    Blickfeld,
    SickMultiscan,
    NoTimestamp,
}

// const MAX_INI_COUNT: usize = 100; # unused, using time instead
pub const COV_IMU_RAW_DEFAULT: Real = 0.001;
pub const COV_IMU_BIAS_DEFAULT: Real = 0.0001;

#[derive(Clone, Debug, Copy, Serialize, Deserialize)]
pub struct ImuParameters {
    pub cov_acc: Vector3<Real>,
    pub cov_gyr: Vector3<Real>,
    pub cov_gyr_bias: Vector3<Real>,
    pub cov_acc_bias: Vector3<Real>,
    pub initial_translation_lidar_to_imu: Vector3<Real>,
    pub initial_rotation_lidar_to_imu: Matrix3<Real>,
    pub kinematic_constraint_std: Real,
    pub kinematic_model: KinematicModel,
    pub wheel_odom_cov_override: Option<Real>,
    /// With a 2D scanner, whether the IMU is leveled with the gravity it
    /// measured during the startup window.
    #[serde(default)]
    pub planar_leveling: PlanarLeveling,
    /// Refine the configured lidar-to-IMU extrinsic during filtering.
    pub estimate_extrinsic_online: bool,
    /// Ignore the IMU and propagate at a constant twist instead.
    pub lidar_only: bool,
    /// Zero-velocity updates while the platform stands still.
    #[serde(default)]
    pub standstill: StandstillParameters,
}

/// When the platform counts as standing still, and what follows from it: a
/// zero-velocity update of the filter and scans that coast on it.
#[derive(Clone, Debug, Copy, Serialize, Deserialize, Default)]
pub struct StandstillParameters {
    pub enabled: bool,
    /// Length of the IMU window the detector judges, in seconds.
    pub window: Real,
    /// Largest RMS of the bias-corrected angular rate in the window, in rad/s.
    pub gyro_threshold: Real,
    /// Largest RMS of the acceleration about its window mean, in m/s^2.
    pub accel_threshold: Real,
    /// Largest change of the window-mean acceleration since the standstill
    /// began, in m/s^2.
    pub accel_change: Real,
    /// Highest speed a registered scan may measure for a standstill to begin,
    /// in m/s.
    pub start_speed: Real,
    /// Standard deviation of the zero-velocity measurement, in m/s.
    pub velocity_std: Real,
    /// Longest time without a registered scan while standing still, in
    /// seconds.
    pub lidar_interval: Real,
}

impl Default for ImuParameters {
    fn default() -> Self {
        Self {
            cov_acc: Vector3::new(
                COV_IMU_RAW_DEFAULT,
                COV_IMU_RAW_DEFAULT,
                COV_IMU_RAW_DEFAULT,
            ),
            cov_gyr: Vector3::new(
                COV_IMU_RAW_DEFAULT,
                COV_IMU_RAW_DEFAULT,
                COV_IMU_RAW_DEFAULT,
            ),
            cov_gyr_bias: Vector3::new(
                COV_IMU_BIAS_DEFAULT,
                COV_IMU_BIAS_DEFAULT,
                COV_IMU_BIAS_DEFAULT,
            ),
            cov_acc_bias: Vector3::new(
                COV_IMU_BIAS_DEFAULT,
                COV_IMU_BIAS_DEFAULT,
                COV_IMU_BIAS_DEFAULT,
            ),
            initial_translation_lidar_to_imu: Vector3::default(),
            initial_rotation_lidar_to_imu: Matrix3::identity(),
            estimate_extrinsic_online: false,
            lidar_only: false,
            kinematic_constraint_std: 0.1,
            kinematic_model: KinematicModel::Differential,
            wheel_odom_cov_override: None,
            planar_leveling: PlanarLeveling::Start,
            standstill: StandstillParameters::default(),
        }
    }
}

/// How a 2D scanner's IMU is leveled, so that the tilt it is mounted with
/// does not leak gravity into the motion.
#[derive(Clone, Debug, Default, PartialEq, Eq, Copy, Serialize, Deserialize)]
pub enum PlanarLeveling {
    /// With the gravity measured during the startup window, taken as level.
    #[default]
    Start,
    /// Not at all. The configured lidar-to-IMU rotation alone tilts the IMU.
    Disable,
}

#[derive(Clone, Debug, PartialEq, Copy, Serialize, Deserialize)]
pub enum KinematicModel {
    /// No kinematic constraints are applied (full 3D motion)
    Full3D,
    /// 2D constraints for a differential drive (on-plane, no side-slip)
    Differential,
    /// 2D holonomic motion (can move in any direction on-plane)
    Holonomic2D,
    /// Ackermann steering model (car-like)
    Ackermann { imu_to_rear_axle: Vector3<Real> },
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SyncParameters {
    #[serde(default)]
    pub lidar_scan_stride: usize,
    #[serde(default)]
    pub lidar_scan_warmup: usize,
    pub imu: ImuConfigParameter,
    pub downsample: DownsampleParameters,
    pub passthrough_filter: PassthroughFilterParameters,
    pub lidar_vendor: LidarVendor,
    pub imu_lidar_tf_override: bool,
    pub global_zero_frame: String,
    pub map_frame: String,
    pub initial_scan_accumulate: usize,
    pub wheel_odom_cov: Option<Real>,
    pub wheel_imu_tf_override: bool,
    pub wheel_to_imu_rotation: nalgebra::Matrix3<Real>,
    pub warning_debounce: Real,
    pub lidar_as_sync: bool,
    pub parallelism_decision_threshold_stddevs: Real,
    pub parallelism_decision_samples_per_mode: usize,
    pub parallelism_execution_policy: ExecutionPolicy,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ImuCalibrationParameters {
    pub imu_intrinsics_calib_file_path: Option<String>,
    pub imu_calibrate_gyros: bool,
    pub gyro_calibration_samples: usize,
    /// Seconds the IMU clock runs ahead of the lidar clock. Subtracted from
    /// every IMU timestamp to put both sensors on one clock.
    pub time_offset: Real,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UndistortParameters {
    pub lidar_to_imu: Isometry3<Real>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DownsampleParameters {
    pub voxel_size: f32,
    pub bypass_output_downsample: bool,
    pub point_skip: usize,
    pub backend: PreprocessingBackend,
}

#[derive(Debug, Clone, PartialEq, Eq, Copy, Serialize, Deserialize, Default)]
pub enum PreprocessingBackend {
    Cpu,
    #[default]
    Backend,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ImuConfigParameter {
    pub gravity: Real,
    pub imu_lidar_tf_override: bool,
    pub madgwick_setting: MadgwickSetting,
    pub calibration: ImuCalibrationParameters,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PassthroughFilterParameters {
    pub min: Vector3<f32>,
    pub max: Vector3<f32>,
    pub invert_bounding_box: bool,
    pub min_dist: f32,
    pub max_dist: f32,
    pub invert_distance: bool,
    pub filter_frame_transform: Isometry3<f32>,
    pub fov_right: f32,
    pub fov_left: f32,
    pub forward: Vector2<f32>,
    pub enable_horizontal_fov: bool,
    pub polygon: Option<Vec<Point2<f32>>>,
    pub invert_polygon: bool,
    pub invert_fov: bool,
    pub min_intensity: f32,
    pub max_intensity: f32,
    pub invert_intensity: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SyncNodeParameters {
    pub wheel_src_topic: String,
    pub cloud_src_topic: String,
    pub imu_src_topic: String,
    pub logger_prefix: String,
    pub imu_filtered_topic: String,
    pub imu_predictor_init_time_sec: Real,
    pub cloud_qos: Qos,
    pub cloud_subscriber_mode: PointCloudMode,
    pub wheel_qos: Qos,
    pub imu_qos: Qos,
    pub imu_filtered_qos: Qos,
    pub synchronous_mode: bool,
}

#[derive(Serialize, Deserialize, Copy, Clone, Debug, Default)]
pub enum Reliability {
    Reliable,
    #[default]
    BestEffort,
}

#[derive(Serialize, Deserialize, Copy, Clone, Debug, Default)]
pub enum Qos {
    Sensor(Reliability),
    #[default]
    SystemDefault,
}

/// Point-cloud message type used by the `mt_pubsub` backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum PointCloudMode {
    Compressed,
    #[default]
    PointCloud2,
    /// A 2D sensor_msgs/LaserScan, turned into a planar cloud. Input only.
    LaserScan,
}

/// Controls which estimator updates are published as odometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum OdometryRate {
    /// Publish only lidar-corrected states (legacy behavior).
    #[default]
    Lidar,
    /// Publish live IMU predictions and lidar-corrected states.
    ImuAndLidar,
}

/// Runtime settings for the optional Rerun visualization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerunConfig {
    pub enabled: bool,
    pub server_addr: String,
    pub map: RerunMapConfig,
}

impl Default for RerunConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            server_addr: String::from("127.0.0.1:9876"),
            map: RerunMapConfig::default(),
        }
    }
}

/// Settings for the MCAP/ROS 2 bag output, not the live pub/sub topics.
/// Overridable per-run with `-o output.mcap.file=./run.mcap` etc.
///
/// `file` and `rosbag_dir` are mutually exclusive: `file` writes a bare MCAP
/// file, `rosbag_dir` writes a ROS 2 bag directory (with its own
/// `metadata.yaml`, always at `<rosbag_dir>/metadata.yaml`). `rosbag_metadata`
/// only applies to `file` mode, for the rarer case of wanting a ROS 2
/// `metadata.yaml` written alongside a bare MCAP file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McapConfig {
    pub cloud_topic: String,
    pub odom_topic: String,
    pub path_topic: String,
    pub tf_topic: String,
    pub file: Option<String>,
    pub rosbag_dir: Option<String>,
    pub rosbag_metadata: Option<String>,
}

/// Files Pelorus writes while it runs. `None` writes nothing; an empty path
/// is named after the current time.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ExportConfig {
    pub trajectory: Option<String>,
    pub latency: Option<String>,
    pub processing_time: Option<String>,
}

/// How `pelorus offline` runs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OfflineConfig {
    /// Stay up after the bag is processed, until Ctrl-C.
    pub keep_open: bool,
    /// Let Minot and Pelorus pub/sub use non-local networking.
    pub open_router: bool,
    /// Keep a streamed dataset's blocks and promote it locally.
    pub cache_stream: bool,
}

impl Default for OfflineConfig {
    fn default() -> Self {
        Self {
            keep_open: false,
            open_router: false,
            cache_stream: true,
        }
    }
}

impl Default for McapConfig {
    fn default() -> Self {
        Self {
            cloud_topic: String::from("/registered"),
            odom_topic: String::from("/odom"),
            path_topic: String::from("/path"),
            tf_topic: String::from("/tf"),
            file: None,
            rosbag_dir: None,
            rosbag_metadata: None,
        }
    }
}

/// Settings for the periodic map snapshot sent to Rerun.
/// Renders one ellipsoid per voxel, colored by its relevance score.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerunMapConfig {
    pub enabled: bool,
    pub publish_interval_sec: f64,
    pub visual_scale: f32,
}

impl Default for RerunMapConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            publish_interval_sec: 1.0,
            visual_scale: 3.0,
        }
    }
}

/// How Pelorus spreads its work over threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Pipelining {
    /// Input, preprocessing, synchronization and registration run on their own
    /// threads, so consecutive scans overlap.
    #[default]
    Pipelined,
    /// One thread receives the input in arrival order and processes each scan
    /// before it takes the next message.
    Sequential,
}

/// Top-level configuration used by both the binary and the FFI layer.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LioConfig {
    pub sensor_drivers: SensorDriverConfig,
    pub show_tui: bool,
    pub debug_fps: u32,
    pub registered_cloud_qos: Qos,
    pub cloud_publisher_mode: PointCloudMode,
    pub odom_qos: Qos,
    pub odometry_rate: OdometryRate,
    pub imu_odom_qos: Qos,
    pub imu_path_qos: Qos,
    pub path_qos: Qos,
    pub map_resolution: Real,
    pub map_capacity: usize,
    /// Experimental CPU map with geometry-selected support at four resolutions.
    #[serde(default)]
    pub map_multiresolution: bool,
    /// The lidar is a 2D scanner (lidar.subscriber_mode = LaserScan). The map
    /// fits lines in its scan plane and the filter estimates the pose in it.
    #[serde(default)]
    pub lidar_planar: bool,
    pub imu_params: ImuParameters,
    pub lidar_odom_cov: Real,
    pub sync_params: SyncParameters,
    pub sync_node_params: SyncNodeParameters,
    pub neighbor_max_range: Real,
    pub ekf_max_iterations: usize,
    /// Filter iterations per scan that search correspondences. The later
    /// iterations reuse the matches of the last search.
    pub correspondence_searches: usize,
    pub dist_update_sensitivity: f32,
    pub rerun: RerunConfig,
    pub mcap: McapConfig,
    pub export: ExportConfig,
    pub offline: OfflineConfig,
    pub base_link_frame: Option<String>,
    pub base_to_lidar: Isometry3<Real>,
    pub base_to_lidar_tf_override: bool,
    pub cpu_only: bool,
    pub num_threads: usize,
    pub pipelining: Pipelining,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct SensorDriverConfig {
    pub lidar: LidarDriverConfig,
    pub imu: ImuDriverConfig,
    pub ouster: OusterConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum LidarDriverType {
    #[default]
    Disabled,
    Velodyne,
    Ouster,
    Robosense,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ImuDriverType {
    #[default]
    Disabled,
    Xsens,
    Ouster,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum VelodyneModel {
    Vlp16,
    Vlp32c,
    PuckLite,
    PuckHiRes,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum VelodyneTimestampMode {
    Sensor,
    Host,
}
/// RoboSense solid-state models. All share the M-series MSOP framing and differ
/// only in packet length and per-point layout.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum RobosenseModel {
    M1,
    M2,
    E1,
    Mx,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum RobosenseTimestampMode {
    Sensor,
    Host,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum XsensTimestampMode {
    Utc,
    Host,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum OusterTimestampMode {
    Ptp,
    Host,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum CoordinateSystem {
    Enu,
    Ned,
    Nwu,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct LidarDriverConfig {
    pub driver_type: LidarDriverType,
    pub velodyne: VelodyneConfig,
    pub robosense: RobosenseConfig,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct ImuDriverConfig {
    pub driver_type: ImuDriverType,
    pub xsens: XsensConfig,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VelodyneConfig {
    pub model: VelodyneModel,
    pub bind_address: String,
    pub data_port: u16,
    pub position_port: u16,
    pub device_ip: Option<String>,
    pub frame_id: String,
    pub cut_angle_rad: f64,
    pub timestamp_mode: VelodyneTimestampMode,
    pub allow_host_hour_anchor: bool,
    pub max_host_skew_secs: f64,
    pub startup_timeout_secs: f64,
}
impl Default for VelodyneConfig {
    fn default() -> Self {
        Self {
            model: VelodyneModel::Vlp32c,
            bind_address: "0.0.0.0".into(),
            data_port: 2368,
            position_port: 8308,
            device_ip: None,
            frame_id: "velodyne".into(),
            cut_angle_rad: 0.0,
            timestamp_mode: VelodyneTimestampMode::Sensor,
            allow_host_hour_anchor: true,
            max_host_skew_secs: 0.020,
            startup_timeout_secs: 15.0,
        }
    }
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct XsensConfig {
    pub port: String,
    pub baudrate: u32,
    pub frame_id: String,
    pub output_rate: u32,
    pub coordinate_system: CoordinateSystem,
    pub configure_device: bool,
    pub timestamp_mode: XsensTimestampMode,
    pub max_host_skew_secs: f64,
    pub startup_timeout_secs: f64,
}
impl Default for XsensConfig {
    fn default() -> Self {
        Self {
            port: "/dev/ttyUSB0".into(),
            baudrate: 115200,
            frame_id: "imu".into(),
            output_rate: 400,
            coordinate_system: CoordinateSystem::Enu,
            configure_device: true,
            timestamp_mode: XsensTimestampMode::Utc,
            max_host_skew_secs: 0.020,
            startup_timeout_secs: 15.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RobosenseConfig {
    pub model: RobosenseModel,
    pub bind_address: String,
    pub msop_port: u16,
    pub difop_port: u16,
    pub device_ip: Option<String>,
    pub frame_id: String,
    pub timestamp_mode: RobosenseTimestampMode,
    pub max_host_skew_secs: f64,
    pub startup_timeout_secs: f64,
}
impl Default for RobosenseConfig {
    fn default() -> Self {
        Self {
            model: RobosenseModel::M1,
            bind_address: "0.0.0.0".into(),
            msop_port: 6699,
            difop_port: 7788,
            device_ip: None,
            frame_id: "rslidar".into(),
            timestamp_mode: RobosenseTimestampMode::Sensor,
            max_host_skew_secs: 0.020,
            startup_timeout_secs: 15.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OusterConfig {
    pub hostname: String,
    pub metadata_path: Option<String>,
    pub bind_address: String,
    pub lidar_port: u16,
    pub imu_port: u16,
    pub device_ip: Option<String>,
    pub lidar_frame_id: String,
    pub imu_frame_id: String,
    pub timestamp_mode: OusterTimestampMode,
    pub max_host_skew_secs: f64,
    pub startup_timeout_secs: f64,
}
impl Default for OusterConfig {
    fn default() -> Self {
        Self {
            hostname: "os.local".into(),
            metadata_path: None,
            bind_address: "0.0.0.0".into(),
            lidar_port: 7502,
            imu_port: 7503,
            device_ip: None,
            lidar_frame_id: "os_sensor".into(),
            imu_frame_id: "os_imu".into(),
            timestamp_mode: OusterTimestampMode::Ptp,
            max_host_skew_secs: 0.020,
            startup_timeout_secs: 15.0,
        }
    }
}
