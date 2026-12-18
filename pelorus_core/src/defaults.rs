//! The `Default` of every configuration type is its section of `default.rl`.
//! The build script resolves `default.rl` without this file, since it compiles
//! the configuration types itself.

use crate::settings::*;

macro_rules! default_from_rl {
    ($($ty:ty => $($field:ident).+;)+) => {
        $(
            impl Default for $ty {
                fn default() -> Self {
                    LioConfig::defaults().$($field).+
                }
            }
        )+
    };
}

impl Default for LioConfig {
    fn default() -> Self {
        Self::defaults()
    }
}

default_from_rl! {
    SensorDriverConfig => sensor_drivers;
    LidarDriverConfig => sensor_drivers.lidar;
    LidarDriverType => sensor_drivers.lidar.driver_type;
    VelodyneConfig => sensor_drivers.lidar.velodyne;
    RobosenseConfig => sensor_drivers.lidar.robosense;
    ImuDriverConfig => sensor_drivers.imu;
    ImuDriverType => sensor_drivers.imu.driver_type;
    XsensConfig => sensor_drivers.imu.xsens;
    OusterConfig => sensor_drivers.ouster;
    ImuParameters => imu_params;
    StandstillParameters => imu_params.standstill;
    PlanarLeveling => imu_params.planar_leveling;
    MapUpdate => map_update;
    DistributionUpdate => map_update.rule;
    SyncParameters => sync_params;
    ImuConfigParameter => sync_params.imu;
    ImuCalibrationParameters => sync_params.imu.calibration;
    MadgwickSetting => sync_params.imu.madgwick_setting;
    DownsampleParameters => sync_params.downsample;
    PreprocessingBackend => sync_params.preprocessing_backend;
    PassthroughFilterParameters => sync_params.passthrough_filter;
    LidarVendor => sync_params.lidar_vendor;
    ExecutionPolicy => sync_params.parallelism_execution_policy;
    SyncNodeParameters => sync_node_params;
    OdometryRate => odometry_rate;
    Pipelining => pipelining;
    RerunConfig => rerun;
    RerunMapConfig => rerun.map;
    McapConfig => mcap;
    ExportConfig => export;
    OfflineConfig => offline;
    IntensityParameters => intensity;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_the_sections_of_default_rl() {
        let config = LioConfig::defaults();
        assert_eq!(ImuParameters::default().cov_gyr, config.imu_params.cov_gyr);
        assert_eq!(OusterConfig::default(), config.sensor_drivers.ouster);
        assert_eq!(
            SyncParameters::default().parallelism_decision_samples_per_mode,
            config.sync_params.parallelism_decision_samples_per_mode
        );
    }
}
