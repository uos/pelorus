#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

use alloc::{string::String, vec::Vec};
use bytemuck::{Pod, Zeroable};
use either::Either;
// Float maths through libm without std. With std the inherent methods take precedence.
#[allow(unused_imports)]
use nalgebra::ComplexField;
use nalgebra::{Isometry3, Point3, Vector3};
use ros_pointcloud2::prelude::*;
use serde::{Deserialize, Serialize};

pub mod adaptive_execution;
pub mod clock;
#[cfg(feature = "std")]
pub mod config;
mod defaults;
pub mod lie;
pub mod math;
pub mod settings;
pub mod sync;
pub mod timing;

pub mod log_debouncer;

pub use clock::Instant;
pub use lie::{SE3, SO3};
pub use settings::*;

/// Scalar type of the odometry: the configuration, the messages, the filter,
/// the registration and the public API. The `f32` feature makes it `f32` for
/// cores with a single-precision FPU.
#[cfg(not(feature = "f32"))]
pub type Real = f64;
/// Scalar type of the odometry: the configuration, the messages, the filter,
/// the registration and the public API. The `f32` feature makes it `f32` for
/// cores with a single-precision FPU.
#[cfg(feature = "f32")]
pub type Real = f32;

/// Whether [`Real`] is `f32`, for tolerances that depend on its precision.
pub const REAL_IS_F32: bool = cfg!(feature = "f32");

/// Step of the central differences in [`Real`]. It balances truncation
/// against rounding, which an `f32` reaches at a much larger step.
#[cfg(not(feature = "f32"))]
pub const CENTRAL_DIFFERENCE_STEP: Real = 1e-6;
/// Step of the central differences in [`Real`]. It balances truncation
/// against rounding, which an `f32` reaches at a much larger step.
#[cfg(feature = "f32")]
pub const CENTRAL_DIFFERENCE_STEP: Real = 5e-3;

/// `x`, an `f32` or an `f64`, as [`Real`].
#[inline]
pub fn real<T: ToReal>(x: T) -> Real {
    x.to_real()
}

/// `secs` seconds as a [`Duration`](core::time::Duration).
#[inline]
pub fn duration_from_secs(secs: Real) -> core::time::Duration {
    #[cfg(feature = "f32")]
    {
        core::time::Duration::from_secs_f32(secs)
    }
    #[cfg(not(feature = "f32"))]
    {
        core::time::Duration::from_secs_f64(secs)
    }
}

/// The floats [`real`] takes.
pub trait ToReal: Copy {
    fn to_real(self) -> Real;
}

impl ToReal for f32 {
    #[inline]
    fn to_real(self) -> Real {
        nalgebra::convert(self)
    }
}

impl ToReal for f64 {
    #[inline]
    fn to_real(self) -> Real {
        nalgebra::convert(self)
    }
}

/// `x` as `f64`.
#[inline]
pub fn double(x: Real) -> f64 {
    nalgebra::convert(x)
}

/// `x` as `f32`.
#[inline]
pub fn single(x: Real) -> f32 {
    nalgebra::convert(x)
}

/// The reference default configuration, in Ratslang.
pub const DEFAULT_CONFIG_STR: &str = include_str!("../default.rl");

#[derive(Debug, Clone, Default, PointConvertible, Copy)]
#[repr(C)]
pub struct RobosensePoint {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub intensity: f32,
    pub timestamp: f64,
}

impl PointXYZITimestamp<5> for RobosensePoint {
    fn intensity(&self) -> f32 {
        self.intensity / 255.0
    }

    fn timestamp(&self) -> PointTime {
        PointTime::EpochSecs(self.timestamp)
    }

    fn xyz(&self) -> nalgebra::Point3<f32> {
        nalgebra::Point3::new(self.x, self.y, self.z)
    }
}

#[derive(Debug, Clone, Default, PointConvertible, Copy)]
#[repr(C)]
pub struct RobosensePointNoIntensity {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub timestamp: f64,
}

impl PointXYZITimestamp<4> for RobosensePointNoIntensity {
    fn intensity(&self) -> f32 {
        0.0
    }

    fn timestamp(&self) -> PointTime {
        PointTime::EpochSecs(self.timestamp)
    }

    fn xyz(&self) -> nalgebra::Point3<f32> {
        nalgebra::Point3::new(self.x, self.y, self.z)
    }
}

#[derive(Debug, Clone, Default, PointConvertible, Copy)]
#[repr(C)]
pub struct VelodynePoint {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub intensity: f32,
    pub time: f32,
}

impl PointXYZITimestamp<5> for VelodynePoint {
    fn intensity(&self) -> f32 {
        self.intensity / 255.0
    }

    fn timestamp(&self) -> PointTime {
        PointTime::Offset(self.time)
    }

    fn xyz(&self) -> nalgebra::Point3<f32> {
        nalgebra::Point3::new(self.x, self.y, self.z)
    }
}

#[derive(Debug, Clone, Default, PointConvertible, Copy)]
#[repr(C)]
pub struct VelodynePointNoIntensity {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub time: f32,
}

impl PointXYZITimestamp<4> for VelodynePointNoIntensity {
    fn intensity(&self) -> f32 {
        1.0
    }

    fn timestamp(&self) -> PointTime {
        PointTime::Offset(self.time)
    }

    fn xyz(&self) -> nalgebra::Point3<f32> {
        nalgebra::Point3::new(self.x, self.y, self.z)
    }
}

#[derive(Debug, Clone, Default, PointConvertible, Copy)]
#[repr(C)]
pub struct LivoxPoint {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub t: u32,
    pub intensity: u32,
}

impl PointXYZITimestamp<5> for LivoxPoint {
    fn intensity(&self) -> f32 {
        self.intensity as f32 / 255.0
    }

    fn timestamp(&self) -> PointTime {
        PointTime::Offset(single(self.t as Real * 1e-9))
    }

    fn xyz(&self) -> nalgebra::Point3<f32> {
        nalgebra::Point3::new(self.x, self.y, self.z)
    }
}

#[derive(Debug, Clone, Default, PointConvertible, Copy)]
#[repr(C)]
pub struct LivoxPointNoIntensity {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub t: u32,
}

impl PointXYZITimestamp<4> for LivoxPointNoIntensity {
    fn intensity(&self) -> f32 {
        1.0
    }

    fn timestamp(&self) -> PointTime {
        PointTime::Offset(single(self.t as Real * 1e-9))
    }

    fn xyz(&self) -> nalgebra::Point3<f32> {
        nalgebra::Point3::new(self.x, self.y, self.z)
    }
}

#[derive(Debug, Clone, Default, PointConvertible, Copy)]
#[repr(C)]
pub struct LivoxPointOffsetTime {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    #[ros(remap("offset_time"))]
    pub t: u32,
    pub intensity: u32,
}

impl PointXYZITimestamp<5> for LivoxPointOffsetTime {
    fn intensity(&self) -> f32 {
        self.intensity as f32 / 255.0
    }

    fn timestamp(&self) -> PointTime {
        PointTime::Offset(single(self.t as Real * 1e-9))
    }

    fn xyz(&self) -> nalgebra::Point3<f32> {
        nalgebra::Point3::new(self.x, self.y, self.z)
    }
}

#[derive(Debug, Clone, Default, PointConvertible, Copy)]
#[repr(C)]
pub struct LivoxPointOffsetTimeNoIntensity {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    #[ros(remap("offset_time"))]
    pub t: u32,
}

impl PointXYZITimestamp<4> for LivoxPointOffsetTimeNoIntensity {
    fn intensity(&self) -> f32 {
        1.0
    }

    fn timestamp(&self) -> PointTime {
        PointTime::Offset(single(self.t as Real * 1e-9))
    }

    fn xyz(&self) -> nalgebra::Point3<f32> {
        nalgebra::Point3::new(self.x, self.y, self.z)
    }
}

#[derive(Debug, Clone, Default, PointConvertible, Copy)]
#[repr(C)]
pub struct LivoxMid360Point {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub intensity: f32,
    pub timestamp: f64,
}

impl PointXYZITimestamp<5> for LivoxMid360Point {
    fn intensity(&self) -> f32 {
        self.intensity / 255.0
    }

    fn timestamp(&self) -> PointTime {
        PointTime::EpochNanos(self.timestamp)
    }

    fn xyz(&self) -> nalgebra::Point3<f32> {
        nalgebra::Point3::new(self.x, self.y, self.z)
    }
}

#[derive(Debug, Clone, Default, PointConvertible, Copy)]
#[repr(C)]
pub struct LivoxMid360PointNoIntensity {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub timestamp: f64,
}

impl PointXYZITimestamp<4> for LivoxMid360PointNoIntensity {
    fn intensity(&self) -> f32 {
        1.0
    }

    fn timestamp(&self) -> PointTime {
        PointTime::EpochNanos(self.timestamp)
    }

    fn xyz(&self) -> nalgebra::Point3<f32> {
        nalgebra::Point3::new(self.x, self.y, self.z)
    }
}

#[derive(Debug, Clone, Default, PointConvertible, Copy)]
#[repr(C)]
pub struct HesaiPoint {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub intensity: f32,
    pub timestamp: f64,
}

impl PointXYZITimestamp<5> for HesaiPoint {
    fn intensity(&self) -> f32 {
        self.intensity / 255.0
    }

    fn timestamp(&self) -> PointTime {
        PointTime::EpochSecs(self.timestamp)
    }

    fn xyz(&self) -> nalgebra::Point3<f32> {
        nalgebra::Point3::new(self.x, self.y, self.z)
    }
}

#[derive(Debug, Clone, Default, PointConvertible, Copy)]
#[repr(C)]
pub struct HesaiPointNoIntensity {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub timestamp: f64,
}

impl PointXYZITimestamp<4> for HesaiPointNoIntensity {
    fn intensity(&self) -> f32 {
        1.0
    }

    fn timestamp(&self) -> PointTime {
        PointTime::EpochSecs(self.timestamp)
    }

    fn xyz(&self) -> nalgebra::Point3<f32> {
        nalgebra::Point3::new(self.x, self.y, self.z)
    }
}

#[derive(Debug, Clone, Default, PointConvertible, Copy)]
#[repr(C)]
pub struct SickMultiScanPoint {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub i: f32,
    pub ts: f32, // time offset in seconds relative to the header timestamp (4 byte, float32)
}

impl PointXYZITimestamp<5> for SickMultiScanPoint {
    fn intensity(&self) -> f32 {
        self.i / 65535.0
    }

    fn timestamp(&self) -> PointTime {
        PointTime::Offset(self.ts)
    }

    fn xyz(&self) -> nalgebra::Point3<f32> {
        nalgebra::Point3::new(self.x, self.y, self.z)
    }
}

#[derive(Debug, Clone, Default, PointConvertible, Copy)]
#[repr(C)]
pub struct SickMultiScanPointNoIntensity {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub ts: f32, // time offset in seconds relative to the header timestamp (4 byte, float32)
}

impl PointXYZITimestamp<4> for SickMultiScanPointNoIntensity {
    fn intensity(&self) -> f32 {
        1.0
    }

    fn timestamp(&self) -> PointTime {
        PointTime::Offset(self.ts)
    }

    fn xyz(&self) -> nalgebra::Point3<f32> {
        nalgebra::Point3::new(self.x, self.y, self.z)
    }
}

#[derive(Debug, Clone, Default, PointConvertible, Copy)]
#[repr(C)]
pub struct BlickfeldPoint {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub intensity: u32,
    pub point_time_offset: u32,
}

impl PointXYZITimestamp<5> for BlickfeldPoint {
    fn intensity(&self) -> f32 {
        self.intensity as f32 / 255.0
    }

    fn timestamp(&self) -> PointTime {
        PointTime::Offset(single(self.point_time_offset as Real * 1e-9))
    }

    fn xyz(&self) -> nalgebra::Point3<f32> {
        nalgebra::Point3::new(self.x, self.y, self.z)
    }
}

#[derive(Debug, Clone, Default, PointConvertible, Copy)]
#[repr(C)]
pub struct BlickfeldPointNoIntensity {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub point_time_offset: u32,
}

impl PointXYZITimestamp<4> for BlickfeldPointNoIntensity {
    fn intensity(&self) -> f32 {
        1.0
    }

    fn timestamp(&self) -> PointTime {
        PointTime::Offset(single(self.point_time_offset as Real * 1e-9))
    }

    fn xyz(&self) -> nalgebra::Point3<f32> {
        nalgebra::Point3::new(self.x, self.y, self.z)
    }
}

#[derive(Debug, Clone, Default, PointConvertible, Copy)]
#[repr(C)]
pub struct OusterPoint {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub intensity: f32,
    pub t: u32,
}

impl PointXYZITimestamp<5> for OusterPoint {
    fn intensity(&self) -> f32 {
        self.intensity / 255.0
    }

    fn timestamp(&self) -> PointTime {
        PointTime::Offset(single(self.t as Real * 1e-9))
    }

    fn xyz(&self) -> nalgebra::Point3<f32> {
        nalgebra::Point3::new(self.x, self.y, self.z)
    }
}

/// The fields of a sensor_msgs/LaserScan that its points follow from, borrowed
/// from whichever message type the scan arrives in.
pub struct LaserScanView<'a> {
    pub angle_min: f32,
    pub angle_increment: f32,
    pub time_increment: f32,
    pub scan_time: f32,
    pub range_min: f32,
    pub range_max: f32,
    pub ranges: &'a [f32],
    pub intensities: &'a [f32],
}

/// Seconds from one beam to the next in the array. Negative when the array
/// runs backwards in time. Drivers that leave `time_increment` at zero still
/// report the revolution time, which the angle step divides.
fn laser_scan_beam_time(scan: &LaserScanView) -> f64 {
    let increment = f64::from(scan.time_increment);
    if increment != 0.0 || scan.scan_time <= 0.0 {
        return increment;
    }
    f64::from(scan.scan_time) * f64::from(scan.angle_increment).abs() / core::f64::consts::TAU
}

/// Seconds from the header stamp to the earliest beam. The stamp marks
/// `ranges[0]` and beam `i` follows `i * time_increment` later, so with a
/// negative `time_increment` the earliest beam is the last one, before the stamp.
pub fn laser_scan_start(scan: &LaserScanView) -> f64 {
    let beam_time = laser_scan_beam_time(scan);
    if beam_time < 0.0 {
        beam_time * scan.ranges.len().saturating_sub(1) as f64
    } else {
        0.0
    }
}

/// A `(sec, nanosec)` stamp moved by `seconds`.
pub fn shift_stamp(sec: i32, nanosec: u32, seconds: f64) -> (i32, u32) {
    let nanos =
        i64::from(sec) * 1_000_000_000 + i64::from(nanosec) + (seconds * 1e9).round() as i64;
    (
        nanos.div_euclid(1_000_000_000) as i32,
        nanos.rem_euclid(1_000_000_000) as u32,
    )
}

/// The points of a 2D laser scan, in Ouster layout: `t` is the time in
/// nanoseconds since the earliest beam, which [`laser_scan_start`] places
/// relative to the header stamp. The scan is deskewed like any other. Beams
/// without a valid return are left out.
pub fn laser_scan_points(scan: &LaserScanView) -> Vec<OusterPoint> {
    let beam_time = laser_scan_beam_time(scan);
    let start = laser_scan_start(scan);
    scan.ranges
        .iter()
        .enumerate()
        .filter(|(_, range)| {
            range.is_finite() && **range >= scan.range_min && **range <= scan.range_max
        })
        .map(|(beam, &range)| {
            let angle = scan.angle_min + beam as f32 * scan.angle_increment;
            let (sin, cos) = angle.sin_cos();
            OusterPoint {
                x: range * cos,
                y: range * sin,
                z: 0.0,
                intensity: scan.intensities.get(beam).copied().unwrap_or(0.0),
                t: ((beam as f64 * beam_time - start) * 1e9).round() as u32,
            }
        })
        .collect()
}

#[derive(Debug, Clone, Default, PointConvertible, Copy)]
#[repr(C)]
pub struct OusterPointNoIntensity {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub t: u32,
}

impl PointXYZITimestamp<4> for OusterPointNoIntensity {
    fn intensity(&self) -> f32 {
        1.0
    }

    fn timestamp(&self) -> PointTime {
        PointTime::Offset(single(self.t as Real * 1e-9))
    }

    fn xyz(&self) -> nalgebra::Point3<f32> {
        nalgebra::Point3::new(self.x, self.y, self.z)
    }
}

#[derive(Debug, Clone, Default, PointConvertible, Copy)]
#[repr(C)]
pub struct PointXYZI {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub intensity: f32,
}

impl PointXYZIntensity<4> for PointXYZI {
    fn intensity(&self) -> f32 {
        self.intensity / 255.0
    }

    fn xyz(&self) -> nalgebra::Point3<f32> {
        nalgebra::Point3::new(self.x, self.y, self.z)
    }
}

#[derive(Debug, Clone, Default, PointConvertible, Copy)]
#[repr(C)]
pub struct PointXYZ {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl PointXYZIntensity<3> for PointXYZ {
    fn intensity(&self) -> f32 {
        1.0
    }

    fn xyz(&self) -> nalgebra::Point3<f32> {
        nalgebra::Point3::new(self.x, self.y, self.z)
    }
}

#[cfg(feature = "r2r")]
impl From<Qos> for r2r::QosProfile {
    fn from(value: Qos) -> Self {
        match value {
            Qos::Sensor(reliability) => r2r::QosProfile::parameters()
                .durability(r2r::qos::DurabilityPolicy::Volatile)
                .deadline(std::time::Duration::MAX)
                .reliability(match reliability {
                    Reliability::Reliable => r2r::qos::ReliabilityPolicy::Reliable,
                    Reliability::BestEffort => r2r::qos::ReliabilityPolicy::BestEffort,
                })
                .history(r2r::qos::HistoryPolicy::KeepLast)
                .keep_last(5)
                .lifespan(std::time::Duration::MAX),
            _ => r2r::QosProfile::parameters()
                .durability(r2r::qos::DurabilityPolicy::Volatile)
                .deadline(std::time::Duration::MAX)
                .reliability(r2r::qos::ReliabilityPolicy::Reliable)
                .history(r2r::qos::HistoryPolicy::KeepLast)
                .keep_last(1)
                .lifespan(std::time::Duration::MAX),
        }
    }
}

impl LioConfig {
    /// The reference configuration of `default.rl`, without parsing Ratslang.
    /// The build script resolves `default.rl` into these bytes.
    pub fn defaults() -> Self {
        postcard::from_bytes(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/default_config.postcard"
        )))
        .expect("the build script encodes the default configuration as LioConfig")
    }
}

/// These point types are mapped onto a PointCloud2 byte layout by field order,
/// so their declaration order has to be their memory order. Without `repr(C)`
/// Rust hoists the 8-byte timestamp ahead of the f32s, the writer then labels
/// the fields against a layout that no longer matches the data it wrote, and
/// every per-point timestamp reads back as zero — which downstream looks like a
/// sensor with no per-point timing rather than like a bug.
#[cfg(test)]
mod point_layout {
    use super::*;

    fn offsets<T>(base: *const T, parts: [*const u8; 5]) -> [usize; 5] {
        parts.map(|part| part as usize - base as usize)
    }

    #[test]
    fn mixed_width_points_keep_their_declared_field_order() {
        let robosense = RobosensePoint::default();
        assert_eq!(
            offsets(
                &robosense,
                [
                    (&robosense.x) as *const f32 as *const u8,
                    (&robosense.y) as *const f32 as *const u8,
                    (&robosense.z) as *const f32 as *const u8,
                    (&robosense.intensity) as *const f32 as *const u8,
                    (&robosense.timestamp) as *const f64 as *const u8,
                ]
            ),
            [0, 4, 8, 12, 16],
            "RobosensePoint fields moved; is #[repr(C)] still on it?"
        );

        let hesai = HesaiPoint::default();
        assert_eq!(
            offsets(
                &hesai,
                [
                    (&hesai.x) as *const f32 as *const u8,
                    (&hesai.y) as *const f32 as *const u8,
                    (&hesai.z) as *const f32 as *const u8,
                    (&hesai.intensity) as *const f32 as *const u8,
                    (&hesai.timestamp) as *const f64 as *const u8,
                ]
            ),
            [0, 4, 8, 12, 16],
            "HesaiPoint fields moved; is #[repr(C)] still on it?"
        );

        let livox = LivoxMid360Point::default();
        assert_eq!(
            offsets(
                &livox,
                [
                    (&livox.x) as *const f32 as *const u8,
                    (&livox.y) as *const f32 as *const u8,
                    (&livox.z) as *const f32 as *const u8,
                    (&livox.intensity) as *const f32 as *const u8,
                    (&livox.timestamp) as *const f64 as *const u8,
                ]
            ),
            [0, 4, 8, 12, 16],
            "LivoxMid360Point fields moved; is #[repr(C)] still on it?"
        );
    }
}

pub fn timestamp_to_secs(t: &TimeMsg) -> f64 {
    t.sec as f64 + t.nanosec as f64 / 1_000_000_000.0
}

pub fn secs_to_timestamp(secs: f64) -> TimeMsg {
    let sec = secs as i32;
    let nanosec = ((secs - sec as f64) * 1_000_000_000.0) as u32;
    TimeMsg { sec, nanosec }
}

/// Where the odometry's computation frame sits in the world frame.
///
/// The filter state and the map live in a frame that follows the robot, so
/// their coordinates stay small and keep their precision in [`Real`]. The
/// frame moves in whole cells of `cell` metres, which shifts the voxel grid of
/// the map exactly. Only output converts to world coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Origin {
    /// Position of the computation frame in the world, in cells.
    pub cells: [i64; 3],
    /// Edge length of one cell in metres.
    pub cell: Real,
}

impl Origin {
    /// The computation frame at the world origin, moving in cells of `cell` metres.
    pub fn new(cell: Real) -> Self {
        Self {
            cells: [0; 3],
            cell,
        }
    }

    /// Position of the computation frame in the world in metres.
    pub fn offset(&self) -> Vector3<Real> {
        self.shift_in_metres(self.cells)
    }

    /// A pose in the computation frame as a pose in the world.
    pub fn to_world(&self, local: &Isometry3<Real>) -> Isometry3<Real> {
        let mut world = *local;
        world.translation.vector += self.offset();
        world
    }

    /// The whole cells a frame moves by to bring `position` closest to its
    /// origin, or `None` while every coordinate stays within `distance`.
    pub fn recentering(&self, position: &Vector3<Real>, distance: Real) -> Option<[i64; 3]> {
        if position.iter().all(|p| p.abs() <= distance) {
            return None;
        }
        Some(core::array::from_fn(|axis| {
            (position[axis] / self.cell).round() as i64
        }))
    }

    /// `shift` cells in metres, in [`Real`].
    pub fn shift_in_metres(&self, shift: [i64; 3]) -> Vector3<Real> {
        Vector3::from(shift.map(|c| c as Real * self.cell))
    }
}

const NANOS_PER_SEC: i64 = 1_000_000_000;

/// A point in time in integer nanoseconds since the Unix epoch.
///
/// An `f64` resolves an absolute time to about 0.2 µs and an `f32` only to
/// 128 s, so absolute times stay integers. Only the difference of two stamps
/// becomes seconds, through [`Stamp::secs_since`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct Stamp(pub i64);

impl Stamp {
    /// The epoch itself, which the pipeline treats as "no time yet".
    pub const ZERO: Self = Self(0);

    pub fn from_msg(t: &TimeMsg) -> Self {
        Self(i64::from(t.sec) * NANOS_PER_SEC + i64::from(t.nanosec))
    }

    pub fn to_msg(self) -> TimeMsg {
        TimeMsg {
            sec: self.0.div_euclid(NANOS_PER_SEC) as i32,
            nanosec: self.0.rem_euclid(NANOS_PER_SEC) as u32,
        }
    }

    /// The stamp `secs` seconds after the epoch, to the nearest nanosecond.
    pub fn from_secs(secs: f64) -> Self {
        let whole = secs.floor();
        Self(whole as i64 * NANOS_PER_SEC + ((secs - whole) * 1e9).round() as i64)
    }

    /// Seconds since the epoch, for output. Arithmetic on times goes through
    /// [`Stamp::secs_since`] and [`Stamp::add_secs`].
    pub fn as_secs(self) -> f64 {
        self.0.div_euclid(NANOS_PER_SEC) as f64
            + self.0.rem_euclid(NANOS_PER_SEC) as f64 / NANOS_PER_SEC as f64
    }

    /// Seconds from `earlier` to `self`, negative when `self` comes first.
    pub fn secs_since(self, earlier: Self) -> Real {
        (self.0 - earlier.0) as Real / NANOS_PER_SEC as Real
    }

    /// The stamp `secs` seconds later, or earlier for a negative `secs`.
    pub fn add_secs(self, secs: Real) -> Self {
        Self(self.0 + (secs * NANOS_PER_SEC as Real).round() as i64)
    }

    /// The stamp `value` units of `nanos_per_unit` nanoseconds after the
    /// epoch, to the nearest nanosecond, or `None` for NaN, the infinities
    /// and stamps beyond `i64`.
    ///
    /// The bits are decoded with integer arithmetic only, so a core without a
    /// double-precision FPU reads the `f64` stamps of a driver without one.
    pub fn from_f64_bits(value: f64, nanos_per_unit: u32) -> Option<Self> {
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as i32;
        if exponent == 0x7ff {
            return None;
        }
        if exponent == 0 {
            // Zero, or a subnormal far below a nanosecond.
            return Some(Self(0));
        }
        // `value` is `mantissa * 2^shift`.
        let mantissa = u128::from((bits & ((1 << 52) - 1)) | (1 << 52));
        let scaled = mantissa * u128::from(nanos_per_unit);
        let shift = exponent - 1075;
        let nanos = if shift >= 0 {
            // `scaled` stays below 2^85, so a larger shift leaves `i64` anyway.
            if shift > 42 {
                return None;
            }
            scaled << shift
        } else {
            let down = shift.unsigned_abs();
            if down >= 128 {
                0
            } else {
                (scaled + (1 << (down - 1))) >> down
            }
        };
        let nanos = i64::try_from(nanos).ok()?;
        Some(Self(if bits >> 63 == 1 { -nanos } else { nanos }))
    }

    /// Whether this is a time after the epoch. Times not known yet are zero.
    pub fn is_set(self) -> bool {
        self.0 > 0
    }
}

/// Seconds since the epoch with all nine decimals.
impl core::fmt::Display for Stamp {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let sign = if self.0 < 0 { "-" } else { "" };
        let nanos = self.0.unsigned_abs();
        write!(
            f,
            "{sign}{}.{:09}",
            nanos / NANOS_PER_SEC as u64,
            nanos % NANOS_PER_SEC as u64
        )
    }
}

impl From<TimeMsg> for Stamp {
    fn from(t: TimeMsg) -> Self {
        Self::from_msg(&t)
    }
}

#[cfg(test)]
mod laser_scan_tests {
    use super::*;

    #[test]
    fn negative_time_increment_runs_backwards_from_the_stamp() {
        let ranges = [1.0_f32; 6];
        let scan = LaserScanView {
            angle_min: 0.0,
            angle_increment: 0.1,
            time_increment: -0.025,
            scan_time: 0.15,
            range_min: 0.1,
            range_max: 10.0,
            ranges: &ranges,
            intensities: &[],
        };
        // ranges[0] is the newest beam at the stamp, the last one is 125 ms older.
        assert!((laser_scan_start(&scan) + 0.125).abs() < 1e-6);
        let times: Vec<u32> = laser_scan_points(&scan).iter().map(|p| p.t).collect();
        for (beam, t) in times.iter().enumerate() {
            // Within the f32 precision of the increment.
            let expected = 125_000_000 - beam as u32 * 25_000_000;
            assert!(t.abs_diff(expected) <= 3, "beam {beam} at {t} ns");
        }
        assert_eq!(shift_stamp(10, 100_000_000, -0.125), (9, 975_000_000));
        assert_eq!(shift_stamp(10, 900_000_000, 0.2), (11, 100_000_000));
    }

    #[test]
    fn beam_time_follows_scan_time_without_time_increment() {
        let ranges = [1.0_f32; 4];
        let scan = LaserScanView {
            angle_min: 0.0,
            // 1000 beams per revolution.
            angle_increment: core::f32::consts::TAU / 1000.0,
            time_increment: 0.0,
            scan_time: 0.1,
            range_min: 0.1,
            range_max: 10.0,
            ranges: &ranges,
            intensities: &[],
        };
        let times: Vec<u32> = laser_scan_points(&scan).iter().map(|p| p.t).collect();
        // 100 us per beam, within the f32 precision of the angle step.
        for (beam, t) in times.iter().enumerate() {
            assert!(
                t.abs_diff(beam as u32 * 100_000) <= 1,
                "beam {beam} at {t} ns"
            );
        }
    }
}

#[cfg(test)]
mod stamp_tests {
    use super::*;

    #[test]
    fn message_round_trip_keeps_every_nanosecond() {
        let msg = TimeMsg {
            sec: 1_710_754_089,
            nanosec: 476_455_201,
        };
        let stamp = Stamp::from_msg(&msg);
        assert_eq!(stamp, Stamp(1_710_754_089_476_455_201));
        let back = stamp.to_msg();
        assert_eq!((back.sec, back.nanosec), (msg.sec, msg.nanosec));
        assert_eq!(stamp.add_secs(1e-9).to_msg().nanosec, 476_455_202);
    }

    #[test]
    fn differences_are_exact_where_absolute_seconds_round() {
        let earlier = Stamp(1_710_754_089_476_455_201);
        let later = Stamp(1_710_754_089_476_455_301);
        assert_eq!(later.secs_since(earlier), 1e-7);
        assert_eq!(earlier.secs_since(later), -1e-7);
        // The same two times as f64 seconds are 0.24 µs apart in resolution.
        assert_ne!(later.as_secs() - earlier.as_secs(), 1e-7);
    }

    #[test]
    fn times_before_the_epoch_keep_a_positive_nanosecond_field() {
        let stamp = Stamp(-1);
        let msg = stamp.to_msg();
        assert_eq!((msg.sec, msg.nanosec), (-1, 999_999_999));
        assert_eq!(Stamp::from_msg(&msg), stamp);
        assert_eq!(stamp.to_string(), "-0.000000001");
    }

    #[test]
    fn f64_bits_decode_to_the_nearest_nanosecond() {
        assert_eq!(
            Stamp::from_f64_bits(100.25, 1_000_000_000),
            Some(Stamp(100_250_000_000))
        );
        assert_eq!(
            Stamp::from_f64_bits(-2.5, 1_000_000_000),
            Some(Stamp(-2_500_000_000))
        );
        assert_eq!(
            Stamp::from_f64_bits(1.5e18, 1),
            Some(Stamp(1_500_000_000_000_000_000))
        );
        assert_eq!(Stamp::from_f64_bits(0.0, 1_000_000_000), Some(Stamp(0)));
        assert_eq!(Stamp::from_f64_bits(1e-12, 1_000_000_000), Some(Stamp(0)));
        assert_eq!(Stamp::from_f64_bits(f64::NAN, 1), None);
        assert_eq!(Stamp::from_f64_bits(f64::INFINITY, 1), None);
        assert_eq!(Stamp::from_f64_bits(1e30, 1), None);
        // Epochs as Hesai and Robosense send them, against the exact value.
        for i in 0..10_000 {
            let secs = 1_788_966_795.0 + f64::from(i) * 0.000_123_7;
            let exact = Stamp::from_f64_bits(secs, 1_000_000_000).unwrap();
            let reference = (secs * 1e9).round() as i64;
            // `secs * 1e9` rounds once more, by up to 128 ns at this size.
            assert!((exact.0 - reference).abs() <= 128, "{secs}");
            let back = exact.0 as f64 / 1e9;
            assert!((back - secs).abs() <= 1e-9 + secs * f64::EPSILON, "{secs}");
        }
    }

    #[test]
    fn seconds_convert_to_the_nearest_nanosecond() {
        assert_eq!(Stamp::from_secs(100.25), Stamp(100_250_000_000));
        assert_eq!(Stamp(100_250_000_000).as_secs(), 100.25);
        assert_eq!(Stamp(100_250_000_000).to_string(), "100.250000000");
        assert!(!Stamp::ZERO.is_set());
    }
}

pub trait PointXYZITimestamp<const N: usize>:
    PointConvertible<N> + Send + Sync + Sized + Copy
{
    fn xyz(&self) -> Point3<f32>;

    /// Normalize to real 0..1 scale for filtering.
    /// When setting back the point, it will be converted to 0..255 (f32).
    fn intensity(&self) -> f32;

    /// When the point was measured, in the form the driver stores it.
    fn timestamp(&self) -> PointTime;
}

/// When a point was measured.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PointTime {
    /// Seconds after the scan header stamp.
    Offset(f32),
    /// Seconds since the epoch, as the driver stores them.
    EpochSecs(f64),
    /// Nanoseconds since the epoch, as the driver stores them.
    EpochNanos(f64),
}

pub trait PointXYZIntensity<const N: usize>:
    PointConvertible<N> + Send + Sync + Sized + Copy
{
    fn xyz(&self) -> Point3<f32>;

    /// Normalize to real 0..1 scale for filtering.
    /// When setting back the point, it will be converted to 0..255 (f32).
    fn intensity(&self) -> f32;
}

#[derive(Debug, Clone, Default)]
pub struct MeasureGroup {
    pub cloud: Vec<PointXYZIT>,
    pub last_lidar_end_stamp: Stamp,
    pub lidar_start_stamp: Stamp,
    pub lidar_end_stamp: Stamp,
    pub imu_buffer: Vec<ImuMsg>,
    pub odom_buffer: Vec<OdomMsg>,
}

#[derive(Debug, Clone, Default, Copy, PointConvertible, PartialEq, PartialOrd, Pod, Zeroable)]
#[repr(C)]
pub struct PointXYZIT {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub intensity: f32,
    pub timestamp: f32,
}

const _: [u8; 20] = [0u8; core::mem::size_of::<PointXYZIT>()];

impl PointXYZIT {
    pub fn from_p(point: Point3<f32>, intensity: f32, timestamp: f32) -> Self {
        Self {
            x: point.x,
            y: point.y,
            z: point.z,
            intensity,
            timestamp,
        }
    }
}

#[derive(Debug)]
pub struct Twist {
    pub linear: Vector3<Real>,
    pub angular: Vector3<Real>,
}

#[derive(Debug, Clone, Default)]
pub struct ImuPosePrediction {
    pub pose: Isometry3<Real>,
    pub linear_velocity: Vector3<Real>,
    pub angular_velocity: Vector3<Real>,
    // pub lidar_imu_extrinsic_rotation: nalgebra::Matrix3<f64>,
    // pub lidar_imu_extrinsic_translation: nalgebra::Vector3<f64>,
}

#[derive(Debug)]
pub struct SyncProcessedCloud {
    pub scan_id: u64,
    pub received_at: Instant,
    pub cloud: Vec<PointXYZIT>,
    pub passthrough: Option<Vec<PointXYZIT>>,
    /// IMU measurements synchronized to this lidar frame.
    pub imu_buffer: Vec<ImuMsg>,
    pub imu_frame: String,
    pub header: HeaderMsg,
    pub end_of_frame_guess: Isometry3<Real>,
    pub end_of_frame_time: TimeMsg,
    pub lidar_end_time_abs: TimeMsg, // TODO merge with upper end_frame_time. currently changing the upper leads to strange effects. probably misused
    pub end_of_frame_twist: Twist,
    pub pose_covariance: [Real; 36],
    pub twist_covariance: [Real; 36],
    pub should_map_only: bool,
    pub runtime_eval: timing::RuntimeEvaluator,
}

/// Predicts the pose at the end of a scan from its IMU messages, the end of the
/// previous interval, the scan begin and the scan end.
pub type ImuPredictor =
    dyn for<'a> Fn(&'a [ImuMsg], Stamp, Stamp, Stamp) -> ImuPosePrediction + Send;

pub type OdomCorrection = dyn Fn(OdomMsg) + Send;

/// Deskews a scan with its IMU and odometry messages, given the end of the
/// previous interval, the scan begin and the scan end.
pub type ImuPredictorUndistort = dyn for<'a, 'b> Fn(
        &'a [ImuMsg],
        &'b [OdomMsg],
        Stamp,
        Stamp,
        Stamp,
        &mut Vec<PointXYZIT>,
        Option<&mut Vec<PointXYZIT>>,
    ) -> Either<ImuPosePrediction, Isometry3<Real>>
    + Send;

pub fn imu_msg_to_cov(msg: &ImuMsg) -> [Real; 36] {
    let mut covariances = [0.0; 36];
    covariances[0] =
        (msg.linear_acceleration_covariance[0] + msg.angular_velocity_covariance[0]) / 2.0;
    covariances[7] =
        (msg.linear_acceleration_covariance[4] + msg.angular_velocity_covariance[4]) / 2.0;
    covariances[14] =
        (msg.linear_acceleration_covariance[8] + msg.angular_velocity_covariance[8]) / 2.0;

    covariances[21] =
        (msg.linear_acceleration_covariance[0] + msg.angular_velocity_covariance[0]) / 2.0;
    covariances[28] =
        (msg.linear_acceleration_covariance[4] + msg.angular_velocity_covariance[4]) / 2.0;
    covariances[35] =
        (msg.linear_acceleration_covariance[8] + msg.angular_velocity_covariance[8]) / 2.0;

    covariances
}

pub fn imu_msg_to_twist(msg: &ImuMsg) -> [Real; 6] {
    let mut twist = [0.0; 6];
    twist[0] = msg.linear_acceleration[0];
    twist[1] = msg.linear_acceleration[1];
    twist[2] = msg.linear_acceleration[2];
    twist[3] = msg.angular_velocity[0];
    twist[4] = msg.angular_velocity[1];
    twist[5] = msg.angular_velocity[2];
    twist
}

#[derive(Debug, Clone)]
pub enum LidarParseError {
    UnknownVendor,
}

impl core::fmt::Display for LidarParseError {
    fn fmt(&self, f: &mut core::fmt::Formatter) -> core::fmt::Result {
        match self {
            LidarParseError::UnknownVendor => write!(
                f,
                "Unknown lidar vendor, can not assume per point timestamp format"
            ),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ImuMsg {
    pub orientation: [Real; 4],
    pub orientation_covariance: [Real; 9],
    pub angular_velocity: [Real; 3],
    pub angular_velocity_covariance: [Real; 9],
    pub linear_acceleration: [Real; 3],
    pub linear_acceleration_covariance: [Real; 9],
    pub frame_id: String,
    pub stamp: crate::TimeMsg,
}

impl ImuMsg {
    /// The angular velocity in [`Real`].
    pub fn gyro(&self) -> Vector3<Real> {
        Vector3::from(self.angular_velocity)
    }

    /// The linear acceleration in [`Real`].
    pub fn acc(&self) -> Vector3<Real> {
        Vector3::from(self.linear_acceleration)
    }
}

pub fn time_msg_from_secs(secs: f64) -> crate::TimeMsg {
    let sec = secs.floor() as i32;
    let nanosec = ((secs - secs.floor()) * 1e9).floor() as u32;
    crate::TimeMsg { sec, nanosec }
}

#[derive(Debug, Clone, Copy)]
pub struct OdomMsg {
    /// Linear velocity expressed in the odometry measurement frame.
    pub twist_linear: nalgebra::Vector3<Real>,
    pub twist_angular: nalgebra::Vector3<Real>,
    pub twist_cov: [Real; 36],
    /// Rotation taking vectors from the odometry measurement frame to the IMU frame.
    pub twist_frame_to_imu: nalgebra::Matrix3<Real>,

    pub stamp: crate::TimeMsg,
}

/// Complete a synchronous path shared with an async implementation.
///
/// The caller must select a path without asynchronous I/O. In particular, GPU
/// browser readbacks must be awaited rather than passed to this function.
#[doc(hidden)]
pub fn complete_synchronously<F: core::future::Future>(future: F) -> F::Output {
    use core::task::{Context, Poll, Waker};
    let mut future = core::pin::pin!(future);
    match future
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
    {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("asynchronous operation requires the async entrypoint"),
    }
}
