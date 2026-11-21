//! Whether the platform stands still, judged from a short IMU window.
//!
//! Two conditions make a window quiet: the RMS of the bias-corrected angular
//! rate and the RMS of the acceleration about its window mean. Vibration alone
//! does not tell a stop from slow creeping, so a standstill begins only once
//! the registered scans have measured a low speed for [`ARM_TIME`], which arms
//! the detector. Right after a standstill the filter speed still carries the
//! zero of the last zero-velocity updates, and a single registration does not
//! correct it yet. A standstill ends when the window is no longer quiet, or
//! when the window-mean acceleration moves away from its value at the start of
//! the standstill, which is how pulling away or braking shows. Ending disarms
//! the detector.

use alloc::collections::VecDeque;
use log::debug;
use pelorus_core::{Stamp, StandstillParameters, double};

/// How long the registered scans have to measure a low speed before a
/// standstill may begin, in seconds.
pub const ARM_TIME: f64 = 1.0;

/// Time between zero-velocity updates while standing still, in seconds.
/// Between updates the IMU integration builds up velocity from any
/// disagreement of attitude, gravity and bias, so they come often.
const UPDATE_PERIOD: f64 = 0.02;

#[derive(Clone, Copy)]
struct Sample {
    time: Stamp,
    gyro: [f64; 3],
    accel: [f64; 3],
}

/// Running sums over the samples of the window.
#[derive(Default)]
struct Sums {
    gyro_squared: f64,
    accel: [f64; 3],
    accel_squared: f64,
}

impl Sums {
    fn add(&mut self, sample: &Sample, sign: f64) {
        self.gyro_squared += sign * dot(sample.gyro, sample.gyro);
        for axis in 0..3 {
            self.accel[axis] += sign * sample.accel[axis];
        }
        self.accel_squared += sign * dot(sample.accel, sample.accel);
    }
}

/// Standstill state over the IMU stream.
pub struct StandstillDetector {
    params: StandstillParameters,
    samples: VecDeque<Sample>,
    sums: Sums,
    /// When the current standstill began.
    since: Option<Stamp>,
    /// Window-mean acceleration when the current standstill began.
    reference: [f64; 3],
    /// Since when the registered scans have measured a low speed, without a
    /// standstill ending in between.
    slow_since: Option<Stamp>,
    /// Stamp of the last registered scan.
    last_registered: Option<Stamp>,
    last_update: Option<Stamp>,
}

impl StandstillDetector {
    pub fn new(params: StandstillParameters) -> Self {
        Self {
            params,
            samples: VecDeque::new(),
            sums: Sums::default(),
            since: None,
            reference: [0.0; 3],
            slow_since: None,
            last_registered: None,
            last_update: None,
        }
    }

    /// When the current standstill began, `None` while moving.
    pub fn since(&self) -> Option<Stamp> {
        self.since
    }

    /// End the standstill, for example because a registration found the
    /// platform moved.
    pub fn end(&mut self) {
        self.since = None;
        self.slow_since = None;
    }

    /// The registered scan stamped `time` measured `speed` in m/s.
    pub fn registered(&mut self, time: Stamp, speed: f64) {
        self.last_registered = Some(time);
        if speed > double(self.params.start_speed) {
            self.slow_since = None;
        } else if self.slow_since.is_none() {
            self.slow_since = Some(time);
        }
    }

    /// Whether the registered scans have measured a low speed for long enough
    /// for a standstill to begin.
    fn armed(&self) -> bool {
        match (self.slow_since, self.last_registered) {
            (Some(slow), Some(last)) => seconds(last, slow) >= ARM_TIME,
            _ => false,
        }
    }

    /// Feed one IMU sample: the bias-corrected angular rate in rad/s and the
    /// acceleration in m/s^2. Returns whether a zero-velocity update is due at
    /// `time`.
    pub fn observe(&mut self, time: Stamp, gyro: [f64; 3], accel: [f64; 3]) -> bool {
        if self.samples.back().is_some_and(|last| time <= last.time) {
            return false;
        }
        let sample = Sample { time, gyro, accel };
        self.sums.add(&sample, 1.0);
        self.samples.push_back(sample);
        let window = double(self.params.window);
        while self
            .samples
            .front()
            .is_some_and(|first| seconds(time, first.time) > window)
        {
            let first = self.samples.pop_front().expect("the window is not empty");
            self.sums.add(&first, -1.0);
        }
        let first = self.samples.front().expect("the window holds this sample");
        // The window has to span most of its length before it judges anything.
        if seconds(time, first.time) < 0.8 * window {
            self.since = None;
            return false;
        }

        let n = self.samples.len() as f64;
        let mean = self.sums.accel.map(|sum| sum / n);
        let gyro_rms = libm::sqrt((self.sums.gyro_squared / n).max(0.0));
        let accel_rms = libm::sqrt((self.sums.accel_squared / n - dot(mean, mean)).max(0.0));
        let quiet = gyro_rms <= double(self.params.gyro_threshold)
            && accel_rms <= double(self.params.accel_threshold);

        match self.since {
            Some(since) => {
                let change = sub(mean, self.reference);
                let change = libm::sqrt(dot(change, change));
                if !quiet || change > double(self.params.accel_change) {
                    debug!(
                        "standstill: ended at {time} after {:.1}s, gyro {gyro_rms:.4} rad/s, vibration {accel_rms:.3} m/s^2, mean change {change:.3} m/s^2",
                        seconds(time, since)
                    );
                    self.end();
                }
            }
            None if quiet && self.armed() => {
                debug!("standstill: began at {time}");
                self.since = Some(time);
                self.reference = mean;
                self.last_update = None;
            }
            None => {}
        }
        if self.since.is_none() {
            return false;
        }
        let due = self
            .last_update
            .is_none_or(|last| seconds(time, last) >= UPDATE_PERIOD);
        if due {
            self.last_update = Some(time);
        }
        due
    }
}

/// Seconds from `earlier` to `later`, in f64 also when `Real` is f32, so that
/// the update period and the window keep their exact length.
fn seconds(later: Stamp, earlier: Stamp) -> f64 {
    (later.0 - earlier.0) as f64 * 1e-9
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[cfg(test)]
mod tests {
    use super::*;

    const STEP_NS: i64 = 10_000_000;

    fn params() -> StandstillParameters {
        StandstillParameters {
            enabled: true,
            window: 0.2,
            gyro_threshold: 0.03,
            accel_threshold: 0.6,
            accel_change: 0.3,
            start_speed: 0.1,
            velocity_std: 0.02,
            lidar_interval: 2.0,
        }
    }

    /// Feed `n` samples at 100 Hz from sample `first`. Returns the updates due.
    fn feed(
        detector: &mut StandstillDetector,
        first: i64,
        n: i64,
        sample: impl Fn(i64) -> ([f64; 3], [f64; 3]),
    ) -> usize {
        (first..first + n)
            .filter(|i| {
                let (gyro, accel) = sample(*i);
                detector.observe(Stamp(i * STEP_NS), gyro, accel)
            })
            .count()
    }

    /// Registered scans that measured no speed for longer than [`ARM_TIME`].
    fn arm(detector: &mut StandstillDetector) {
        detector.registered(Stamp(0), 0.0);
        detector.registered(Stamp(1_500_000_000), 0.0);
    }

    /// A stopped car: little rotation, engine vibration of about 0.4 m/s^2.
    fn idling(i: i64) -> ([f64; 3], [f64; 3]) {
        let shake = if i % 2 == 0 { 0.4 } else { -0.4 };
        ([0.003, 0.0, 0.0], [shake, 0.0, 9.81])
    }

    #[test]
    fn a_quiet_platform_with_a_low_registered_speed_stands_still() {
        let mut detector = StandstillDetector::new(params());
        arm(&mut detector);
        let updates = feed(&mut detector, 0, 100, idling);
        assert!(detector.since().is_some());
        // One second, minus the window, at 50 updates per second.
        assert!((38..=42).contains(&updates), "{updates}");
    }

    #[test]
    fn a_quiet_window_after_a_fast_registration_is_no_standstill() {
        let mut detector = StandstillDetector::new(params());
        detector.registered(Stamp(0), 0.5);
        detector.registered(Stamp(2_000_000_000), 0.5);
        assert_eq!(feed(&mut detector, 0, 100, idling), 0);
        assert!(detector.since().is_none());
    }

    #[test]
    fn rotation_or_pulling_away_ends_the_standstill() {
        let mut detector = StandstillDetector::new(params());
        arm(&mut detector);
        feed(&mut detector, 0, 100, idling);
        feed(&mut detector, 100, 30, |_| {
            ([0.0, 0.0, 0.2], [0.0, 0.0, 9.81])
        });
        assert!(detector.since().is_none(), "a turn ends it");

        let mut detector = StandstillDetector::new(params());
        arm(&mut detector);
        feed(&mut detector, 0, 100, idling);
        // Gentle acceleration of 1 m/s^2 without rotation or vibration.
        feed(&mut detector, 100, 30, |_| ([0.0; 3], [1.0, 0.0, 9.81]));
        assert!(detector.since().is_none(), "pulling away ends it");
        // The quiet window of the steady acceleration is no standstill.
        assert_eq!(
            feed(&mut detector, 130, 100, |_| ([0.0; 3], [1.0, 0.0, 9.81])),
            0
        );
        // One registration right after the standstill still sees the speed the
        // zero-velocity updates held at zero. It does not arm the detector.
        detector.registered(Stamp(2_300_000_000), 0.0);
        assert_eq!(
            feed(&mut detector, 230, 50, |_| ([0.0; 3], [1.0, 0.0, 9.81])),
            0
        );
        // Low registered speeds for a second do.
        detector.registered(Stamp(3_400_000_000), 0.0);
        assert!(feed(&mut detector, 280, 50, idling) > 0);
    }
}
