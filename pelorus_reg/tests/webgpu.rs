//! Exercises the actual iterated filter, map updates and failure fallback.
#![cfg(feature = "webgpu")]

use nalgebra::{Isometry3, Point3, Vector3};
use pelorus_core::{ImuParameters, PointXYZIT, timing::RuntimeEvaluator};
use pelorus_localmap::{IVoxHashMap, IVoxNearbyType};
use pelorus_reg::{
    ActiveBackend, Registration, RegistrationScan,
    registration::{RegistrationSettings, RegistrationState},
};
use pelorus_sync::LocatedBufferView;

fn state(multiresolution: bool) -> RegistrationState {
    let mut map = IVoxHashMap::new(0.5, 10000, IVoxNearbyType::Nearby26, 0.1);
    if multiresolution {
        map.enable_multiresolution(10000, 0.1);
    }
    RegistrationState::new(
        map,
        &ImuParameters::default(),
        &Isometry3::identity(),
        &Isometry3::identity(),
        RegistrationSettings::new(9.81, 0.001, 5),
        None,
    )
}

#[test]
#[ignore = "requires a compute adapter"]
fn async_registration_matches_cpu_and_survives_gpu_failure() {
    futures_lite::future::block_on(async {
        for multiresolution in [false, true] {
            let mut gpu = pelorus_wgpu::Correspondence::new().await.unwrap();
            let mut accelerated = state(multiresolution);
            let mut cpu = state(multiresolution);
            let mut eval_cpu = RuntimeEvaluator::new();
            let mut eval_gpu = RuntimeEvaluator::new();
            for scan_id in 0..8 {
                let movement = Isometry3::new(
                    Vector3::new(
                        scan_id as f64 * 0.004,
                        -0.003 * scan_id as f64,
                        0.002 * scan_id as f64,
                    ),
                    Vector3::new(0.0, 0.001 * scan_id as f64, 0.0),
                );
                let mut points = Vec::new();
                for i in -15..=15 {
                    for j in -15..=15 {
                        let a = i as f64 * 0.09;
                        let b = j as f64 * 0.09;
                        for p in [
                            Point3::new(a, b, 2.0),
                            Point3::new(a, 2.0, b),
                            Point3::new(2.0, a, b),
                        ] {
                            let p = movement.inverse_transform_point(&p);
                            points.push(PointXYZIT {
                                x: p.x as f32,
                                y: p.y as f32,
                                z: p.z as f32,
                                ..Default::default()
                            });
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
                // Failure occurs after GPU-backed scans, so fallback must use an up-to-date CPU map.
                if scan_id == 5 {
                    gpu.disable("simulated device loss");
                }
                let a = accelerated
                    .register_and_map_async(
                        scan(),
                        None,
                        &mut eval_gpu,
                        &ActiveBackend::Cpu,
                        Some(&mut gpu),
                    )
                    .await
                    .unwrap();
                let b = cpu
                    .register_and_map(scan(), None, &mut eval_cpu, &ActiveBackend::Cpu)
                    .unwrap();
                assert_eq!(a.is_some(), b.is_some());
                if scan_id > 0 {
                    assert!(
                        !accelerated.planes_cpu_buffer.is_empty(),
                        "must actually register correspondences"
                    );
                    let a = accelerated.get_state().pose;
                    let b = cpu.get_state().pose;
                    assert!(
                        (a.translation.vector - b.translation.vector).norm() < 0.002,
                        "translation differs on scan {scan_id}"
                    );
                    assert!(
                        a.rotation.angle_to(&b.rotation) < 0.002,
                        "rotation differs on scan {scan_id}"
                    );
                }
                if scan_id < 5 {
                    assert!(gpu.failure().is_none(), "GPU must remain active");
                }
            }
        }
    });
}

/// A corridor along x whose floor and walls carry stripes across it, so the
/// photometric rows constrain the motion the planes leave open.
fn corridor(scan_id: usize) -> (Vec<PointXYZIT>, Isometry3<f64>) {
    let movement = Isometry3::new(
        Vector3::new(scan_id as f64 * 0.03, 0.002 * scan_id as f64, 0.0),
        Vector3::new(0.0, 0.0, 0.002 * scan_id as f64),
    );
    let noise = |k: f64| ((k * 12.9898).sin() * 43758.5453).fract() * 0.004;
    let texture = |x: f64| 255.0 * (0.5 + 0.4 * (x * 6.0).sin());
    let mut points = Vec::new();
    for i in 0..240 {
        for j in 0..40 {
            let k = (i * 40 + j) as f64;
            let x = -3.0 + i as f64 * 0.025 + noise(k);
            let a = -1.4 + j as f64 * 0.07 + noise(k + 0.5);
            for (p, value) in [
                (Point3::new(x, a, -1.0 + 0.002 * x), texture(x)),
                (Point3::new(x, 1.5 - 0.003 * a, a + 0.3), texture(x + 0.4)),
                (Point3::new(x, -1.5 + 0.002 * a, a + 0.3), texture(x - 0.7)),
            ] {
                let p = movement.inverse_transform_point(&p);
                points.push(PointXYZIT {
                    x: p.x as f32,
                    y: p.y as f32,
                    z: p.z as f32,
                    intensity: value as f32,
                    timestamp: 0.0,
                });
            }
        }
    }
    (points, movement)
}

/// A state with photometric rows when `intensity` holds whether the
/// synchronization normalized the brightness already.
fn photometric_state(intensity: Option<bool>) -> RegistrationState {
    let mut map = IVoxHashMap::new(0.5, 20000, IVoxNearbyType::Nearby26, 0.1);
    map.enable_multiresolution(20000, 0.1);
    map.enable_intensity(pelorus_localmap::IntensitySettings {
        min_incidence_deg: 2.0,
        ..Default::default()
    });
    let mut state = RegistrationState::new(
        map,
        &ImuParameters::default(),
        &Isometry3::identity(),
        &Isometry3::identity(),
        RegistrationSettings::new(9.81, 0.001, 5),
        None,
    );
    if let Some(preprocessed) = intensity {
        // The scans carry raw 0..255 intensities.
        state.enable_intensity(1.0, preprocessed);
    }
    state
}

#[test]
#[ignore = "requires a compute adapter"]
fn photometric_replay_matches_cpu_and_survives_gpu_failure() {
    // The scans as the synchronization normalized them, and raw ones whose
    // brightness the device normalizes.
    for preprocessed in [true, false] {
        photometric_replay(preprocessed);
    }
}

fn photometric_replay(preprocessed: bool) {
    futures_lite::future::block_on(async {
        let mut gpu = pelorus_wgpu::Correspondence::new().await.unwrap();
        let mut accelerated = photometric_state(Some(preprocessed));
        let mut cpu = photometric_state(Some(preprocessed));
        // Without photometric rows, to see that the rows take part.
        let mut geometric = photometric_state(None);
        let mut eval_cpu = RuntimeEvaluator::new();
        let mut eval_gpu = RuntimeEvaluator::new();
        let mut worst: (f64, f64) = (0.0, 0.0);
        for scan_id in 0..14 {
            let (points, movement) = corridor(scan_id);
            let cloud = LocatedBufferView::Ram(points);
            let scan = || RegistrationScan {
                cloud: &cloud,
                imu_transform: Isometry3::identity(),
                lidar_timestamp: pelorus_core::Stamp::from_secs(scan_id as f64 * 0.1),
                scan_id,
                map_only: scan_id == 0,
            };
            // The device fails after it held the images for several scans.
            if scan_id == 9 {
                gpu.disable("simulated device loss");
            }
            let a = accelerated
                .register_and_map_async(
                    scan(),
                    None,
                    &mut eval_gpu,
                    &ActiveBackend::Cpu,
                    Some(&mut gpu),
                )
                .await
                .unwrap();
            let b = cpu
                .register_and_map(scan(), None, &mut eval_cpu, &ActiveBackend::Cpu)
                .unwrap();
            geometric
                .register_and_map(scan(), None, &mut eval_cpu, &ActiveBackend::Cpu)
                .unwrap();
            assert_eq!(a.is_some(), b.is_some());
            if scan_id < 9 {
                assert!(gpu.failure().is_none(), "GPU must remain active");
                // The device holds the images, the CPU map none.
                assert_eq!(accelerated.map.intensity_image_count(), 0);
                assert_eq!(
                    gpu.intensity_image_count(),
                    cpu.map.intensity_image_count(),
                    "image count on scan {scan_id}"
                );
                assert!(gpu.intensity_image_count() > 0);
            } else {
                // The CPU map rebuilds the images after the loss.
                assert!(accelerated.map.intensity_image_count() > 0);
            }
            if scan_id > 0 {
                let a = accelerated.get_state().pose;
                let b = cpu.get_state().pose;
                let truth = movement.translation.vector;
                let translation = (a.translation.vector - b.translation.vector).norm();
                let rotation = a.rotation.angle_to(&b.rotation);
                eprintln!(
                    "scan {scan_id}: WebGPU vs CPU {translation:.2e} m {rotation:.2e} rad, CPU vs truth {:.2e} m",
                    (b.translation.vector - truth).norm()
                );
                let photometric =
                    (b.translation.vector - geometric.get_state().pose.translation.vector).norm();
                assert!(photometric > 1e-4, "no photometric rows on scan {scan_id}");
                if scan_id < 9 {
                    worst = (worst.0.max(translation), worst.1.max(rotation));
                    // The device images match the CPU images to about 1e-12,
                    // and the measured pose differences stay below 1e-11.
                    assert!(translation < 1e-6, "translation differs on scan {scan_id}");
                    assert!(rotation < 1e-6, "rotation differs on scan {scan_id}");
                } else {
                    // Without images until they rebuild, the run drifts apart
                    // along the corridor, as a CPU run would that lost them.
                    assert!(translation < 0.1, "translation differs on scan {scan_id}");
                    assert!(rotation < 0.01, "rotation differs on scan {scan_id}");
                }
            }
        }
        eprintln!(
            "preprocessed {preprocessed}, largest difference while the device held the images: {worst:?}"
        );
    });
}
