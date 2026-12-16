// AI generated for testing equivalency of different backends.
// The backends other than the CPU exist only in `f64`.
#![cfg(not(feature = "f32"))]

use nalgebra::Isometry3;
use pelorus_core::timing::RuntimeEvaluator;
use pelorus_core::{ImuParameters, PointXYZIT, Stamp};
use pelorus_localmap::{IVoxHashMap, IVoxNearbyType};
use pelorus_reg::{
    ActiveBackend, Registration, RegistrationScan,
    registration::{RegistrationSettings, RegistrationState},
};
use pelorus_sync::LocatedBufferView;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
#[cfg(device_backend)]
use std::sync::Mutex;

#[cfg(feature = "metal")]
static METAL_MAP_MUTEX: Mutex<()> = Mutex::new(());
#[cfg(feature = "cuda")]
static CUDA_MAP_MUTEX: Mutex<()> = Mutex::new(());
#[cfg(feature = "rocm")]
static ROCM_MAP_MUTEX: Mutex<()> = Mutex::new(());
#[cfg(feature = "vulkan")]
static VULKAN_MAP_MUTEX: Mutex<()> = Mutex::new(());

#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct DumpedState {
    pub translation: [f64; 3],
    pub rotation: [f64; 4],
    pub velocity: [f64; 3],
    pub bg: [f64; 3],
    pub ba: [f64; 3],
}

impl DumpedState {
    fn from_ekf(ekf: &pelorus_reg::ImuEkfPrediction) -> Self {
        let t = ekf.pose.translation.vector;
        let r = ekf.pose.rotation.coords;
        let v = ekf.linear_velocity;
        Self {
            translation: [t.x, t.y, t.z],
            rotation: [r.x, r.y, r.z, r.w],
            velocity: [v.x, v.y, v.z],
            bg: [
                ekf.angular_velocity.x,
                ekf.angular_velocity.y,
                ekf.angular_velocity.z,
            ],
            ba: [ekf.accel_bias.x, ekf.accel_bias.y, ekf.accel_bias.z],
        }
    }
}

fn create_simple_cloud() -> Vec<PointXYZIT> {
    let mut cloud = Vec::new();
    for x in 0..10 {
        for y in 0..10 {
            cloud.push(PointXYZIT {
                x: x as f32 * 0.1,
                y: y as f32 * 0.1,
                z: 1.0,
                intensity: 1.0,
                timestamp: 0.0,
            });
        }
    }
    cloud
}

fn create_complex_cloud() -> Vec<PointXYZIT> {
    let mut cloud = Vec::new();
    for i in 0..10 {
        for j in 0..10 {
            cloud.push(PointXYZIT {
                x: i as f32 * 0.1,
                y: j as f32 * 0.1,
                z: 1.0,
                intensity: 1.0,
                timestamp: 0.0,
            });

            cloud.push(PointXYZIT {
                x: i as f32 * 0.1,
                y: 1.0,
                z: j as f32 * 0.1,
                intensity: 1.0,
                timestamp: 0.0,
            });

            cloud.push(PointXYZIT {
                x: 1.0,
                y: i as f32 * 0.1,
                z: j as f32 * 0.1,
                intensity: 1.0,
                timestamp: 0.0,
            });
        }
    }
    cloud
}

#[test]
fn test_backends() {
    #[cfg(feature = "metal")]
    let _lock = METAL_MAP_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "cuda")]
    let _lock = CUDA_MAP_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(all(feature = "rocm", not(feature = "cuda")))]
    let _lock = ROCM_MAP_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(all(feature = "vulkan", not(any(feature = "cuda", feature = "rocm"))))]
    let _lock = VULKAN_MAP_MUTEX.lock().unwrap_or_else(|e| e.into_inner());

    let params = ImuParameters::default();
    let map_resolution = 0.5;
    let map = IVoxHashMap::new(map_resolution as f32, 10000, IVoxNearbyType::Nearby26, 0.1);
    let lidar_to_imu = Isometry3::identity();
    let base_to_lidar = Isometry3::identity();
    let mut state = RegistrationState::new(
        map,
        &params,
        &lidar_to_imu,
        &base_to_lidar,
        RegistrationSettings::new(9.81, 0.001, 5),
        None,
    );

    let simple_cloud = create_simple_cloud();
    let complex_cloud = create_complex_cloud();

    let imu_transform = Isometry3::identity();
    let mut eval = RuntimeEvaluator::new();

    #[cfg(feature = "metal")]
    let stream = pelorus_metal::Stream::new();
    #[cfg(feature = "metal")]
    pelorus_metal::init_map(
        &stream,
        10000,
        map_resolution as f32,
        0.1,
        (map_resolution / 4.0) as f32,
        pelorus_metal::NeighborType::Neighbor26,
    );

    #[cfg(feature = "cuda")]
    let stream = pelorus_cuda::Stream::new();
    #[cfg(all(feature = "rocm", not(feature = "cuda")))]
    let stream = pelorus_rocm::Stream::new();
    #[cfg(feature = "cuda")]
    pelorus_cuda::init_map(
        &stream,
        10000,
        map_resolution as f32,
        0.1,
        (map_resolution / 4.0) as f32,
        pelorus_cuda::NeighborType::Neighbor26,
    );
    #[cfg(all(feature = "rocm", not(feature = "cuda")))]
    pelorus_rocm::init_map(
        &stream,
        10000,
        map_resolution as f32,
        0.1,
        (map_resolution / 4.0) as f32,
        pelorus_rocm::NeighborType::Neighbor26,
    );
    #[cfg(all(feature = "vulkan", not(any(feature = "cuda", feature = "rocm"))))]
    let stream = pelorus_vulkan::Stream::new();
    #[cfg(all(feature = "vulkan", not(any(feature = "cuda", feature = "rocm"))))]
    pelorus_vulkan::init_map(
        &stream,
        10000,
        map_resolution as f32,
        0.1,
        (map_resolution / 4.0) as f32,
        pelorus_vulkan::NeighborType::Neighbor26,
    );

    #[cfg(not(device_backend))]
    let (simple_view, complex_view, active_backend) = {
        (
            LocatedBufferView::from_vec_cpu(simple_cloud.clone()),
            LocatedBufferView::from_vec_cpu(complex_cloud.clone()),
            ActiveBackend::Cpu,
        )
    };

    #[cfg(feature = "metal")]
    let (simple_view, complex_view, active_backend) = {
        (
            LocatedBufferView::copy_from_slice_metal(&stream, &simple_cloud),
            LocatedBufferView::copy_from_slice_metal(&stream, &complex_cloud),
            ActiveBackend::Metal(stream),
        )
    };

    #[cfg(feature = "cuda")]
    let (simple_view, complex_view, active_backend) = {
        (
            LocatedBufferView::copy_from_slice_cuda(&stream, &simple_cloud),
            LocatedBufferView::copy_from_slice_cuda(&stream, &complex_cloud),
            ActiveBackend::Cuda(stream),
        )
    };
    #[cfg(all(feature = "rocm", not(feature = "cuda")))]
    let (simple_view, complex_view, active_backend) = {
        (
            LocatedBufferView::copy_from_slice_rocm(&stream, &simple_cloud),
            LocatedBufferView::copy_from_slice_rocm(&stream, &complex_cloud),
            ActiveBackend::Rocm(stream),
        )
    };
    #[cfg(all(feature = "vulkan", not(any(feature = "cuda", feature = "rocm"))))]
    let (simple_view, complex_view, active_backend) = {
        (
            LocatedBufferView::copy_from_slice_vulkan(&stream, &simple_cloud),
            LocatedBufferView::copy_from_slice_vulkan(&stream, &complex_cloud),
            ActiveBackend::Vulkan(stream),
        )
    };

    let _ = state
        .register_and_map(
            RegistrationScan {
                cloud: &simple_view,
                imu_transform,
                lidar_timestamp: Stamp::ZERO,
                scan_id: 1,
                map_only: true,
            },
            None,
            &mut eval,
            &active_backend,
        )
        .unwrap();

    let _ = state
        .register_and_map(
            RegistrationScan {
                cloud: &complex_view,
                imu_transform,
                lidar_timestamp: Stamp::from_secs(0.1),
                scan_id: 2,
                map_only: false,
            },
            None,
            &mut eval,
            &active_backend,
        )
        .unwrap();

    let output_state = DumpedState::from_ekf(&state.get_state());

    let mut gt_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    gt_path.push("tests");
    gt_path.push("backend_gt.json");

    if cfg!(not(device_backend)) {
        println!("Saving CPU ground truth to {:?}", gt_path);
        let s = serde_json::to_string_pretty(&output_state).expect("Failed to serialize");
        fs::write(&gt_path, s).expect("Failed to write GT");
    } else {
        println!("Checking against CPU ground truth at {:?}", gt_path);
        let s = fs::read_to_string(&gt_path)
            .expect("Ground truth file missing. Run without GPU features first to generate it!");
        let expected_state: DumpedState = serde_json::from_str(&s).expect("Failed to parse GT");

        let tolerance_t = 1e-6; // Back to strict tolerance
        let tolerance_r = 1e-6;
        assert!(
            (output_state.translation[0] - expected_state.translation[0]).abs() < tolerance_t,
            "tx diff: {} vs {}",
            output_state.translation[0],
            expected_state.translation[0]
        );
        assert!(
            (output_state.translation[1] - expected_state.translation[1]).abs() < tolerance_t,
            "ty diff: {} vs {}",
            output_state.translation[1],
            expected_state.translation[1]
        );
        assert!(
            (output_state.translation[2] - expected_state.translation[2]).abs() < tolerance_t,
            "tz diff: {} vs {}",
            output_state.translation[2],
            expected_state.translation[2]
        );

        assert!(
            (output_state.rotation[0] - expected_state.rotation[0]).abs() < tolerance_r,
            "qx diff: {} vs {}",
            output_state.rotation[0],
            expected_state.rotation[0]
        );
        assert!(
            (output_state.rotation[1] - expected_state.rotation[1]).abs() < tolerance_r,
            "qy diff: {} vs {}",
            output_state.rotation[1],
            expected_state.rotation[1]
        );
        assert!(
            (output_state.rotation[2] - expected_state.rotation[2]).abs() < tolerance_r,
            "qz diff: {} vs {}",
            output_state.rotation[2],
            expected_state.rotation[2]
        );
        assert!(
            (output_state.rotation[3] - expected_state.rotation[3]).abs() < tolerance_r,
            "qw diff: {} vs {}",
            output_state.rotation[3],
            expected_state.rotation[3]
        );
    }

    #[cfg(feature = "cuda")]
    pelorus_cuda::cleanup_map();
    #[cfg(all(feature = "rocm", not(feature = "cuda")))]
    pelorus_rocm::cleanup_map();
    #[cfg(feature = "metal")]
    pelorus_metal::cleanup_map();
    #[cfg(all(feature = "vulkan", not(any(feature = "cuda", feature = "rocm"))))]
    pelorus_vulkan::cleanup_map();
}

#[cfg(feature = "vulkan")]
#[test]
fn test_planes_direct_equivalency_vulkan() {
    use ros_pointcloud2::points::{PointXYZ, PointXYZINormal};
    let _lock = VULKAN_MAP_MUTEX.lock().unwrap();
    let resolution = 0.5_f32;
    let map_cloud = create_simple_cloud();
    let query_cloud = create_complex_cloud();

    let mut cpu_map =
        pelorus_localmap::IVoxHashMap::new(resolution, 10000, IVoxNearbyType::Nearby26, 0.1);
    cpu_map.add(&map_cloud, &Isometry3::identity(), 1);

    let mut cpu_planes: Vec<PointXYZINormal> = Vec::new();
    for pt in &query_cloud {
        let q = PointXYZ::new(pt.x, pt.y, pt.z);
        if let Some(plane) = cpu_map.plane_fit_from_distributions(&q) {
            let pd2 = plane[0] * pt.x + plane[1] * pt.y + plane[2] * pt.z + plane[3];
            let l2_sq = pt.x * pt.x + pt.y * pt.y + pt.z * pt.z;
            let s = 1.0_f32 - 0.9 * pd2.abs() / l2_sq.max(1e-9_f32).sqrt().sqrt();
            if s > 0.9 {
                cpu_planes.push(PointXYZINormal::new(
                    pt.x, pt.y, pt.z, plane[3], plane[0], plane[1], plane[2],
                ));
            }
        }
    }

    let stream = pelorus_vulkan::Stream::new();
    pelorus_vulkan::init_map(
        &stream,
        10000,
        resolution,
        0.1,
        resolution / 4.0,
        pelorus_vulkan::NeighborType::Neighbor26,
    );

    let gpu_map_cloud: LocatedBufferView<PointXYZIT> =
        LocatedBufferView::copy_from_slice_vulkan(&stream, &map_cloud);
    let LocatedBufferView::Vulkan {
        buffer: ref map_buf,
    } = gpu_map_cloud
    else {
        unreachable!()
    };
    pelorus_vulkan::add_to_map(
        &stream,
        map_buf,
        &pelorus_vulkan::Vector3::new(0.0, 0.0, 0.0),
        &pelorus_vulkan::Quaternion::default(),
        1,
    );

    let gpu_query_cloud: LocatedBufferView<PointXYZIT> =
        LocatedBufferView::copy_from_slice_vulkan(&stream, &query_cloud);
    let LocatedBufferView::Vulkan {
        buffer: ref query_buf,
    } = gpu_query_cloud
    else {
        unreachable!()
    };

    let mut vulkan_planes_out: Vec<PointXYZINormal> =
        vec![PointXYZINormal::default(); query_cloud.len()];
    let mut vulkan_planes_gpu = pelorus_vulkan::VulkanBuffer::new(
        &stream,
        std::mem::size_of::<pelorus_vulkan::PointNormal>(),
        query_cloud.len(),
    );
    let mut vulkan_download = vec![pelorus_vulkan::PointNormal::default(); query_cloud.len()];
    let mut vulkan_counter = [0u32; 3];
    pelorus_vulkan::planes_vulkan(
        &stream,
        query_buf,
        &pelorus_vulkan::Pose {
            position: pelorus_vulkan::Vector3::new(0.0, 0.0, 0.0),
            orientation: pelorus_vulkan::Quaternion::default(),
        },
        &pelorus_vulkan::Pose {
            position: pelorus_vulkan::Vector3::new(0.0, 0.0, 0.0),
            orientation: pelorus_vulkan::Quaternion::default(),
        },
        &mut vulkan_planes_out,
        &mut vulkan_planes_gpu,
        pelorus_vulkan::VulkanPlaneReadback {
            points: &mut vulkan_download,
            counter: &mut vulkan_counter,
        },
    );
    pelorus_vulkan::cleanup_map();

    assert_eq!(
        cpu_planes.len(),
        vulkan_planes_out.len(),
        "Different number of valid planes: CPU={} Vulkan={}",
        cpu_planes.len(),
        vulkan_planes_out.len()
    );

    let sort_key = |p: &PointXYZINormal| {
        (
            (p.x * 1000.0) as i32,
            (p.y * 1000.0) as i32,
            (p.z * 1000.0) as i32,
        )
    };
    let mut cpu_sorted = cpu_planes.clone();
    let mut vulkan_sorted = vulkan_planes_out.clone();
    cpu_sorted.sort_by_key(&sort_key);
    vulkan_sorted.sort_by_key(&sort_key);

    let tol = 1e-6_f32;
    for (c, g) in cpu_sorted.iter().zip(vulkan_sorted.iter()) {
        let max_diff = (c.normal_x - g.normal_x)
            .abs()
            .max((c.normal_y - g.normal_y).abs())
            .max((c.normal_z - g.normal_z).abs())
            .max((c.intensity - g.intensity).abs());
        assert!(
            max_diff < tol,
            "Plane mismatch at ({},{},{}): CPU=({:.4},{:.4},{:.4},{:.4}) Vulkan=({:.4},{:.4},{:.4},{:.4}) diff={:.2e}",
            c.x,
            c.y,
            c.z,
            c.normal_x,
            c.normal_y,
            c.normal_z,
            c.intensity,
            g.normal_x,
            g.normal_y,
            g.normal_z,
            g.intensity,
            max_diff
        );
    }
}

#[cfg(feature = "vulkan")]
#[test]
fn test_planes_after_voxel_update_vulkan() {
    use ros_pointcloud2::points::{PointXYZ, PointXYZINormal};
    let _lock = VULKAN_MAP_MUTEX.lock().unwrap();
    let resolution = 0.5_f32;
    let map_cloud = create_simple_cloud();

    let mut cpu_map =
        pelorus_localmap::IVoxHashMap::new(resolution, 10000, IVoxNearbyType::Nearby26, 0.1);
    cpu_map.add(&map_cloud, &Isometry3::identity(), 1);
    cpu_map.add(&map_cloud, &Isometry3::identity(), 2);

    let mut cpu_planes: Vec<PointXYZINormal> = Vec::new();
    for pt in &map_cloud {
        let q = PointXYZ::new(pt.x, pt.y, pt.z);
        if let Some(plane) = cpu_map.plane_fit_from_distributions(&q) {
            let pd2 = plane[0] * pt.x + plane[1] * pt.y + plane[2] * pt.z + plane[3];
            let l2_sq = pt.x * pt.x + pt.y * pt.y + pt.z * pt.z;
            let s = 1.0_f32 - 0.9 * pd2.abs() / l2_sq.max(1e-9_f32).sqrt().sqrt();
            if s > 0.9 {
                cpu_planes.push(PointXYZINormal::new(
                    pt.x, pt.y, pt.z, plane[3], plane[0], plane[1], plane[2],
                ));
            }
        }
    }

    let stream = pelorus_vulkan::Stream::new();
    pelorus_vulkan::init_map(
        &stream,
        10000,
        resolution,
        0.1,
        resolution / 4.0,
        pelorus_vulkan::NeighborType::Neighbor26,
    );

    let gpu_cloud: LocatedBufferView<PointXYZIT> =
        LocatedBufferView::copy_from_slice_vulkan(&stream, &map_cloud);
    let LocatedBufferView::Vulkan {
        buffer: ref cloud_buf,
    } = gpu_cloud
    else {
        unreachable!()
    };

    let zero_t = pelorus_vulkan::Vector3::new(0.0, 0.0, 0.0);
    let identity_q = pelorus_vulkan::Quaternion::default();
    pelorus_vulkan::add_to_map(&stream, cloud_buf, &zero_t, &identity_q, 1);
    pelorus_vulkan::add_to_map(&stream, cloud_buf, &zero_t, &identity_q, 2);

    let mut vulkan_out: Vec<PointXYZINormal> = vec![PointXYZINormal::default(); map_cloud.len()];
    let mut vulkan_gpu_out = pelorus_vulkan::VulkanBuffer::new(
        &stream,
        std::mem::size_of::<pelorus_vulkan::PointNormal>(),
        map_cloud.len(),
    );
    let mut vulkan_download = vec![pelorus_vulkan::PointNormal::default(); map_cloud.len()];
    let mut vulkan_counter = [0u32; 3];
    pelorus_vulkan::planes_vulkan(
        &stream,
        cloud_buf,
        &pelorus_vulkan::Pose {
            position: zero_t,
            orientation: identity_q,
        },
        &pelorus_vulkan::Pose {
            position: zero_t,
            orientation: identity_q,
        },
        &mut vulkan_out,
        &mut vulkan_gpu_out,
        pelorus_vulkan::VulkanPlaneReadback {
            points: &mut vulkan_download,
            counter: &mut vulkan_counter,
        },
    );
    pelorus_vulkan::cleanup_map();

    assert_eq!(
        cpu_planes.len(),
        vulkan_out.len(),
        "After voxel update: different plane count CPU={} Vulkan={}",
        cpu_planes.len(),
        vulkan_out.len()
    );

    let sort_key = |p: &PointXYZINormal| {
        (
            (p.x * 1000.0) as i32,
            (p.y * 1000.0) as i32,
            (p.z * 1000.0) as i32,
        )
    };
    let mut cpu_sorted = cpu_planes.clone();
    let mut vulkan_sorted = vulkan_out.clone();
    cpu_sorted.sort_by_key(&sort_key);
    vulkan_sorted.sort_by_key(&sort_key);

    let tol = 1e-6_f32;
    for (c, g) in cpu_sorted.iter().zip(vulkan_sorted.iter()) {
        let d = (c.normal_x - g.normal_x)
            .abs()
            .max((c.normal_y - g.normal_y).abs())
            .max((c.normal_z - g.normal_z).abs())
            .max((c.intensity - g.intensity).abs());
        assert!(
            d < tol,
            "After update — mismatch at ({:.2},{:.2},{:.2}): CPU=({:.4},{:.4},{:.4},{:.4}) Vulkan=({:.4},{:.4},{:.4},{:.4}) diff={:.2e}",
            c.x,
            c.y,
            c.z,
            c.normal_x,
            c.normal_y,
            c.normal_z,
            c.intensity,
            g.normal_x,
            g.normal_y,
            g.normal_z,
            g.intensity,
            d
        );
    }
}

#[cfg(feature = "vulkan")]
#[test]
fn test_planes_transformed_extrinsic_equivalency_vulkan() {
    use ros_pointcloud2::points::{PointXYZ, PointXYZINormal};
    let _lock = VULKAN_MAP_MUTEX.lock().unwrap();
    let resolution = 0.5_f32;
    let map_cloud = create_simple_cloud();
    let query_cloud = create_complex_cloud();

    let map_pose = Isometry3::from_parts(
        nalgebra::Translation3::new(1.25, -0.75, 0.5),
        nalgebra::UnitQuaternion::from_euler_angles(0.1, -0.2, 0.3),
    );
    let query_pose = Isometry3::from_parts(
        nalgebra::Translation3::new(1.4, -0.6, 0.7),
        nalgebra::UnitQuaternion::from_euler_angles(0.08, -0.18, 0.32),
    );
    let lidar_to_imu_q =
        nalgebra::UnitQuaternion::from_euler_angles(std::f64::consts::PI, 0.0, 0.0);
    let lidar_to_imu_t = nalgebra::Vector3::new(0.1, -0.05, 0.02);

    let mut cpu_map =
        pelorus_localmap::IVoxHashMap::new(resolution, 10000, IVoxNearbyType::Nearby26, 0.1);
    cpu_map.add(&map_cloud, &map_pose, 1);

    let offset_q_f32 = lidar_to_imu_q.cast::<f32>();
    let offset_t_f32 = lidar_to_imu_t.cast::<f32>();
    let pose_q_f32 = query_pose.rotation.cast::<f32>();
    let pose_t_f32 = query_pose.translation.vector.cast::<f32>();

    let mut cpu_planes: Vec<PointXYZINormal> = Vec::new();
    for pt in &query_cloud {
        let p_l = nalgebra::Point3::new(pt.x, pt.y, pt.z);
        let p_imu = offset_q_f32 * p_l + offset_t_f32;
        let p_world = pose_q_f32 * p_imu + pose_t_f32;
        let q = PointXYZ::new(p_world.x, p_world.y, p_world.z);
        if let Some(plane) = cpu_map.plane_fit_from_distributions(&q) {
            let pd2 = plane[0] * p_world.x + plane[1] * p_world.y + plane[2] * p_world.z + plane[3];
            let l2_sq = pt.x * pt.x + pt.y * pt.y + pt.z * pt.z;
            let s = 1.0_f32 - 0.9 * pd2.abs() / l2_sq.max(1e-9_f32).sqrt().sqrt();
            if s > 0.9 {
                cpu_planes.push(PointXYZINormal::new(
                    pt.x, pt.y, pt.z, plane[3], plane[0], plane[1], plane[2],
                ));
            }
        }
    }

    let stream = pelorus_vulkan::Stream::new();
    pelorus_vulkan::init_map(
        &stream,
        10000,
        resolution,
        0.1,
        resolution / 4.0,
        pelorus_vulkan::NeighborType::Neighbor26,
    );

    let gpu_map_cloud: LocatedBufferView<PointXYZIT> =
        LocatedBufferView::copy_from_slice_vulkan(&stream, &map_cloud);
    let LocatedBufferView::Vulkan {
        buffer: ref map_buf,
    } = gpu_map_cloud
    else {
        unreachable!()
    };
    let map_pose_t = pelorus_vulkan::Vector3::from(map_pose.translation.vector);
    let map_pose_q = pelorus_vulkan::Quaternion::from(map_pose.rotation);
    pelorus_vulkan::add_to_map(&stream, map_buf, &map_pose_t, &map_pose_q, 1);

    let gpu_query_cloud: LocatedBufferView<PointXYZIT> =
        LocatedBufferView::copy_from_slice_vulkan(&stream, &query_cloud);
    let LocatedBufferView::Vulkan {
        buffer: ref query_buf,
    } = gpu_query_cloud
    else {
        unreachable!()
    };

    let query_pose_t = pelorus_vulkan::Vector3::from(query_pose.translation.vector);
    let query_pose_q = pelorus_vulkan::Quaternion::from(query_pose.rotation);
    let offset_t = pelorus_vulkan::Vector3::from(lidar_to_imu_t);
    let offset_q = pelorus_vulkan::Quaternion::from(lidar_to_imu_q);
    let mut vulkan_out: Vec<PointXYZINormal> = vec![PointXYZINormal::default(); query_cloud.len()];
    let mut vulkan_gpu_out = pelorus_vulkan::VulkanBuffer::new(
        &stream,
        std::mem::size_of::<pelorus_vulkan::PointNormal>(),
        query_cloud.len(),
    );
    let mut vulkan_download = vec![pelorus_vulkan::PointNormal::default(); query_cloud.len()];
    let mut vulkan_counter = [0u32; 3];
    pelorus_vulkan::planes_vulkan(
        &stream,
        query_buf,
        &pelorus_vulkan::Pose {
            position: query_pose_t,
            orientation: query_pose_q,
        },
        &pelorus_vulkan::Pose {
            position: offset_t,
            orientation: offset_q,
        },
        &mut vulkan_out,
        &mut vulkan_gpu_out,
        pelorus_vulkan::VulkanPlaneReadback {
            points: &mut vulkan_download,
            counter: &mut vulkan_counter,
        },
    );
    pelorus_vulkan::cleanup_map();

    assert_eq!(
        cpu_planes.len(),
        vulkan_out.len(),
        "Transformed extrinsic: different plane count CPU={} Vulkan={}",
        cpu_planes.len(),
        vulkan_out.len()
    );

    let sort_key = |p: &PointXYZINormal| {
        (
            (p.x * 1000.0) as i32,
            (p.y * 1000.0) as i32,
            (p.z * 1000.0) as i32,
        )
    };
    let mut cpu_sorted = cpu_planes.clone();
    let mut vulkan_sorted = vulkan_out.clone();
    cpu_sorted.sort_by_key(&sort_key);
    vulkan_sorted.sort_by_key(&sort_key);

    let tol = 1e-5_f32;
    for (c, g) in cpu_sorted.iter().zip(vulkan_sorted.iter()) {
        let d = (c.normal_x - g.normal_x)
            .abs()
            .max((c.normal_y - g.normal_y).abs())
            .max((c.normal_z - g.normal_z).abs())
            .max((c.intensity - g.intensity).abs());
        assert!(
            d < tol,
            "Transformed extrinsic mismatch at ({:.2},{:.2},{:.2}): CPU=({:.4},{:.4},{:.4},{:.4}) Vulkan=({:.4},{:.4},{:.4},{:.4}) diff={:.2e}",
            c.x,
            c.y,
            c.z,
            c.normal_x,
            c.normal_y,
            c.normal_z,
            c.intensity,
            g.normal_x,
            g.normal_y,
            g.normal_z,
            g.intensity,
            d
        );
    }
}

#[cfg(feature = "vulkan")]
#[test]
fn test_planes_after_moved_voxel_update_vulkan() {
    use ros_pointcloud2::points::{PointXYZ, PointXYZINormal};
    let _lock = VULKAN_MAP_MUTEX.lock().unwrap();
    let resolution = 0.5_f32;
    let map_cloud = create_simple_cloud();

    let first_pose = Isometry3::from_parts(
        nalgebra::Translation3::new(1.25, -0.75, 0.5),
        nalgebra::UnitQuaternion::from_euler_angles(0.1, -0.2, 0.3),
    );
    let second_pose = Isometry3::from_parts(
        nalgebra::Translation3::new(1.28, -0.72, 0.53),
        nalgebra::UnitQuaternion::from_euler_angles(0.11, -0.19, 0.31),
    );

    let mut cpu_map =
        pelorus_localmap::IVoxHashMap::new(resolution, 10000, IVoxNearbyType::Nearby26, 0.1);
    cpu_map.add(&map_cloud, &first_pose, 1);
    cpu_map.add(&map_cloud, &second_pose, 2);

    let mut cpu_planes: Vec<PointXYZINormal> = Vec::new();
    let second_pose_f32 = second_pose.cast::<f32>();
    for pt in &map_cloud {
        let p_l = nalgebra::Point3::new(pt.x, pt.y, pt.z);
        let p_world = second_pose_f32.transform_point(&p_l);
        let q = PointXYZ::new(p_world.x, p_world.y, p_world.z);
        if let Some(plane) = cpu_map.plane_fit_from_distributions(&q) {
            let pd2 = plane[0] * p_world.x + plane[1] * p_world.y + plane[2] * p_world.z + plane[3];
            let l2_sq = pt.x * pt.x + pt.y * pt.y + pt.z * pt.z;
            let s = 1.0_f32 - 0.9 * pd2.abs() / l2_sq.max(1e-9_f32).sqrt().sqrt();
            if s > 0.9 {
                cpu_planes.push(PointXYZINormal::new(
                    pt.x, pt.y, pt.z, plane[3], plane[0], plane[1], plane[2],
                ));
            }
        }
    }

    let stream = pelorus_vulkan::Stream::new();
    pelorus_vulkan::init_map(
        &stream,
        10000,
        resolution,
        0.1,
        resolution / 4.0,
        pelorus_vulkan::NeighborType::Neighbor26,
    );

    let gpu_cloud: LocatedBufferView<PointXYZIT> =
        LocatedBufferView::copy_from_slice_vulkan(&stream, &map_cloud);
    let LocatedBufferView::Vulkan {
        buffer: ref cloud_buf,
    } = gpu_cloud
    else {
        unreachable!()
    };

    let first_t = pelorus_vulkan::Vector3::from(first_pose.translation.vector);
    let first_q = pelorus_vulkan::Quaternion::from(first_pose.rotation);
    let second_t = pelorus_vulkan::Vector3::from(second_pose.translation.vector);
    let second_q = pelorus_vulkan::Quaternion::from(second_pose.rotation);
    pelorus_vulkan::add_to_map(&stream, cloud_buf, &first_t, &first_q, 1);
    pelorus_vulkan::add_to_map(&stream, cloud_buf, &second_t, &second_q, 2);

    let zero_t = pelorus_vulkan::Vector3::new(0.0, 0.0, 0.0);
    let identity_q = pelorus_vulkan::Quaternion::default();
    let mut vulkan_out: Vec<PointXYZINormal> = vec![PointXYZINormal::default(); map_cloud.len()];
    let mut vulkan_gpu_out = pelorus_vulkan::VulkanBuffer::new(
        &stream,
        std::mem::size_of::<pelorus_vulkan::PointNormal>(),
        map_cloud.len(),
    );
    let mut vulkan_download = vec![pelorus_vulkan::PointNormal::default(); map_cloud.len()];
    let mut vulkan_counter = [0u32; 3];
    pelorus_vulkan::planes_vulkan(
        &stream,
        cloud_buf,
        &pelorus_vulkan::Pose {
            position: second_t,
            orientation: second_q,
        },
        &pelorus_vulkan::Pose {
            position: zero_t,
            orientation: identity_q,
        },
        &mut vulkan_out,
        &mut vulkan_gpu_out,
        pelorus_vulkan::VulkanPlaneReadback {
            points: &mut vulkan_download,
            counter: &mut vulkan_counter,
        },
    );
    pelorus_vulkan::cleanup_map();

    assert_eq!(
        cpu_planes.len(),
        vulkan_out.len(),
        "Moved update: different plane count CPU={} Vulkan={}",
        cpu_planes.len(),
        vulkan_out.len()
    );

    let sort_key = |p: &PointXYZINormal| {
        (
            (p.x * 1000.0) as i32,
            (p.y * 1000.0) as i32,
            (p.z * 1000.0) as i32,
        )
    };
    let mut cpu_sorted = cpu_planes.clone();
    let mut vulkan_sorted = vulkan_out.clone();
    cpu_sorted.sort_by_key(&sort_key);
    vulkan_sorted.sort_by_key(&sort_key);

    let tol = 1e-5_f32;
    for (c, g) in cpu_sorted.iter().zip(vulkan_sorted.iter()) {
        let d = (c.normal_x - g.normal_x)
            .abs()
            .max((c.normal_y - g.normal_y).abs())
            .max((c.normal_z - g.normal_z).abs())
            .max((c.intensity - g.intensity).abs());
        assert!(
            d < tol,
            "Moved update mismatch at ({:.2},{:.2},{:.2}): CPU=({:.4},{:.4},{:.4},{:.4}) Vulkan=({:.4},{:.4},{:.4},{:.4}) diff={:.2e}",
            c.x,
            c.y,
            c.z,
            c.normal_x,
            c.normal_y,
            c.normal_z,
            c.intensity,
            g.normal_x,
            g.normal_y,
            g.normal_z,
            g.intensity,
            d
        );
    }
}

#[cfg(feature = "metal")]
#[test]
fn test_planes_direct_equivalency() {
    use ros_pointcloud2::points::{PointXYZ, PointXYZINormal};
    let _lock = METAL_MAP_MUTEX.lock().unwrap();
    let resolution = 0.5_f32;
    let map_cloud = create_simple_cloud();
    let query_cloud = create_complex_cloud();

    // ── CPU path ────────────────────────────────────────────────────────────────
    let mut cpu_map =
        pelorus_localmap::IVoxHashMap::new(resolution, 10000, IVoxNearbyType::Nearby26, 0.1);
    cpu_map.add(&map_cloud, &Isometry3::identity(), 1);

    let mut cpu_planes: Vec<PointXYZINormal> = Vec::new();
    for pt in &query_cloud {
        let q = PointXYZ::new(pt.x, pt.y, pt.z);
        if let Some(plane) = cpu_map.plane_fit_from_distributions(&q) {
            let pd2 = plane[0] * pt.x + plane[1] * pt.y + plane[2] * pt.z + plane[3];
            let l2_sq = pt.x * pt.x + pt.y * pt.y + pt.z * pt.z;
            let s = 1.0_f32 - 0.9 * pd2.abs() / l2_sq.max(1e-9_f32).sqrt().sqrt();
            if s > 0.9 {
                cpu_planes.push(PointXYZINormal::new(
                    pt.x, pt.y, pt.z, plane[3], plane[0], plane[1], plane[2],
                ));
            }
        }
    }

    // ── Metal path ──────────────────────────────────────────────────────────────
    let stream = pelorus_metal::Stream::new();
    pelorus_metal::init_map(
        &stream,
        10000,
        resolution,
        0.1,
        resolution / 4.0,
        pelorus_metal::NeighborType::Neighbor26,
    );

    let gpu_map_cloud: LocatedBufferView<PointXYZIT> =
        LocatedBufferView::copy_from_slice_metal(&stream, &map_cloud);
    let LocatedBufferView::Metal {
        buffer: ref map_buf,
    } = gpu_map_cloud
    else {
        unreachable!()
    };
    pelorus_metal::add_to_map(
        &stream,
        map_buf,
        &pelorus_metal::Vector3::new(0.0, 0.0, 0.0),
        &pelorus_metal::Quaternion::default(),
        1,
    );

    let gpu_query_cloud: LocatedBufferView<PointXYZIT> =
        LocatedBufferView::copy_from_slice_metal(&stream, &query_cloud);
    let LocatedBufferView::Metal {
        buffer: ref query_buf,
    } = gpu_query_cloud
    else {
        unreachable!()
    };

    let mut metal_planes_out: Vec<PointXYZINormal> =
        vec![PointXYZINormal::default(); query_cloud.len()];
    let mut metal_planes_gpu = pelorus_metal::MetalBuffer::new(
        &stream,
        std::mem::size_of::<pelorus_metal::PointNormal>(),
        query_cloud.len(),
    );

    pelorus_metal::planes_metal(
        &stream,
        query_buf,
        &pelorus_metal::PlanePoses {
            pose_t: pelorus_metal::Vector3::new(0.0, 0.0, 0.0),
            pose_r: pelorus_metal::Quaternion::default(),
            offset_t: pelorus_metal::Vector3::new(0.0, 0.0, 0.0),
            offset_r: pelorus_metal::Quaternion::default(),
        },
        &mut metal_planes_out,
        &mut metal_planes_gpu,
    );

    pelorus_metal::cleanup_map();

    // ── Compare ─────────────────────────────────────────────────────────────────
    println!(
        "Plane counts — CPU: {}, Metal: {}",
        cpu_planes.len(),
        metal_planes_out.len()
    );

    assert_eq!(
        cpu_planes.len(),
        metal_planes_out.len(),
        "Different number of valid planes: CPU={} Metal={}",
        cpu_planes.len(),
        metal_planes_out.len()
    );

    // Sort both by (x, y, z) to make comparison order-independent
    let sort_key = |p: &PointXYZINormal| {
        (
            (p.x * 1000.0) as i32,
            (p.y * 1000.0) as i32,
            (p.z * 1000.0) as i32,
        )
    };
    let mut cpu_sorted = cpu_planes.clone();
    let mut metal_sorted = metal_planes_out.clone();
    cpu_sorted.sort_by_key(&sort_key);
    metal_sorted.sort_by_key(&sort_key);

    let tol = 1e-6_f32;
    let mut max_normal_diff: f32 = 0.0;
    for (c, m) in cpu_sorted.iter().zip(metal_sorted.iter()) {
        let diff_nx = (c.normal_x - m.normal_x).abs();
        let diff_ny = (c.normal_y - m.normal_y).abs();
        let diff_nz = (c.normal_z - m.normal_z).abs();
        let diff_i = (c.intensity - m.intensity).abs();
        let max_diff = diff_nx.max(diff_ny).max(diff_nz).max(diff_i);
        if max_diff > max_normal_diff {
            max_normal_diff = max_diff;
        }
        assert!(
            max_diff < tol,
            "Plane mismatch at ({},{},{}): CPU normal=({:.4},{:.4},{:.4},{:.4}) Metal=({:.4},{:.4},{:.4},{:.4}) diff={:.2e}",
            c.x,
            c.y,
            c.z,
            c.normal_x,
            c.normal_y,
            c.normal_z,
            c.intensity,
            m.normal_x,
            m.normal_y,
            m.normal_z,
            m.intensity,
            max_diff
        );
    }
    println!("Max normal component diff: {:.2e}", max_normal_diff);
}

/// Tests the voxel UPDATE path: add the same cloud twice to both backends,
/// then compare plane outputs. The second add triggers the Mahalanobis-gated
/// blend in CPU `VoxelDistribution::update()` vs Metal `build_voxels` update branch.
#[cfg(feature = "metal")]
#[test]
fn test_planes_after_voxel_update() {
    use ros_pointcloud2::points::{PointXYZ, PointXYZINormal};
    let _lock = METAL_MAP_MUTEX.lock().unwrap();
    let resolution = 0.5_f32;
    let map_cloud = create_simple_cloud();

    // ── CPU path: add cloud twice ────────────────────────────────────────────────
    let mut cpu_map =
        pelorus_localmap::IVoxHashMap::new(resolution, 10000, IVoxNearbyType::Nearby26, 0.1);
    cpu_map.add(&map_cloud, &Isometry3::identity(), 1);
    cpu_map.add(&map_cloud, &Isometry3::identity(), 2); // second add triggers voxel UPDATE

    let mut cpu_planes: Vec<PointXYZINormal> = Vec::new();
    for pt in &map_cloud {
        let q = PointXYZ::new(pt.x, pt.y, pt.z);
        if let Some(plane) = cpu_map.plane_fit_from_distributions(&q) {
            let pd2 = plane[0] * pt.x + plane[1] * pt.y + plane[2] * pt.z + plane[3];
            let l2_sq = pt.x * pt.x + pt.y * pt.y + pt.z * pt.z;
            let s = 1.0_f32 - 0.9 * pd2.abs() / l2_sq.max(1e-9_f32).sqrt().sqrt();
            if s > 0.9 {
                cpu_planes.push(PointXYZINormal::new(
                    pt.x, pt.y, pt.z, plane[3], plane[0], plane[1], plane[2],
                ));
            }
        }
    }

    // ── Metal path: add cloud twice ──────────────────────────────────────────────
    let stream = pelorus_metal::Stream::new();
    pelorus_metal::init_map(
        &stream,
        10000,
        resolution,
        0.1,
        resolution / 4.0,
        pelorus_metal::NeighborType::Neighbor26,
    );

    let gpu_cloud: LocatedBufferView<PointXYZIT> =
        LocatedBufferView::copy_from_slice_metal(&stream, &map_cloud);
    let LocatedBufferView::Metal {
        buffer: ref cloud_buf,
    } = gpu_cloud
    else {
        unreachable!()
    };

    let zero_t = pelorus_metal::Vector3::new(0.0, 0.0, 0.0);
    let identity_q = pelorus_metal::Quaternion::default();
    pelorus_metal::add_to_map(&stream, cloud_buf, &zero_t, &identity_q, 1);
    pelorus_metal::add_to_map(&stream, cloud_buf, &zero_t, &identity_q, 2); // second triggers UPDATE

    let mut metal_out: Vec<PointXYZINormal> = vec![PointXYZINormal::default(); map_cloud.len()];
    let mut metal_gpu_out = pelorus_metal::MetalBuffer::new(
        &stream,
        std::mem::size_of::<pelorus_metal::PointNormal>(),
        map_cloud.len(),
    );
    pelorus_metal::planes_metal(
        &stream,
        cloud_buf,
        &pelorus_metal::PlanePoses {
            pose_t: zero_t,
            pose_r: identity_q,
            offset_t: zero_t,
            offset_r: identity_q,
        },
        &mut metal_out,
        &mut metal_gpu_out,
    );
    pelorus_metal::cleanup_map();

    // ── Compare ─────────────────────────────────────────────────────────────────
    println!(
        "[update test] Plane counts — CPU: {}, Metal: {}",
        cpu_planes.len(),
        metal_out.len()
    );

    assert_eq!(
        cpu_planes.len(),
        metal_out.len(),
        "After voxel update: different plane count CPU={} Metal={}",
        cpu_planes.len(),
        metal_out.len()
    );

    let sort_key = |p: &PointXYZINormal| {
        (
            (p.x * 1000.0) as i32,
            (p.y * 1000.0) as i32,
            (p.z * 1000.0) as i32,
        )
    };
    let mut cpu_sorted = cpu_planes.clone();
    let mut metal_sorted = metal_out.clone();
    cpu_sorted.sort_by_key(&sort_key);
    metal_sorted.sort_by_key(&sort_key);

    let tol = 1e-6_f32;
    let mut max_diff: f32 = 0.0;
    for (c, m) in cpu_sorted.iter().zip(metal_sorted.iter()) {
        let d = (c.normal_x - m.normal_x)
            .abs()
            .max((c.normal_y - m.normal_y).abs())
            .max((c.normal_z - m.normal_z).abs())
            .max((c.intensity - m.intensity).abs());
        if d > max_diff {
            max_diff = d;
        }
        assert!(
            d < tol,
            "After update — mismatch at ({:.2},{:.2},{:.2}): CPU=({:.4},{:.4},{:.4},{:.4}) Metal=({:.4},{:.4},{:.4},{:.4}) diff={:.2e}",
            c.x,
            c.y,
            c.z,
            c.normal_x,
            c.normal_y,
            c.normal_z,
            c.intensity,
            m.normal_x,
            m.normal_y,
            m.normal_z,
            m.intensity,
            d
        );
    }
    println!(
        "[update test] Max normal diff after voxel update: {:.2e}",
        max_diff
    );
}

#[cfg(feature = "vulkan")]
#[test]
fn multiresolution_vulkan_matches_cpu_geometry_and_capacity() {
    use ros_pointcloud2::points::{PointXYZ, PointXYZINormal};
    let _lock = VULKAN_MAP_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let stream = pelorus_vulkan::Stream::new();
    let t = pelorus_vulkan::Vector3::new(0.0, 0.0, 0.0);
    let q = pelorus_vulkan::Quaternion::default();
    let point = |x, y, z| PointXYZIT {
        x,
        y,
        z,
        ..Default::default()
    };
    // Dense tilted surface, negative coordinates, a sparse plane, and a corner.
    let mut cloud = Vec::new();
    for x in -20..=20 {
        for y in -20..=20 {
            let (x, y) = (x as f32 * 0.08 + 0.031, y as f32 * 0.08 + 0.017);
            cloud.push(point(x, y, 0.07 * x + 0.03 * y));
            cloud.push(point(0.0, x, y.abs()));
        }
    }
    for x in -4..=4 {
        for y in -4..=4 {
            cloud.push(point(10.03 + x as f32 * 0.6, y as f32 * 0.6, 0.1));
        }
    }
    cloud.push(point(f32::NAN, 0.0, 0.0));
    let queries = [
        point(-1.0, -0.3, -0.07),
        point(1.0, 0.3, 0.08),
        point(10.03, 0.0, 0.11),
        point(0.01, 0.8, 0.9),
        point(100.0, 100.0, 100.0),
        point(f32::NAN, 0.0, 0.0),
    ];
    // A non-power-of-two budget also tests per-level remainders and eviction.
    for capacity in [12003, 37] {
        pelorus_vulkan::cleanup_map();
        pelorus_vulkan::init_map_with_mode(
            &stream,
            capacity,
            0.5,
            10.0,
            0.125,
            pelorus_vulkan::NeighborType::Neighbor26,
            true,
        );
        assert_eq!(pelorus_vulkan::get_map_capacity() as usize, capacity);
        assert_eq!(pelorus_vulkan::get_map_size(), 0);
        let invalid = vec![point(f32::NAN, 0.0, 0.0); 8193];
        let mut invalid = pelorus_vulkan::VulkanBuffer::from_cloud(&stream, &invalid);
        let mut cpu = IVoxHashMap::new(0.5, capacity, IVoxNearbyType::Nearby26, 10.0);
        cpu.enable_multiresolution(capacity, 10.0);
        for scan in 1..=3 {
            let translated: Vec<_> = cloud
                .iter()
                .map(|p| point(p.x, p.y, p.z + scan as f32 * 0.001))
                .collect();
            cpu.add(&translated, &Isometry3::identity(), scan);
            let buffer = pelorus_vulkan::VulkanBuffer::from_cloud(&stream, &translated);
            pelorus_vulkan::add_to_map(&stream, &buffer, &t, &q, scan);
            assert!(pelorus_vulkan::get_map_size() as usize <= capacity);
            // Count readback and batched submissions must leave the map intact
            // when scratch grows for a scan containing no valid observations.
            let before = pelorus_vulkan::get_map_with_recency();
            invalid.n = 0;
            pelorus_vulkan::add_to_map(&stream, &invalid, &t, &q, scan + 100);
            invalid.n = 8193;
            pelorus_vulkan::add_to_map(&stream, &invalid, &t, &q, scan + 100);
            assert_eq!(before, pelorus_vulkan::get_map_with_recency());
        }
        let mut a = cpu.get_entire_map();
        let mut b = pelorus_vulkan::get_map();
        let sort = |a: &nalgebra::Point3<f32>, b: &nalgebra::Point3<f32>| {
            a.x.total_cmp(&b.x)
                .then(a.y.total_cmp(&b.y))
                .then(a.z.total_cmp(&b.z))
        };
        a.sort_by(sort);
        b.sort_by(sort);
        assert_eq!(a.len(), b.len(), "base-level capacity mismatch");
        // Float rounding may reorder means with nearly identical x values.
        for a in &a {
            let (index, distance) = b
                .iter()
                .enumerate()
                .map(|(i, b)| (i, (a - b).norm()))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            let nearest = b.swap_remove(index);
            assert!(
                distance < 2e-5,
                "map mean mismatch {a:?} {nearest:?} ({distance}) at capacity {capacity}"
            );
        }
        // Reuse candidate storage with changing acceptance across workgroups.
        // Rejected points must never retain a previous iteration's plane.
        let queries: Vec<_> = queries.iter().copied().cycle().take(2052).collect();
        for shift in [0, 1, 3, 5, 0] {
            let mut queries = queries.clone();
            queries.rotate_left(shift);
            let input = pelorus_vulkan::VulkanBuffer::from_cloud(&stream, &queries);
            let mut output = pelorus_vulkan::VulkanBuffer::new(
                &stream,
                std::mem::size_of::<PointXYZINormal>(),
                queries.len(),
            );
            let mut gpu = vec![PointXYZINormal::default(); queries.len()];
            let mut downloaded = vec![pelorus_vulkan::PointNormal::default(); queries.len()];
            let mut counter = [0; 3];
            pelorus_vulkan::planes_vulkan(
                &stream,
                &input,
                &pelorus_vulkan::Pose {
                    position: t,
                    orientation: q,
                },
                &pelorus_vulkan::Pose {
                    position: t,
                    orientation: q,
                },
                &mut gpu,
                &mut output,
                pelorus_vulkan::VulkanPlaneReadback {
                    points: &mut downloaded,
                    counter: &mut counter,
                },
            );
            let expected: Vec<_> = queries
                .iter()
                .filter_map(|p| {
                    let plane = cpu.plane_fit_from_distributions(&PointXYZ::new(p.x, p.y, p.z))?;
                    let d = plane[0] * p.x + plane[1] * p.y + plane[2] * p.z + plane[3];
                    let range = (p.x * p.x + p.y * p.y + p.z * p.z).max(1e-9).sqrt().sqrt();
                    (1.0 - 0.9 * d.abs() / range > 0.9).then_some((p, plane))
                })
                .collect();
            assert_eq!(
                expected.len(),
                gpu.len(),
                "correspondence membership differs at capacity {capacity}"
            );
            for ((p, plane), g) in expected.iter().zip(&gpu) {
                assert_eq!([p.x, p.y, p.z], [g.x, g.y, g.z]);
                let dot = plane[0] * g.normal_x + plane[1] * g.normal_y + plane[2] * g.normal_z;
                assert!(dot.abs() > 0.99999, "normal differs: {plane:?}, {g:?}");
                assert!((plane[3] - dot.signum() * g.intensity).abs() < 1e-4);
            }
        }
        pelorus_vulkan::cleanup_map();
    }
}

#[cfg(feature = "metal")]
#[test]
fn multiresolution_metal_matches_cpu_geometry_and_capacity() {
    use ros_pointcloud2::points::{PointXYZ, PointXYZINormal};
    let _lock = METAL_MAP_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let stream = pelorus_metal::Stream::new();
    let t = pelorus_metal::Vector3::new(0.0, 0.0, 0.0);
    let q = pelorus_metal::Quaternion::default();
    let poses = pelorus_metal::PlanePoses {
        pose_t: t,
        pose_r: q,
        offset_t: t,
        offset_r: q,
    };
    let point = |x, y, z| PointXYZIT {
        x,
        y,
        z,
        ..Default::default()
    };
    // Dense tilted surface, negative coordinates, a sparse plane, and a corner.
    let mut cloud = Vec::new();
    for x in -20..=20 {
        for y in -20..=20 {
            let (x, y) = (x as f32 * 0.08 + 0.031, y as f32 * 0.08 + 0.017);
            cloud.push(point(x, y, 0.07 * x + 0.03 * y));
            cloud.push(point(0.0, x, y.abs()));
        }
    }
    for x in -4..=4 {
        for y in -4..=4 {
            cloud.push(point(10.03 + x as f32 * 0.6, y as f32 * 0.6, 0.1));
        }
    }
    cloud.push(point(f32::NAN, 0.0, 0.0));
    let queries = vec![
        point(-1.0, -0.3, -0.07),
        point(1.0, 0.3, 0.08),
        point(10.03, 0.0, 0.11),
        point(0.01, 0.8, 0.9),
        point(100.0, 100.0, 100.0),
        point(f32::NAN, 0.0, 0.0),
    ];
    // A non-power-of-two budget also tests per-level remainders and eviction.
    for capacity in [12003, 37] {
        pelorus_metal::cleanup_map();
        pelorus_metal::init_map_with_mode(
            &stream,
            capacity,
            0.5,
            10.0,
            0.125,
            pelorus_metal::NeighborType::Neighbor26,
            true,
        );
        assert_eq!(pelorus_metal::get_map_capacity() as usize, capacity);
        assert_eq!(pelorus_metal::get_map_size(), 0);
        // Registration queries before the first scan is ever added, so the
        // per-level hash tables are still whatever the allocator handed back.
        // An empty map must report no planes rather than probing that memory.
        {
            let input = pelorus_metal::MetalBuffer::from_cloud(&stream, &queries);
            let mut output = pelorus_metal::MetalBuffer::new(
                &stream,
                std::mem::size_of::<pelorus_metal::PointNormal>(),
                queries.len(),
            );
            let mut gpu = vec![PointXYZINormal::default(); queries.len()];
            pelorus_metal::planes_metal(&stream, &input, &poses, &mut gpu, &mut output);
            assert!(gpu.is_empty(), "empty multiresolution map produced planes");
        }
        // Force scratch growth on a batch that contributes no cells. Neither an
        // empty update nor an all-invalid update may alter stored statistics.
        let invalid = vec![point(f32::NAN, 0.0, 0.0); 8193];
        let mut invalid = pelorus_metal::MetalBuffer::from_cloud(&stream, &invalid);
        let mut cpu = IVoxHashMap::new(0.5, capacity, IVoxNearbyType::Nearby26, 10.0);
        cpu.enable_multiresolution(capacity, 10.0);
        for scan in 1..=3 {
            let translated: Vec<_> = cloud
                .iter()
                .map(|p| point(p.x, p.y, p.z + scan as f32 * 0.001))
                .collect();
            cpu.add(&translated, &Isometry3::identity(), scan);
            let buffer = pelorus_metal::MetalBuffer::from_cloud(&stream, &translated);
            pelorus_metal::add_to_map(&stream, &buffer, &t, &q, scan);
            assert!(pelorus_metal::get_map_size() as usize <= capacity);
            let before = pelorus_metal::get_map_with_recency();
            invalid.n = 0;
            pelorus_metal::add_to_map(&stream, &invalid, &t, &q, scan + 100);
            invalid.n = 8193;
            pelorus_metal::add_to_map(&stream, &invalid, &t, &q, scan + 100);
            assert_eq!(before, pelorus_metal::get_map_with_recency());
        }
        let mut a = cpu.get_entire_map();
        let mut b = pelorus_metal::get_map();
        let sort = |a: &nalgebra::Point3<f32>, b: &nalgebra::Point3<f32>| {
            a.x.total_cmp(&b.x)
                .then(a.y.total_cmp(&b.y))
                .then(a.z.total_cmp(&b.z))
        };
        a.sort_by(sort);
        b.sort_by(sort);
        assert_eq!(a.len(), b.len(), "base-level capacity mismatch");
        // Float rounding may reorder means with nearly identical x values.
        for a in &a {
            let (index, distance) = b
                .iter()
                .enumerate()
                .map(|(i, b)| (i, (a - b).norm()))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            let nearest = b.swap_remove(index);
            assert!(
                distance < 2e-5,
                "map mean mismatch {a:?} {nearest:?} ({distance}) at capacity {capacity}"
            );
        }
        // Reuse candidate storage with changing acceptance across threadgroups.
        // Rejected points must never retain a previous iteration's plane.
        let queries: Vec<_> = queries.iter().copied().cycle().take(2052).collect();
        for shift in [0, 1, 3, 5, 0] {
            let mut queries = queries.clone();
            queries.rotate_left(shift);
            let input = pelorus_metal::MetalBuffer::from_cloud(&stream, &queries);
            let mut output = pelorus_metal::MetalBuffer::new(
                &stream,
                std::mem::size_of::<pelorus_metal::PointNormal>(),
                queries.len(),
            );
            let mut gpu = vec![PointXYZINormal::default(); queries.len()];
            pelorus_metal::planes_metal(&stream, &input, &poses, &mut gpu, &mut output);
            let expected: Vec<_> = queries
                .iter()
                .filter_map(|p| {
                    let plane = cpu.plane_fit_from_distributions(&PointXYZ::new(p.x, p.y, p.z))?;
                    let d = plane[0] * p.x + plane[1] * p.y + plane[2] * p.z + plane[3];
                    let range = (p.x * p.x + p.y * p.y + p.z * p.z).max(1e-9).sqrt().sqrt();
                    (1.0 - 0.9 * d.abs() / range > 0.9).then_some((p, plane))
                })
                .collect();
            assert_eq!(
                expected.len(),
                gpu.len(),
                "correspondence membership differs at capacity {capacity}"
            );
            for ((p, plane), g) in expected.iter().zip(&gpu) {
                assert_eq!([p.x, p.y, p.z], [g.x, g.y, g.z]);
                let dot = plane[0] * g.normal_x + plane[1] * g.normal_y + plane[2] * g.normal_z;
                assert!(dot.abs() > 0.99999, "normal differs: {plane:?}, {g:?}");
                assert!((plane[3] - dot.signum() * g.intensity).abs() < 1e-4);
            }
        }
        pelorus_metal::cleanup_map();
        assert_eq!(pelorus_metal::get_map_size(), 0);
    }
}

/// A textured room seen from a lidar that moves along x. Returns the points
/// in the lidar frame and the lidar pose of each scan.
#[cfg(device_backend)]
fn intensity_scene(scan: usize) -> (Vec<PointXYZIT>, Isometry3<f64>) {
    let pose = Isometry3::new(
        nalgebra::Vector3::new(0.12 * scan as f64, 0.03 * scan as f64, 1.0),
        nalgebra::Vector3::new(0.0, 0.0, 0.02 * scan as f64),
    );
    let inverse = pose.inverse();
    let mut points = Vec::new();
    let mut push = |world: nalgebra::Point3<f64>, value: f64| {
        let local = inverse * world;
        points.push(PointXYZIT {
            x: local.x as f32,
            y: local.y as f32,
            z: local.z as f32,
            intensity: value.clamp(0.0, 1.0) as f32,
            timestamp: 0.0,
        });
    };
    // Offsets that move with the scan so pixels see new samples.
    let jitter = 0.0071 * (scan % 7) as f64;
    for i in 0..160 {
        for j in 0..160 {
            // Off the voxel boundaries, as real scans are: the CPU and device
            // maps assign a point on a boundary within rounding.
            let (u, v) = (
                -1.9869 + i as f64 * 0.025 + jitter,
                -1.9923 + j as f64 * 0.025,
            );
            // Floor with stripes across x and a bump in height.
            let z = 0.21 + 0.01 * (u * 7.0).sin();
            push(nalgebra::Point3::new(u, v, z), 0.5 + 0.4 * (u * 9.0).sin());
            // Wall at y = 2.13 with a checker.
            let check = ((u * 4.0).floor() + (v * 4.0).floor()) as i64 % 2 == 0;
            push(
                nalgebra::Point3::new(u, 2.13, v + 2.21),
                if check { 0.8 } else { 0.2 },
            );
        }
    }
    (points, pose)
}

#[cfg(device_backend)]
fn intensity_cpu_map(max_images: usize) -> IVoxHashMap {
    let mut map = IVoxHashMap::new(0.5, 40000, IVoxNearbyType::Nearby26, 10.0);
    map.enable_multiresolution(40000, 10.0);
    map.enable_intensity(pelorus_localmap::IntensitySettings {
        max_images,
        min_incidence_deg: 2.0,
        ..Default::default()
    });
    map
}

/// Pool sizes and normalizations of the device intensity tests: a full pool,
/// one small enough to evict, and the brightness normalized on the device.
#[cfg(device_backend)]
const INTENSITY_CASES: [(usize, Option<pelorus_localmap::ScanNormalization>); 3] = [
    (8000, None),
    (40, None),
    (
        8000,
        Some(pelorus_localmap::ScanNormalization {
            scale: 1.0,
            preprocessed: false,
        }),
    ),
];

/// The scan the CPU images take: normalized on the CPU, or as it is when the
/// test hands the device normalized intensities.
#[cfg(device_backend)]
fn cpu_scan(
    points: &[PointXYZIT],
    normalization: Option<pelorus_localmap::ScanNormalization>,
) -> Vec<PointXYZIT> {
    match normalization {
        Some(normalization) => {
            let mut out = pelorus_localmap::NormalizedScan::default();
            pelorus_localmap::normalize_scan_intensity(points, normalization, &mut out).to_vec()
        }
        None => points.to_vec(),
    }
}

/// A spinning lidar scan with what the brightness normalization meets:
/// textured intensities, zeros, negative values, gaps, points without a
/// position and points on the poles and the seam of the sphere.
#[cfg(device_backend)]
fn normalization_scan() -> Vec<PointXYZIT> {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut points = Vec::new();
    for ring in 0..64 {
        let elevation = (-30.0 + ring as f32 * 0.93).to_radians();
        for col in 0..1024 {
            let azimuth = col as f32 / 1024.0 * std::f32::consts::TAU - std::f32::consts::PI;
            let range = 1.5 + 40.0 * next();
            let i = points.len();
            let intensity = match i % 97 {
                0 => f32::NAN,
                1 => 0.0,
                2 => -0.25,
                3 => f32::INFINITY,
                // Brighter returns on some rings, as retroreflectors give.
                _ if ring % 11 == 3 => 0.9 + 0.1 * next(),
                _ => 0.02 + 0.5 * next() * next(),
            };
            points.push(PointXYZIT {
                x: range * elevation.cos() * azimuth.cos(),
                y: range * elevation.cos() * azimuth.sin(),
                z: range * elevation.sin(),
                intensity,
                timestamp: i as f32 * 1e-6,
            });
        }
    }
    let at = |x: f32, y: f32, z: f32| PointXYZIT {
        x,
        y,
        z,
        intensity: 0.4,
        timestamp: 0.0,
    };
    points.extend([
        at(f32::NAN, 1.0, 1.0),
        at(1.0, f32::INFINITY, 0.0),
        at(0.0, 0.0, 3.0),
        at(0.0, 0.0, -3.0),
        at(0.0, 0.0, 0.0),
        at(-5.0, 0.0, 0.0),
        at(-5.0, -0.0, 0.0),
        at(f32::NEG_INFINITY, 2.0, f32::INFINITY),
    ]);
    points
}

/// The normalizations of the device tests, each with its scan.
#[cfg(device_backend)]
fn normalization_cases() -> Vec<(
    &'static str,
    Vec<PointXYZIT>,
    pelorus_localmap::ScanNormalization,
)> {
    let scan = normalization_scan();
    let brightness = |scale| pelorus_localmap::ScanNormalization {
        scale,
        preprocessed: false,
    };
    // Synchronization hands preprocessed scans over on the raw scale.
    let raw: Vec<PointXYZIT> = scan
        .iter()
        .map(|p| PointXYZIT {
            intensity: p.intensity * 255.0,
            ..*p
        })
        .collect();
    let constant: Vec<PointXYZIT> = scan
        .iter()
        .map(|p| PointXYZIT {
            intensity: 0.5,
            ..*p
        })
        .collect();
    vec![
        ("brightness", scan.clone(), brightness(1.0)),
        ("scaled brightness", scan.clone(), brightness(2.5)),
        ("small scale", scan.clone(), brightness(0.37)),
        ("constant", constant, brightness(1.0)),
        ("empty", Vec::new(), brightness(1.0)),
        (
            "preprocessed",
            raw,
            pelorus_localmap::ScanNormalization {
                scale: 1.0,
                preprocessed: true,
            },
        ),
    ]
}

/// Relative tolerance of a device brightness normalization against the CPU,
/// zero where both compute the same operations in the same order.
///
/// A device cell sums its k positive terms in any order, so the device and
/// the CPU sum each lie within (k - 1) u of the exact sum, u = 2^-24, and
/// differ by at most 2 k u relative. The mean then adds nine cell sums and
/// divides, and the intensity adds, multiplies and divides, which rounds
/// twelve times in the same order on both. Each of those roundings of
/// slightly different inputs widens the gap by at most 2 u. k is the largest
/// cell of the scan, binned as the CPU bins it, with slack for the points
/// another arc tangent puts across a cell boundary.
#[cfg(device_backend)]
fn normalization_tolerance(
    points: &[PointXYZIT],
    normalization: pelorus_localmap::ScanNormalization,
) -> f32 {
    use pelorus_localmap::{NORMALIZATION_COLUMNS as COLS, NORMALIZATION_ROWS as ROWS};
    if normalization.preprocessed {
        return 0.0;
    }
    let mut counts = vec![0usize; COLS * ROWS];
    for p in points {
        let value = p.intensity * normalization.scale;
        if !(value.is_finite() && value > 0.0) {
            continue;
        }
        let az = p.y.atan2(p.x) / std::f32::consts::TAU + 0.5;
        let el = p.z.atan2((p.x * p.x + p.y * p.y).sqrt()) / std::f32::consts::PI + 0.5;
        let col = ((az * COLS as f32) as usize) % COLS;
        let row = ((el * ROWS as f32) as usize).min(ROWS - 1);
        counts[row * COLS + col] += 1;
    }
    let k = counts.iter().max().copied().unwrap_or(0) + 64;
    let u = f32::EPSILON / 2.0;
    (2 * k + 2 * 12) as f32 * u
}

/// Check a device normalization against the CPU reference within
/// [`normalization_tolerance`]. A point is invalid on the device exactly when
/// it is on the CPU, and positions and times stay as they are.
#[cfg(device_backend)]
fn assert_normalized_like_cpu(
    mut device: impl FnMut(&[PointXYZIT], pelorus_localmap::ScanNormalization) -> Vec<PointXYZIT>,
) {
    for (label, points, normalization) in normalization_cases() {
        let tolerance = normalization_tolerance(&points, normalization);
        let expected = cpu_scan(&points, Some(normalization));
        let actual = device(&points, normalization);
        assert_eq!(expected.len(), actual.len(), "{label}: point count");
        let mut usable = 0;
        let mut deviation = 0.0f32;
        for (i, ((e, a), p)) in expected.iter().zip(&actual).zip(&points).enumerate() {
            let bits = |p: &PointXYZIT| [p.x, p.y, p.z, p.timestamp].map(f32::to_bits);
            assert_eq!(bits(a), bits(p), "{label}: point {i} moved");
            if e.intensity.is_nan() {
                assert!(a.intensity.is_nan(), "{label}: point {i} {}", a.intensity);
                continue;
            }
            usable += 1;
            assert!(
                !a.intensity.is_nan(),
                "{label}: point {i} invalid on the device"
            );
            deviation = deviation.max((e.intensity - a.intensity).abs() / e.intensity);
            if tolerance == 0.0 {
                assert_eq!(
                    e.intensity.to_bits(),
                    a.intensity.to_bits(),
                    "{label}: point {i} {} vs {}",
                    e.intensity,
                    a.intensity
                );
            } else {
                assert!(
                    (e.intensity - a.intensity).abs() <= tolerance * e.intensity,
                    "{label}: point {i} {} vs {} beyond {tolerance}",
                    e.intensity,
                    a.intensity
                );
            }
        }
        eprintln!("{label}: relative deviation {deviation:e} within {tolerance:e}");
        if !matches!(label, "constant" | "empty") {
            assert!(usable > points.len() / 2, "{label}: {usable} usable points");
        }
    }
}

#[cfg(feature = "vulkan")]
#[test]
fn scan_normalization_vulkan_matches_cpu() {
    let _lock = VULKAN_MAP_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    if !pelorus_vulkan::is_multiresolution_available() {
        return;
    }
    let stream = pelorus_vulkan::Stream::new();
    pelorus_vulkan::cleanup_map();
    pelorus_vulkan::init_map_with_mode(
        &stream,
        40000,
        0.5,
        10.0,
        0.125,
        pelorus_vulkan::NeighborType::Neighbor26,
        true,
    );
    let mut gpu = pelorus_vulkan::VulkanIntensity::new(
        &stream,
        pelorus_localmap::IntensitySettings::default(),
        0.5,
    );
    assert_normalized_like_cpu(|points, normalization| {
        gpu.load_scan(&stream, points, Some(normalization));
        gpu.loaded_scan(&stream)
    });
    drop(gpu);
    pelorus_vulkan::cleanup_map();
}

#[cfg(feature = "metal")]
#[test]
fn scan_normalization_metal_matches_cpu() {
    let _lock = METAL_MAP_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    if !pelorus_metal::is_multiresolution_available() {
        return;
    }
    let stream = pelorus_metal::Stream::new();
    pelorus_metal::cleanup_map();
    pelorus_metal::init_map_with_mode(
        &stream,
        40000,
        0.5,
        10.0,
        0.125,
        pelorus_metal::NeighborType::Neighbor26,
        true,
    );
    let mut gpu = pelorus_metal::MetalIntensity::new(
        &stream,
        pelorus_localmap::IntensitySettings::default(),
        0.5,
    );
    assert_normalized_like_cpu(|points, normalization| {
        gpu.load_scan(&stream, points, Some(normalization));
        gpu.loaded_scan(&stream)
    });
    drop(gpu);
    pelorus_metal::cleanup_map();
}

/// Compare the image views a scan's selection reads. `tolerance` is the
/// relative deviation of the scan intensities, see [`structure_spread`].
#[cfg(any(feature = "cuda", feature = "rocm", feature = "vulkan"))]
fn assert_views_equal(
    cpu: &IVoxHashMap,
    points: &[PointXYZIT],
    pose: &Isometry3<f64>,
    backend_views: impl Fn(&[[i32; 3]]) -> Vec<Option<pelorus_localmap::ImageView>>,
    scan: usize,
    tolerance: f32,
) {
    let structure_tolerance = 1e-6 + structure_spread(tolerance);
    let settings = pelorus_localmap::IntensitySettings::default();
    let cells: Vec<[i32; 3]> =
        pelorus_localmap::IntensityCandidates::new(&settings, 0.5, points, pose)
            .cells()
            .collect();
    let views = backend_views(&cells);
    for (cell, view) in cells.iter().zip(&views) {
        let reference = cpu.intensity_view(*cell);
        match (reference, view) {
            (None, None) => {}
            (Some(r), Some(b)) => {
                assert!(
                    (r.rotation - b.rotation).norm() < 1e-9,
                    "scan {scan} cell {cell:?} rotation {} vs {}",
                    r.rotation,
                    b.rotation
                );
                assert!(
                    (r.centroid - b.centroid).norm() < 1e-9,
                    "scan {scan} cell {cell:?} centroid"
                );
                assert!(
                    (r.structure - b.structure).norm()
                        < structure_tolerance * r.structure.norm().max(1.0),
                    "scan {scan} cell {cell:?} structure {} vs {}",
                    r.structure,
                    b.structure
                );
            }
            (r, b) => panic!(
                "scan {scan} cell {cell:?} validity {} vs {}",
                r.is_some(),
                b.is_some()
            ),
        }
    }
}

/// How far the structure tensor of an image may move, relative to its norm,
/// when the scan intensities differ by at most `tolerance` relative. Scaling
/// all pixels alike moves it by 2 `tolerance`, and pixels that move apart
/// change the central differences as well. With the brightness normalized on
/// the device it moved by at most 8e-7 relative, so the bound sits at the
/// intensity tolerance, twenty times above.
#[cfg(device_backend)]
fn structure_spread(tolerance: f32) -> f64 {
    f64::from(tolerance)
}

/// How far photometric rows may move when the scan intensities differ by at
/// most `tolerance` relative, as residual and gradient bounds. Pixels average
/// intensities on the 0..255 scale. The residual subtracts two such values
/// and the gradient two per image axis over a pixel, both scaled by the
/// weight, while the Huber weight only shrinks them.
#[cfg(device_backend)]
fn row_spread(tolerance: f32) -> (f64, f64) {
    let settings = pelorus_localmap::IntensitySettings::default();
    let residual = 2.0 * 255.0 * f64::from(tolerance) * settings.weight;
    (
        residual,
        residual * std::f64::consts::SQRT_2 / settings.pixel_size,
    )
}

/// Compare selections and photometric rows of a backend with the CPU map.
#[cfg(any(feature = "cuda", feature = "rocm", feature = "vulkan"))]
fn assert_intensity_equivalent(
    cpu: &IVoxHashMap,
    cpu_images: usize,
    backend_images: usize,
    normalization: Option<pelorus_localmap::ScanNormalization>,
    backend_sample: impl Fn(&[PointXYZIT], &Isometry3<f64>) -> Vec<pelorus_localmap::IntensitySample>,
    backend_rows: impl Fn(
        &[pelorus_localmap::IntensitySample],
        &Isometry3<f64>,
    ) -> Vec<Option<pelorus_localmap::PhotometricResidual>>,
) {
    assert_eq!(cpu_images, backend_images, "image count differs");
    let (points, pose) = intensity_scene(11);
    let expected = cpu.sample_intensity(&cpu_scan(&points, normalization), &pose);
    let actual = backend_sample(&points, &pose);
    let tolerance = normalization.map_or(0.0, |n| normalization_tolerance(&points, n));
    assert!(
        !expected.is_empty(),
        "the scene selects no photometric points"
    );
    assert_eq!(expected.len(), actual.len(), "selection size differs");
    for (e, a) in expected.iter().zip(&actual) {
        assert!((e.point - a.point).norm() < 1e-9, "selected point differs");
        assert!(
            (e.intensity - a.intensity).abs() <= f64::from(tolerance) * e.intensity,
            "intensity {} vs {}",
            e.intensity,
            a.intensity
        );
    }
    // Rows at a pose the filter would try during its iterations.
    let moved = Isometry3::new(
        pose.translation.vector + nalgebra::Vector3::new(0.013, -0.007, 0.002),
        pose.rotation.scaled_axis() + nalgebra::Vector3::new(0.0, 0.0, 0.003),
    );
    let rows = backend_rows(&expected, &moved);
    let (residual_spread, gradient_spread) = row_spread(tolerance);
    let residual_tolerance = 1e-6 + residual_spread;
    let gradient_tolerance = 1e-6 + gradient_spread;
    let mut compared = 0;
    for (sample, row) in expected.iter().zip(&rows) {
        let world = (moved * sample.point).coords;
        let reference = cpu.photometric_row(&world, sample);
        match (reference, row) {
            (None, None) => {}
            (Some(r), Some(b)) => {
                compared += 1;
                assert!(
                    (r.residual - b.residual).abs() < residual_tolerance,
                    "residual {} vs {}",
                    r.residual,
                    b.residual
                );
                assert!(
                    (r.gradient - b.gradient).norm()
                        < gradient_tolerance * r.gradient.norm().max(1.0),
                    "gradient {:?} vs {:?}",
                    r.gradient,
                    b.gradient
                );
            }
            (r, b) => panic!("row validity differs: {r:?} vs {b:?}"),
        }
    }
    assert!(compared > 100, "too few rows compared: {compared}");
}

#[cfg(feature = "vulkan")]
#[test]
fn intensity_vulkan_matches_cpu() {
    let _lock = VULKAN_MAP_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    if !pelorus_vulkan::is_multiresolution_available() {
        return;
    }
    let stream = pelorus_vulkan::Stream::new();
    // A full pool, then one small enough to evict, then the brightness
    // normalized on the device.
    for (max_images, normalization) in INTENSITY_CASES {
        pelorus_vulkan::cleanup_map();
        pelorus_vulkan::init_map_with_mode(
            &stream,
            40000,
            0.5,
            10.0,
            0.125,
            pelorus_vulkan::NeighborType::Neighbor26,
            true,
        );
        let mut cpu = intensity_cpu_map(max_images);
        let mut gpu = pelorus_vulkan::VulkanIntensity::new(
            &stream,
            pelorus_localmap::IntensitySettings {
                max_images,
                min_incidence_deg: 2.0,
                ..Default::default()
            },
            0.5,
        );
        for scan in 0..10 {
            let (points, pose) = intensity_scene(scan);
            cpu.add(&points, &pose, scan);
            cpu.integrate_intensity(&cpu_scan(&points, normalization), &pose);
            let buffer = pelorus_vulkan::VulkanBuffer::from_cloud(&stream, &points);
            pelorus_vulkan::add_to_map(
                &stream,
                &buffer,
                &pose.translation.vector.into(),
                &pose.rotation.into(),
                scan,
            );
            gpu.load_scan(&stream, &points, normalization);
            gpu.integrate(&stream, &points, &pose, scan);
            assert_eq!(
                cpu.intensity_image_count(),
                gpu.image_count(),
                "scan {scan}"
            );
            let views = std::cell::RefCell::new(&mut gpu);
            assert_views_equal(
                &cpu,
                &points,
                &pose,
                |cells| views.borrow_mut().views(&stream, cells),
                scan,
                normalization.map_or(0.0, |n| normalization_tolerance(&points, n)),
            );
        }
        let gpu_images = gpu.image_count();
        let gpu = std::cell::RefCell::new(gpu);
        assert_intensity_equivalent(
            &cpu,
            cpu.intensity_image_count(),
            gpu_images,
            normalization,
            |points, pose| {
                let mut gpu = gpu.borrow_mut();
                gpu.load_scan(&stream, points, normalization);
                gpu.sample(&stream, points, pose)
            },
            |samples, pose| gpu.borrow_mut().rows(&stream, samples, pose),
        );
        drop(gpu);
        pelorus_vulkan::cleanup_map();
    }
}

/// The scene of [`intensity_scene`] with up to a millimetre of range noise per
/// axis, as real scans have. The noise-free scene holds voxels whose points
/// lie on one line. Their two smallest covariance eigenvalues are equal up to
/// rounding, so the image frame depends on the rounding of the arithmetic, and
/// only backends with the same double precision arithmetic as the CPU agree.
#[cfg(feature = "metal")]
fn noisy_intensity_scene(scan: usize) -> (Vec<PointXYZIT>, Isometry3<f64>) {
    let (mut points, pose) = intensity_scene(scan);
    let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ scan as u64;
    let mut noise = || {
        // SplitMix64 to a value in -1..1.
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 * 0.001
    };
    for point in &mut points {
        point.x += noise();
        point.y += noise();
        point.z += noise();
    }
    (points, pose)
}

/// Largest deviations of the Metal images from the CPU images.
#[cfg(feature = "metal")]
#[derive(Debug, Default)]
struct MetalIntensityDeviation {
    rotation: f64,
    centroid: f64,
    /// Relative to the structure tensor norm, at least one.
    structure: f64,
    residual: f64,
    /// Relative to the gradient norm, at least one.
    gradient: f64,
    rows: usize,
}

#[cfg(feature = "metal")]
impl MetalIntensityDeviation {
    fn views(
        &mut self,
        cpu: &IVoxHashMap,
        cells: &[[i32; 3]],
        views: &[Option<pelorus_localmap::ImageView>],
        scan: usize,
    ) {
        for (cell, view) in cells.iter().zip(views) {
            match (cpu.intensity_view(*cell), view) {
                (None, None) => {}
                (Some(r), Some(b)) => {
                    self.rotation = self.rotation.max((r.rotation - b.rotation).norm());
                    self.centroid = self.centroid.max((r.centroid - b.centroid).norm());
                    self.structure = self
                        .structure
                        .max((r.structure - b.structure).norm() / r.structure.norm().max(1.0));
                }
                (r, b) => panic!(
                    "scan {scan} cell {cell:?} validity {} vs {}",
                    r.is_some(),
                    b.is_some()
                ),
            }
        }
    }

    fn rows(
        &mut self,
        cpu: &IVoxHashMap,
        samples: &[pelorus_localmap::IntensitySample],
        pose: &Isometry3<f64>,
        rows: &[Option<pelorus_localmap::PhotometricResidual>],
    ) {
        for (sample, row) in samples.iter().zip(rows) {
            let world = (pose * sample.point).coords;
            match (cpu.photometric_row(&world, sample), row) {
                (None, None) => {}
                (Some(r), Some(b)) => {
                    self.rows += 1;
                    self.residual = self.residual.max((r.residual - b.residual).abs());
                    self.gradient = self
                        .gradient
                        .max((r.gradient - b.gradient).norm() / r.gradient.norm().max(1.0));
                }
                (r, b) => panic!("row validity differs: {r:?} vs {b:?}"),
            }
        }
    }

    /// Metal runs the images in single precision in voxel-local coordinates,
    /// with float-float point sums and a float-float refinement of the plane
    /// normal. On the noisy scene that leaves the frames at the rounding of
    /// their single precision storage (measured 2e-7), centroids and structure
    /// tensors at double precision (2e-14), the same pixels, and rows whose
    /// single precision sampling differs by 2e-7 m in the residual and 3e-6
    /// relative in the gradient. The bounds sit ten times above that, plus
    /// the [`row_spread`] of scan intensities that differ by `tolerance`.
    fn check(&self, tolerance: f32) {
        eprintln!("Metal intensity deviation from the CPU: {self:?}");
        let (residual_spread, gradient_spread) = row_spread(tolerance);
        assert!(self.rotation < 2e-6, "rotation {}", self.rotation);
        assert!(self.centroid < 1e-12, "centroid {}", self.centroid);
        assert!(
            self.structure < 1e-12 + structure_spread(tolerance),
            "structure {}",
            self.structure
        );
        assert!(
            self.residual < 2e-6 + residual_spread,
            "residual {}",
            self.residual
        );
        assert!(
            self.gradient < 3e-5 + gradient_spread,
            "gradient {}",
            self.gradient
        );
        assert!(self.rows > 100, "too few rows compared: {}", self.rows);
    }
}

#[cfg(feature = "metal")]
#[test]
fn intensity_metal_matches_cpu() {
    let _lock = METAL_MAP_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    if !pelorus_metal::is_multiresolution_available() {
        return;
    }
    let stream = pelorus_metal::Stream::new();
    let settings = pelorus_localmap::IntensitySettings::default();
    // A full pool, then one small enough to evict, then the brightness
    // normalized on the device.
    for (max_images, normalization) in INTENSITY_CASES {
        pelorus_metal::cleanup_map();
        pelorus_metal::init_map_with_mode(
            &stream,
            40000,
            0.5,
            10.0,
            0.125,
            pelorus_metal::NeighborType::Neighbor26,
            true,
        );
        let mut cpu = intensity_cpu_map(max_images);
        let mut gpu = pelorus_metal::MetalIntensity::new(
            &stream,
            pelorus_localmap::IntensitySettings {
                max_images,
                min_incidence_deg: 2.0,
                ..Default::default()
            },
            0.5,
        );
        let mut deviation = MetalIntensityDeviation::default();
        for scan in 0..10 {
            let (points, pose) = noisy_intensity_scene(scan);
            cpu.add(&points, &pose, scan);
            cpu.integrate_intensity(&cpu_scan(&points, normalization), &pose);
            let buffer = pelorus_metal::MetalBuffer::from_cloud(&stream, &points);
            pelorus_metal::add_to_map(
                &stream,
                &buffer,
                &pose.translation.vector.into(),
                &pose.rotation.into(),
                scan,
            );
            gpu.load_scan(&stream, &points, normalization);
            gpu.integrate(&stream, &points, &pose, scan);
            assert_eq!(
                cpu.intensity_image_count(),
                gpu.image_count(),
                "scan {scan}"
            );
            let cells: Vec<[i32; 3]> =
                pelorus_localmap::IntensityCandidates::new(&settings, 0.5, &points, &pose)
                    .cells()
                    .collect();
            let views = gpu.views(&stream, &cells);
            deviation.views(&cpu, &cells, &views, scan);
        }
        // Selection reads the views. A different voxel choice is a real
        // difference, not rounding.
        let (points, pose) = noisy_intensity_scene(11);
        let expected = cpu.sample_intensity(&cpu_scan(&points, normalization), &pose);
        gpu.load_scan(&stream, &points, normalization);
        let actual = gpu.sample(&stream, &points, &pose);
        let tolerance = normalization.map_or(0.0, |n| normalization_tolerance(&points, n));
        assert!(
            !expected.is_empty(),
            "the scene selects no photometric points"
        );
        assert_eq!(expected.len(), actual.len(), "selection size differs");
        for (e, a) in expected.iter().zip(&actual) {
            assert!((e.point - a.point).norm() < 1e-9, "selected point differs");
            assert!(
                (e.intensity - a.intensity).abs() <= f64::from(tolerance) * e.intensity,
                "intensity {} vs {}",
                e.intensity,
                a.intensity
            );
        }
        // Rows at a pose the filter would try during its iterations.
        let moved = Isometry3::new(
            pose.translation.vector + nalgebra::Vector3::new(0.013, -0.007, 0.002),
            pose.rotation.scaled_axis() + nalgebra::Vector3::new(0.0, 0.0, 0.003),
        );
        let rows = gpu.rows(&stream, &expected, &moved);
        deviation.rows(&cpu, &expected, &moved, &rows);
        deviation.check(tolerance);
        drop(gpu);
        pelorus_metal::cleanup_map();
    }
}

/// The tests of CUDA and ROCm, whose crates have the same API under their own
/// names.
#[cfg(any(feature = "cuda", feature = "rocm"))]
macro_rules! cuda_api_tests {
    (
        $name:literal,
        $krate:ident,
        $variant:ident,
        $buffer:ident,
        $intensity:ident,
        $copy:ident,
        $planes:ident,
        $mutex:ident
    ) => {
        use super::*;

        #[test]
        fn test_planes_direct_equivalency() {
            use ros_pointcloud2::points::{PointXYZ, PointXYZINormal};
            let _lock = $mutex.lock().unwrap();
            let resolution = 0.5_f32;
            let map_cloud = create_simple_cloud();
            let query_cloud = create_complex_cloud();

            let mut cpu_map =
                pelorus_localmap::IVoxHashMap::new(resolution, 10000, IVoxNearbyType::Nearby26, 0.1);
            cpu_map.add(&map_cloud, &Isometry3::identity(), 1);

            let mut cpu_planes: Vec<PointXYZINormal> = Vec::new();
            for pt in &query_cloud {
                let q = PointXYZ::new(pt.x, pt.y, pt.z);
                if let Some(plane) = cpu_map.plane_fit_from_distributions(&q) {
                    let pd2 = plane[0] * pt.x + plane[1] * pt.y + plane[2] * pt.z + plane[3];
                    let l2_sq = pt.x * pt.x + pt.y * pt.y + pt.z * pt.z;
                    let s = 1.0_f32 - 0.9 * pd2.abs() / l2_sq.max(1e-9_f32).sqrt().sqrt();
                    if s > 0.9 {
                        cpu_planes.push(PointXYZINormal::new(
                            pt.x, pt.y, pt.z, plane[3], plane[0], plane[1], plane[2],
                        ));
                    }
                }
            }

            let stream = $krate::Stream::new();
            $krate::init_map(
                &stream,
                10000,
                resolution,
                0.1,
                resolution / 4.0,
                $krate::NeighborType::Neighbor26,
            );

            let gpu_map_cloud: LocatedBufferView<PointXYZIT> =
                LocatedBufferView::$copy(&stream, &map_cloud);
            let LocatedBufferView::$variant {
                buffer: ref map_buf,
            } = gpu_map_cloud
            else {
                unreachable!()
            };
            $krate::add_to_map(
                &stream,
                map_buf,
                &$krate::Vector3::new(0.0, 0.0, 0.0),
                &$krate::Quaternion::default(),
                1,
            );

            let gpu_query_cloud: LocatedBufferView<PointXYZIT> =
                LocatedBufferView::$copy(&stream, &query_cloud);
            let LocatedBufferView::$variant {
                buffer: ref query_buf,
            } = gpu_query_cloud
            else {
                unreachable!()
            };

            let mut device_planes_out: Vec<PointXYZINormal> =
                vec![PointXYZINormal::default(); query_cloud.len()];
            let mut device_planes_gpu = $krate::$buffer::new(
                &stream,
                std::mem::size_of::<PointXYZINormal>(),
                query_cloud.len(),
            );
            $krate::$planes(
                &stream,
                query_buf,
                &$krate::Pose {
                    position: $krate::Vector3::new(0.0, 0.0, 0.0),
                    orientation: $krate::Quaternion::default(),
                },
                &$krate::Pose {
                    position: $krate::Vector3::new(0.0, 0.0, 0.0),
                    orientation: $krate::Quaternion::default(),
                },
                &mut device_planes_out,
                &mut device_planes_gpu,
            );
            $krate::cleanup_map();

            assert_eq!(
                cpu_planes.len(),
                device_planes_out.len(),
                concat!("Different number of valid planes: CPU={} ", $name, "={}"),
                cpu_planes.len(),
                device_planes_out.len()
            );

            let sort_key = |p: &PointXYZINormal| {
                (
                    (p.x * 1000.0) as i32,
                    (p.y * 1000.0) as i32,
                    (p.z * 1000.0) as i32,
                )
            };
            let mut cpu_sorted = cpu_planes.clone();
            let mut device_sorted = device_planes_out.clone();
            cpu_sorted.sort_by_key(&sort_key);
            device_sorted.sort_by_key(&sort_key);

            let tol = 1e-6_f32;
            for (c, g) in cpu_sorted.iter().zip(device_sorted.iter()) {
                let max_diff = (c.normal_x - g.normal_x)
                    .abs()
                    .max((c.normal_y - g.normal_y).abs())
                    .max((c.normal_z - g.normal_z).abs())
                    .max((c.intensity - g.intensity).abs());
                assert!(
                    max_diff < tol,
                    concat!("Plane mismatch at ({},{},{}): CPU=({:.4},{:.4},{:.4},{:.4}) ", $name, "=({:.4},{:.4},{:.4},{:.4}) diff={:.2e}"),
                    c.x,
                    c.y,
                    c.z,
                    c.normal_x,
                    c.normal_y,
                    c.normal_z,
                    c.intensity,
                    g.normal_x,
                    g.normal_y,
                    g.normal_z,
                    g.intensity,
                    max_diff
                );
            }
        }

        #[test]
        fn test_planes_after_voxel_update() {
            use ros_pointcloud2::points::{PointXYZ, PointXYZINormal};
            let _lock = $mutex.lock().unwrap();
            let resolution = 0.5_f32;
            let map_cloud = create_simple_cloud();

            let mut cpu_map =
                pelorus_localmap::IVoxHashMap::new(resolution, 10000, IVoxNearbyType::Nearby26, 0.1);
            cpu_map.add(&map_cloud, &Isometry3::identity(), 1);
            cpu_map.add(&map_cloud, &Isometry3::identity(), 2);

            let mut cpu_planes: Vec<PointXYZINormal> = Vec::new();
            for pt in &map_cloud {
                let q = PointXYZ::new(pt.x, pt.y, pt.z);
                if let Some(plane) = cpu_map.plane_fit_from_distributions(&q) {
                    let pd2 = plane[0] * pt.x + plane[1] * pt.y + plane[2] * pt.z + plane[3];
                    let l2_sq = pt.x * pt.x + pt.y * pt.y + pt.z * pt.z;
                    let s = 1.0_f32 - 0.9 * pd2.abs() / l2_sq.max(1e-9_f32).sqrt().sqrt();
                    if s > 0.9 {
                        cpu_planes.push(PointXYZINormal::new(
                            pt.x, pt.y, pt.z, plane[3], plane[0], plane[1], plane[2],
                        ));
                    }
                }
            }

            let stream = $krate::Stream::new();
            $krate::init_map(
                &stream,
                10000,
                resolution,
                0.1,
                resolution / 4.0,
                $krate::NeighborType::Neighbor26,
            );

            let gpu_cloud: LocatedBufferView<PointXYZIT> =
                LocatedBufferView::$copy(&stream, &map_cloud);
            let LocatedBufferView::$variant {
                buffer: ref cloud_buf,
            } = gpu_cloud
            else {
                unreachable!()
            };

            let zero_t = $krate::Vector3::new(0.0, 0.0, 0.0);
            let identity_q = $krate::Quaternion::default();
            $krate::add_to_map(&stream, cloud_buf, &zero_t, &identity_q, 1);
            $krate::add_to_map(&stream, cloud_buf, &zero_t, &identity_q, 2);

            let mut device_out: Vec<PointXYZINormal> = vec![PointXYZINormal::default(); map_cloud.len()];
            let mut device_gpu_out = $krate::$buffer::new(
                &stream,
                std::mem::size_of::<PointXYZINormal>(),
                map_cloud.len(),
            );
            $krate::$planes(
                &stream,
                cloud_buf,
                &$krate::Pose {
                    position: zero_t,
                    orientation: identity_q,
                },
                &$krate::Pose {
                    position: zero_t,
                    orientation: identity_q,
                },
                &mut device_out,
                &mut device_gpu_out,
            );
            $krate::cleanup_map();

            assert_eq!(
                cpu_planes.len(),
                device_out.len(),
                concat!("After voxel update: different plane count CPU={} ", $name, "={}"),
                cpu_planes.len(),
                device_out.len()
            );

            let sort_key = |p: &PointXYZINormal| {
                (
                    (p.x * 1000.0) as i32,
                    (p.y * 1000.0) as i32,
                    (p.z * 1000.0) as i32,
                )
            };
            let mut cpu_sorted = cpu_planes.clone();
            let mut device_sorted = device_out.clone();
            cpu_sorted.sort_by_key(&sort_key);
            device_sorted.sort_by_key(&sort_key);

            let tol = 1e-6_f32;
            for (c, g) in cpu_sorted.iter().zip(device_sorted.iter()) {
                let d = (c.normal_x - g.normal_x)
                    .abs()
                    .max((c.normal_y - g.normal_y).abs())
                    .max((c.normal_z - g.normal_z).abs())
                    .max((c.intensity - g.intensity).abs());
                assert!(
                    d < tol,
                    concat!("After update — mismatch at ({:.2},{:.2},{:.2}): CPU=({:.4},{:.4},{:.4},{:.4}) ", $name, "=({:.4},{:.4},{:.4},{:.4}) diff={:.2e}"),
                    c.x,
                    c.y,
                    c.z,
                    c.normal_x,
                    c.normal_y,
                    c.normal_z,
                    c.intensity,
                    g.normal_x,
                    g.normal_y,
                    g.normal_z,
                    g.intensity,
                    d
                );
            }
        }

        #[test]
        fn test_lru_eviction_equivalency() {
            let _lock = $mutex.lock().unwrap();
            let resolution = 0.5_f32;
            let capacity = 4;
            let point = |x: f32| PointXYZIT {
                x,
                y: 0.0,
                z: 0.0,
                intensity: 1.0,
                timestamp: 0.0,
            };

            // Fill the map with different point counts so the eviction ratios are
            // distinct after updating only the first voxel.
            let initial_cloud = vec![
                point(0.0),
                point(2.0),
                point(2.0),
                point(4.0),
                point(4.0),
                point(4.0),
                point(6.0),
                point(6.0),
                point(6.0),
                point(6.0),
            ];
            let update_cloud = vec![point(0.0)];
            let eviction_cloud = vec![point(8.0)];

            let mut cpu_map =
                pelorus_localmap::IVoxHashMap::new(resolution, capacity, IVoxNearbyType::Nearby26, 0.1);
            cpu_map.add(&initial_cloud, &Isometry3::identity(), 1);
            cpu_map.add(&update_cloud, &Isometry3::identity(), 2);
            cpu_map.add(&eviction_cloud, &Isometry3::identity(), 3);
            let mut cpu_map_points = cpu_map.get_entire_map();

            let stream = $krate::Stream::new();
            $krate::init_map(
                &stream,
                capacity,
                resolution,
                0.1,
                resolution / 4.0,
                $krate::NeighborType::Neighbor26,
            );
            let zero_t = $krate::Vector3::new(0.0, 0.0, 0.0);
            let identity_q = $krate::Quaternion::default();

            for (scan_id, cloud) in [
                (1, &initial_cloud),
                (2, &update_cloud),
                (3, &eviction_cloud),
            ] {
                let gpu_cloud: LocatedBufferView<PointXYZIT> =
                    LocatedBufferView::$copy(&stream, cloud);
                let LocatedBufferView::$variant { buffer } = &gpu_cloud else {
                    unreachable!()
                };
                $krate::add_to_map(&stream, buffer, &zero_t, &identity_q, scan_id);
                stream.sync();
            }
            let mut device_map_points = $krate::get_map();
            $krate::cleanup_map();

            cpu_map_points.sort_by(|a, b| a.x.total_cmp(&b.x));
            device_map_points.sort_by(|a, b| a.x.total_cmp(&b.x));

            assert_eq!(cpu_map_points.len(), device_map_points.len());
            for (cpu, device) in cpu_map_points.iter().zip(device_map_points.iter()) {
                assert!(
                    (cpu - device).norm() < 1e-6,
                    "LRU map mismatch: CPU={:?}, {}={:?}",
                    cpu,
                    $name,
                    device
                );
            }
        }

        #[test]
        fn test_capacity_crossing_does_not_reuse_empty_slot() {
            let _lock = $mutex.lock().unwrap_or_else(|e| e.into_inner());
            let resolution = 0.5_f32;
            let capacity = 4;
            let point = |x: f32| PointXYZIT {
                x,
                y: 0.0,
                z: 0.0,
                intensity: 1.0,
                timestamp: 0.0,
            };

            // Start below capacity, then add enough new voxels in one scan to fill the
            // remaining slots and require an eviction. Empty slots must not also occur
            // at the front of the LRU victim order for that scan.
            let partial_cloud = vec![point(0.0), point(2.0), point(2.0)];
            let crossing_cloud = vec![point(4.0), point(6.0), point(8.0)];

            let mut cpu_map =
                pelorus_localmap::IVoxHashMap::new(resolution, capacity, IVoxNearbyType::Nearby26, 0.1);
            cpu_map.add(&partial_cloud, &Isometry3::identity(), 1);
            cpu_map.add(&crossing_cloud, &Isometry3::identity(), 2);
            let mut cpu_map_points = cpu_map.get_entire_map();

            let stream = $krate::Stream::new();
            $krate::init_map(
                &stream,
                capacity,
                resolution,
                0.1,
                resolution / 4.0,
                $krate::NeighborType::Neighbor26,
            );
            let zero_t = $krate::Vector3::new(0.0, 0.0, 0.0);
            let identity_q = $krate::Quaternion::default();

            for (scan_id, cloud) in [(1, &partial_cloud), (2, &crossing_cloud)] {
                let gpu_cloud: LocatedBufferView<PointXYZIT> =
                    LocatedBufferView::$copy(&stream, cloud);
                let LocatedBufferView::$variant { buffer } = &gpu_cloud else {
                    unreachable!()
                };
                $krate::add_to_map(&stream, buffer, &zero_t, &identity_q, scan_id);
                stream.sync();
            }
            let mut device_map_points = $krate::get_map();
            $krate::cleanup_map();

            cpu_map_points.sort_by(|a, b| a.x.total_cmp(&b.x));
            device_map_points.sort_by(|a, b| a.x.total_cmp(&b.x));

            assert_eq!(cpu_map_points.len(), device_map_points.len());
            for (cpu, device) in cpu_map_points.iter().zip(device_map_points.iter()) {
                assert!(
                    (cpu - device).norm() < 1e-6,
                    "capacity-crossing map mismatch: CPU={:?}, {}={:?}",
                    cpu,
                    $name,
                    device
                );
            }
        }

        #[test]
        fn multiresolution_matches_cpu_geometry_and_capacity() {
            use ros_pointcloud2::points::{PointXYZ, PointXYZINormal};
            let _lock = $mutex.lock().unwrap_or_else(|e| e.into_inner());
            let stream = $krate::Stream::new();
            let t = $krate::Vector3::new(0.0, 0.0, 0.0);
            let q = $krate::Quaternion::default();
            let point = |x, y, z| PointXYZIT {
                x,
                y,
                z,
                ..Default::default()
            };
            // Dense tilted surface, negative coordinates, a sparse plane, and a corner.
            let mut cloud = Vec::new();
            for x in -20..=20 {
                for y in -20..=20 {
                    let (x, y) = (x as f32 * 0.08 + 0.031, y as f32 * 0.08 + 0.017);
                    cloud.push(point(x, y, 0.07 * x + 0.03 * y));
                    cloud.push(point(0.0, x, y.abs()));
                }
            }
            for x in -4..=4 {
                for y in -4..=4 {
                    cloud.push(point(10.03 + x as f32 * 0.6, y as f32 * 0.6, 0.1));
                }
            }
            cloud.push(point(f32::NAN, 0.0, 0.0));
            let queries = vec![
                point(-1.0, -0.3, -0.07),
                point(1.0, 0.3, 0.08),
                point(10.03, 0.0, 0.11),
                point(0.01, 0.8, 0.9),
                point(100.0, 100.0, 100.0),
                point(f32::NAN, 0.0, 0.0),
            ];
            // A non-power-of-two budget also tests per-level remainders and eviction.
            for capacity in [12003, 37] {
                $krate::cleanup_map();
                $krate::init_multiresolution_map(&stream, capacity, 0.5, 10.0);
                assert_eq!($krate::get_map_capacity() as usize, capacity);
                assert_eq!($krate::get_map_size(), 0);
                let input = $krate::$buffer::from_cloud(&stream, &queries);
                let mut output = $krate::$buffer::new(
                    &stream,
                    std::mem::size_of::<PointXYZINormal>(),
                    queries.len(),
                );
                let mut gpu = vec![PointXYZINormal::default(); queries.len()];
                $krate::$planes(
                    &stream,
                    &input,
                    &$krate::Pose {
                        position: t,
                        orientation: q,
                    },
                    &$krate::Pose {
                        position: t,
                        orientation: q,
                    },
                    &mut gpu,
                    &mut output,
                );
                assert!(gpu.is_empty(), "empty multiresolution map produced planes");
                // Force scratch growth on a batch that contributes no cells. Neither
                // an empty update nor an all-invalid update may alter stored statistics.
                let invalid = vec![point(f32::NAN, 0.0, 0.0); 8193];
                let mut invalid = $krate::$buffer::from_cloud(&stream, &invalid);
                let mut cpu = IVoxHashMap::new(0.5, capacity, IVoxNearbyType::Nearby26, 10.0);
                cpu.enable_multiresolution(capacity, 10.0);
                for scan in 1..=3 {
                    let translated: Vec<_> = cloud
                        .iter()
                        .map(|p| point(p.x, p.y, p.z + scan as f32 * 0.001))
                        .collect();
                    cpu.add(&translated, &Isometry3::identity(), scan);
                    let buffer = $krate::$buffer::from_cloud(&stream, &translated);
                    $krate::add_to_map(&stream, &buffer, &t, &q, scan);
                    assert!($krate::get_map_size() as usize <= capacity);
                    let before = $krate::get_map();
                    invalid.n = 0;
                    $krate::add_to_map(&stream, &invalid, &t, &q, scan + 100);
                    invalid.n = 8193;
                    $krate::add_to_map(&stream, &invalid, &t, &q, scan + 100);
                    assert_eq!(before, $krate::get_map());
                }
                let mut a = cpu.get_entire_map();
                let mut b = $krate::get_map();
                let sort = |a: &nalgebra::Point3<f32>, b: &nalgebra::Point3<f32>| {
                    a.x.total_cmp(&b.x)
                        .then(a.y.total_cmp(&b.y))
                        .then(a.z.total_cmp(&b.z))
                };
                a.sort_by(sort);
                b.sort_by(sort);
                assert_eq!(a.len(), b.len(), "base-level capacity mismatch");
                // Float rounding may reorder means with nearly identical x values.
                for a in &a {
                    let (index, distance) = b
                        .iter()
                        .enumerate()
                        .map(|(i, b)| (i, (a - b).norm()))
                        .min_by(|a, b| a.1.total_cmp(&b.1))
                        .unwrap();
                    let nearest = b.swap_remove(index);
                    assert!(
                        distance < 2e-5,
                        "map mean mismatch {a:?} {nearest:?} ({distance}) at capacity {capacity}"
                    );
                }
                let input = $krate::$buffer::from_cloud(&stream, &queries);
                let mut output = $krate::$buffer::new(
                    &stream,
                    std::mem::size_of::<PointXYZINormal>(),
                    queries.len(),
                );
                let mut gpu = vec![PointXYZINormal::default(); queries.len()];
                $krate::$planes(
                    &stream,
                    &input,
                    &$krate::Pose {
                        position: t,
                        orientation: q,
                    },
                    &$krate::Pose {
                        position: t,
                        orientation: q,
                    },
                    &mut gpu,
                    &mut output,
                );
                let expected: Vec<_> = queries
                    .iter()
                    .filter_map(|p| {
                        let plane = cpu.plane_fit_from_distributions(&PointXYZ::new(p.x, p.y, p.z))?;
                        let d = plane[0] * p.x + plane[1] * p.y + plane[2] * p.z + plane[3];
                        let range = (p.x * p.x + p.y * p.y + p.z * p.z).max(1e-9).sqrt().sqrt();
                        (1.0 - 0.9 * d.abs() / range > 0.9).then_some((p, plane))
                    })
                    .collect();
                assert_eq!(
                    expected.len(),
                    gpu.len(),
                    "correspondence membership differs at capacity {capacity}"
                );
                for ((p, plane), g) in expected.iter().zip(&gpu) {
                    assert_eq!([p.x, p.y, p.z], [g.x, g.y, g.z]);
                    let dot = plane[0] * g.normal_x + plane[1] * g.normal_y + plane[2] * g.normal_z;
                    assert!(dot.abs() > 0.99999, "normal differs: {plane:?}, {g:?}");
                    assert!((plane[3] - dot.signum() * g.intensity).abs() < 1e-4);
                }
                $krate::cleanup_map();
                assert_eq!($krate::get_map_size(), 0);
            }
        }

        #[test]
        fn scan_normalization_matches_cpu() {
            let _lock = $mutex.lock().unwrap_or_else(|e| e.into_inner());
            let stream = $krate::Stream::new();
            $krate::cleanup_map();
            $krate::init_multiresolution_map(&stream, 40000, 0.5, 10.0);
            let gpu = $krate::$intensity::new(
                &stream,
                pelorus_localmap::IntensitySettings::default(),
                0.5,
            );
            assert_normalized_like_cpu(|points, normalization| {
                gpu.load_scan(&stream, points, Some(normalization));
                gpu.loaded_scan(&stream)
            });
            drop(gpu);
            $krate::cleanup_map();
        }

        #[test]
        fn intensity_matches_cpu() {
            let _lock = $mutex.lock().unwrap_or_else(|e| e.into_inner());
            let stream = $krate::Stream::new();
            // A full pool, then one small enough to evict, then the brightness
            // normalized on the device.
            for (max_images, normalization) in INTENSITY_CASES {
                $krate::cleanup_map();
                $krate::init_multiresolution_map(&stream, 40000, 0.5, 10.0);
                let mut cpu = intensity_cpu_map(max_images);
                let mut gpu = $krate::$intensity::new(
                    &stream,
                    pelorus_localmap::IntensitySettings {
                        max_images,
                        min_incidence_deg: 2.0,
                        ..Default::default()
                    },
                    0.5,
                );
                for scan in 0..10 {
                    let (points, pose) = intensity_scene(scan);
                    cpu.add(&points, &pose, scan);
                    cpu.integrate_intensity(&cpu_scan(&points, normalization), &pose);
                    let buffer = $krate::$buffer::from_cloud(&stream, &points);
                    $krate::add_to_map(
                        &stream,
                        &buffer,
                        &pose.translation.vector.into(),
                        &pose.rotation.into(),
                        scan,
                    );
                    gpu.load_scan(&stream, &points, normalization);
                    gpu.integrate(&stream, &points, &pose, scan);
                    assert_eq!(
                        cpu.intensity_image_count(),
                        gpu.image_count(),
                        "scan {scan}"
                    );
                    assert_views_equal(
                        &cpu,
                        &points,
                        &pose,
                        |cells| gpu.views(&stream, cells),
                        scan,
                        normalization.map_or(0.0, |n| normalization_tolerance(&points, n)),
                    );
                }
                assert_intensity_equivalent(
                    &cpu,
                    cpu.intensity_image_count(),
                    gpu.image_count(),
                    normalization,
                    |points, pose| {
                        gpu.load_scan(&stream, points, normalization);
                        gpu.sample(&stream, points, pose)
                    },
                    |samples, pose| gpu.rows(&stream, samples, pose),
                );
                $krate::cleanup_map();
            }
        }
    };
}

#[cfg(feature = "cuda")]
mod cuda {
    cuda_api_tests!(
        "CUDA",
        pelorus_cuda,
        Cuda,
        CudaBuffer,
        CudaIntensity,
        copy_from_slice_cuda,
        planes_cuda,
        CUDA_MAP_MUTEX
    );
}

#[cfg(feature = "rocm")]
mod rocm {
    cuda_api_tests!(
        "ROCm",
        pelorus_rocm,
        Rocm,
        RocmBuffer,
        RocmIntensity,
        copy_from_slice_rocm,
        planes_rocm,
        ROCM_MAP_MUTEX
    );
}
