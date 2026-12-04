use crate::{Stream, ffi};
use pelorus_localmap::{
    DeviceHeightObservation, DeviceHeightPixel, DeviceHeightQuery, DeviceHeightTile, HeightGridMap,
};
use std::ffi::c_void;

/// Resident CUDA pixels for the height-only map.
pub struct CudaHeightGrid {
    stream: Stream,
    grid: *mut c_void,
    host_queries: bool,
}

// The C ABI activates the stream's context on the calling thread. Exclusive
// access guards the transfers and any borrow of the pinned host cache.
unsafe impl Send for CudaHeightGrid {}

impl CudaHeightGrid {
    pub fn new(stream: Stream, host_queries: bool) -> Self {
        let grid = unsafe {
            ffi::cupcl_create_height_grid(
                stream.stream.raw,
                HeightGridMap::DEVICE_TILES as u32,
                host_queries,
            )
        };
        Self {
            stream,
            grid,
            host_queries,
        }
    }

    pub fn update(
        &mut self,
        tiles: &[DeviceHeightTile],
        points: &[DeviceHeightObservation],
        scan: u32,
    ) {
        if tiles.is_empty() {
            return;
        }
        let mut used = [false; HeightGridMap::DEVICE_TILES];
        for tile in tiles {
            assert!((tile.slot as usize) < used.len());
            assert!(!std::mem::replace(&mut used[tile.slot as usize], true));
            assert!(tile.start <= tile.end && tile.end as usize <= points.len());
        }
        unsafe {
            ffi::cupcl_update_height_grid(
                self.stream.stream.raw,
                self.grid,
                tiles.as_ptr().cast(),
                tiles.len() as u32,
                points.as_ptr().cast(),
                points
                    .len()
                    .try_into()
                    .expect("too many height observations"),
                scan,
            );
        }
    }

    pub fn uses_host_queries(&self) -> bool {
        self.host_queries
    }

    pub fn host_pixels(&mut self) -> Option<&[DeviceHeightPixel]> {
        self.host_queries.then(|| unsafe {
            let pixels = ffi::cupcl_height_grid_host_pixels(self.stream.stream.raw, self.grid);
            std::slice::from_raw_parts(
                pixels.cast(),
                HeightGridMap::DEVICE_TILES * HeightGridMap::PIXELS_PER_TILE,
            )
        })
    }

    pub fn query(&mut self, queries: &[DeviceHeightQuery], output: &mut Vec<[f32; 4]>) {
        output.resize(queries.len(), [0.0; 4]);
        if queries.is_empty() {
            return;
        }
        unsafe {
            ffi::cupcl_query_height_grid(
                self.stream.stream.raw,
                self.grid,
                queries.as_ptr().cast(),
                queries.len().try_into().expect("too many height queries"),
                output.as_mut_ptr().cast(),
            )
        }
    }
}

impl Drop for CudaHeightGrid {
    fn drop(&mut self) {
        unsafe { ffi::cupcl_destroy_height_grid(self.stream.stream.raw, self.grid) };
    }
}

#[cfg(all(test, feature = "cuda_enable"))]
mod tests {
    use super::*;
    use nalgebra::{Isometry3, Point3, Vector3};
    use pelorus_core::{PointXYZIT, adaptive_execution::ExecutionMode};

    #[test]
    fn height_grid_matches_cpu_in_both_query_modes() {
        if !crate::is_available() {
            assert!(std::env::var_os("PELORUS_REQUIRE_CUDA_TESTS").is_none());
            return;
        }

        let points: Vec<_> = (1..=24)
            .flat_map(|i| {
                (1..=24).map(move |j| {
                    let x = i as f32 * 0.02;
                    let y = j as f32 * 0.02;
                    let z = 0.25 + 0.9 * (x - 0.25).powi(2);
                    PointXYZIT::from_p(Point3::new(x, y, z), 0.0, 0.0)
                })
            })
            .collect();
        let pose = Isometry3::identity();
        let point = Point3::new(0.35, 0.31, 0.26);
        let normal = Vector3::z();
        let mut tiles = Vec::new();
        let mut observations = Vec::new();
        let mut results = Vec::new();

        for host_queries in [false, true] {
            let mut cpu = HeightGridMap::default();
            let mut metadata = HeightGridMap::default();
            let mut cuda = CudaHeightGrid::new(Stream::new(), host_queries);
            for scan in 0..15 {
                if scan == 14 {
                    cpu.clear();
                    metadata.clear();
                }
                cpu.update(&points, &pose, ExecutionMode::Sequential);
                let scan = metadata.stage_device_update(
                    &points,
                    &pose,
                    ExecutionMode::Sequential,
                    false,
                    &mut tiles,
                    &mut observations,
                );
                cuda.update(&tiles, &observations, scan);
                let (query, axes) = metadata.device_query(&point, &normal).unwrap();
                let actual = if let Some(pixels) = cuda.host_pixels() {
                    query.evaluate(pixels, axes)
                } else {
                    cuda.query(&[query], &mut results);
                    let [residual, du, dv, valid] = results[0];
                    (valid != 0.0).then(|| pelorus_localmap::HeightMatch {
                        residual,
                        gradient: axes * Vector3::new(du, dv, 1.0),
                    })
                };
                match (cpu.query(&point, &normal), actual) {
                    (Some(expected), Some(actual)) => {
                        assert_eq!(expected.residual, actual.residual);
                        assert_eq!(expected.gradient, actual.gradient);
                    }
                    (None, None) => {}
                    _ => panic!("CUDA changed the supported pixels at scan {scan}"),
                }
            }
            cuda.update(&tiles, &observations, 16);
        }
    }
}
