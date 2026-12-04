use bytemuck::Pod;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice,
};
use pelorus_localmap::{
    DeviceHeightObservation, DeviceHeightPixel, DeviceHeightQuery, DeviceHeightTile, HeightGridMap,
};
use std::ptr::NonNull;

use crate::pipeline::{get_pipelines, grid1d, group1d};
use crate::{MetalBuffer, Stream};

pub struct MetalHeightGrid {
    stream: Stream,
    pending_update: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    pixels: MetalBuffer,
    cache: MetalBuffer,
    host_queries: bool,
    tiles: MetalBuffer,
    points: MetalBuffer,
    queries: MetalBuffer,
    results: MetalBuffer,
}

// Command completion is synchronized before shared memory is reused.
unsafe impl Send for MetalHeightGrid {}

impl MetalHeightGrid {
    pub fn is_available() -> bool {
        MTLCreateSystemDefaultDevice().is_some()
    }

    pub fn new(stream: Stream, host_queries: bool) -> Self {
        let count = HeightGridMap::DEVICE_TILES * HeightGridMap::PIXELS_PER_TILE;
        let mut pixels = MetalBuffer::new(&stream, size_of::<[u32; 3]>(), count);
        pixels.as_slice_mut::<[u32; 3]>().fill([0; 3]);
        let cache_capacity = if host_queries { count } else { 1 };
        let mut cache = MetalBuffer::new(&stream, size_of::<DeviceHeightPixel>(), cache_capacity);
        cache.as_slice_mut().fill(DeviceHeightPixel::default());
        Self {
            pixels,
            cache,
            host_queries,
            tiles: MetalBuffer::new(&stream, size_of::<DeviceHeightTile>(), 1),
            points: MetalBuffer::new(&stream, size_of::<DeviceHeightObservation>(), 1),
            queries: MetalBuffer::new(&stream, size_of::<DeviceHeightQuery>(), 1),
            results: MetalBuffer::new(&stream, size_of::<[f32; 4]>(), 1),
            pending_update: None,
            stream,
        }
    }

    fn reserve<T>(stream: &Stream, buffer: &mut MetalBuffer, count: usize) {
        if count > buffer.capacity() {
            *buffer = MetalBuffer::new(stream, size_of::<T>(), count.next_power_of_two());
        }
    }

    fn dispatch<T: Pod>(
        &self,
        pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
        buffers: &[&MetalBuffer],
        params: &T,
        count: usize,
    ) -> Retained<ProtocolObject<dyn MTLCommandBuffer>> {
        let commands = self
            .stream
            .queue
            .commandBuffer()
            .expect("height grid commands");
        let encode = commands
            .computeCommandEncoder()
            .expect("height grid encoder");
        encode.setComputePipelineState(pipeline);
        unsafe {
            for (index, buffer) in buffers.iter().enumerate() {
                encode.setBuffer_offset_atIndex(Some(buffer.metal_buffer()), 0, index as _);
            }
            encode.setBytes_length_atIndex(
                NonNull::from(params).cast(),
                size_of::<T>() as _,
                buffers.len() as _,
            );
            encode.dispatchThreads_threadsPerThreadgroup(grid1d(count), group1d());
        }
        encode.endEncoding();
        commands.commit();
        commands
    }

    fn wait(commands: &ProtocolObject<dyn MTLCommandBuffer>) {
        commands.waitUntilCompleted();
        assert_eq!(commands.status(), MTLCommandBufferStatus::Completed);
    }

    fn wait_update(&mut self) {
        if let Some(commands) = self.pending_update.take() {
            Self::wait(&commands);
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
        self.wait_update();
        Self::reserve::<DeviceHeightTile>(&self.stream, &mut self.tiles, tiles.len());
        Self::reserve::<DeviceHeightObservation>(&self.stream, &mut self.points, points.len());
        self.tiles.upload(&self.stream, tiles);
        self.points.upload(&self.stream, points);
        let pipeline = &get_pipelines(&self.stream.device).height_grid_update;
        self.pending_update = Some(self.dispatch(
            pipeline,
            &[&self.pixels, &self.tiles, &self.points, &self.cache],
            &[scan, u32::from(self.host_queries)],
            tiles.len(),
        ));
    }

    pub fn uses_host_queries(&self) -> bool {
        self.host_queries
    }

    pub fn host_pixels(&mut self) -> Option<&[DeviceHeightPixel]> {
        if !self.host_queries {
            return None;
        }
        self.wait_update();
        Some(self.cache.as_slice())
    }

    pub fn query(&mut self, queries: &[DeviceHeightQuery], output: &mut Vec<[f32; 4]>) {
        output.clear();
        if queries.is_empty() {
            return;
        }
        Self::reserve::<DeviceHeightQuery>(&self.stream, &mut self.queries, queries.len());
        Self::reserve::<[f32; 4]>(&self.stream, &mut self.results, queries.len());
        self.queries.upload(&self.stream, queries);
        let pipeline = &get_pipelines(&self.stream.device).height_grid_query;
        let commands = self.dispatch(
            pipeline,
            &[&self.pixels, &self.queries, &self.results],
            &(HeightGridMap::DEVICE_TILES as u32),
            queries.len(),
        );
        Self::wait(&commands);
        self.wait_update();
        output.extend_from_slice(&self.results.as_slice()[..queries.len()]);
    }
}

impl Drop for MetalHeightGrid {
    fn drop(&mut self) {
        if let Some(commands) = self.pending_update.take() {
            commands.waitUntilCompleted();
        }
    }
}

#[cfg(all(test, feature = "metal_enable"))]
mod tests {
    use super::*;
    use nalgebra::{Isometry3, Point3, Vector3};
    use pelorus_core::{PointXYZIT, adaptive_execution::ExecutionMode};

    #[test]
    fn height_grid_matches_cpu_in_both_query_modes() {
        if !MetalHeightGrid::is_available() {
            assert!(std::env::var_os("PELORUS_REQUIRE_METAL_TESTS").is_none());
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
        let normal = Vector3::z();
        let mut tiles = Vec::new();
        let mut observations = Vec::new();
        let mut results = Vec::new();

        for host_queries in [false, true] {
            let mut cpu = HeightGridMap::default();
            let mut metadata = HeightGridMap::default();
            let mut metal = MetalHeightGrid::new(Stream::new(), host_queries);
            let mut supported_matches = 0;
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
                metal.update(&tiles, &observations, scan);
                let mut queries = Vec::new();
                let mut expected = Vec::new();
                for i in 0..41 {
                    let point = Point3::new(0.1 + i as f32 * 0.007, 0.31, 0.26);
                    if let Some((query, axes)) = metadata.device_query(&point, &normal) {
                        queries.push(query);
                        expected.push((cpu.query(&point, &normal), axes));
                    }
                }
                let actual = if let Some(pixels) = metal.host_pixels() {
                    queries
                        .iter()
                        .zip(&expected)
                        .map(|(query, (_, axes))| query.evaluate(pixels, axes))
                        .collect::<Vec<_>>()
                } else {
                    metal.query(&queries, &mut results);
                    results
                        .iter()
                        .zip(&expected)
                        .map(|(&[residual, du, dv, valid], (_, axes))| {
                            (valid != 0.0).then(|| pelorus_localmap::HeightMatch {
                                residual,
                                gradient: *axes * Vector3::new(du, dv, 1.0),
                            })
                        })
                        .collect()
                };
                assert_eq!(expected.len(), actual.len());
                for ((expected, _), actual) in expected.into_iter().zip(actual) {
                    match (expected, actual) {
                        (Some(expected), Some(actual)) => {
                            supported_matches += 1;
                            assert_eq!(expected.residual, actual.residual);
                            assert_eq!(expected.gradient, actual.gradient);
                        }
                        (None, None) => {}
                        _ => panic!("Metal changed the supported pixels at scan {scan}"),
                    }
                }
            }
            assert!(supported_matches > 0);
            metal.query(&[], &mut results);
            assert!(results.is_empty());
            metal.update(&tiles, &observations, 16);
        }
    }
}
