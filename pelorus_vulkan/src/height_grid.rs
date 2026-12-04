use crate::buffer::VulkanBuffer;
use crate::compute_session::{ComputeCommandResources, ComputeCommandSession};
use crate::context::VulkanContext;
use crate::map::vk_buffer_handle;
use crate::pipelines::{PushConstants, VulkanComputePipelines, build_height_grid_pipelines};
use crate::stream::{Stream, StreamBackend};
use pelorus_localmap::{
    DeviceHeightObservation, DeviceHeightPixel, DeviceHeightQuery, DeviceHeightTile, HeightGridMap,
};
use std::mem::size_of;
use std::sync::{Arc, Mutex};

// std430 HeightPixel: one height, packed weight/support, and last scan.
const DEVICE_PIXEL_BYTES: usize = size_of::<[u32; 3]>();

/// Resident Vulkan pixels for the height-only map. The host supplies disjoint
/// tile batches and the queries from the current correction iteration.
pub struct VulkanHeightGrid {
    stream: Stream,
    context: Arc<VulkanContext>,
    pipelines: Arc<VulkanComputePipelines>,
    update_commands: Mutex<ComputeCommandResources>,
    query_commands: Mutex<ComputeCommandResources>,
    pixels: VulkanBuffer,
    host_cache: Option<VulkanBuffer>,
    tiles: VulkanBuffer,
    tiles_device: VulkanBuffer,
    points: VulkanBuffer,
    points_device: VulkanBuffer,
    inverse_weights: VulkanBuffer,
    queries: VulkanBuffer,
    download: VulkanBuffer,
}

impl Drop for VulkanHeightGrid {
    fn drop(&mut self) {
        // The last scan can leave work running without a subsequent lookup.
        // Drain it before the pipeline and storage fields are destroyed.
        self.update_commands
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .wait_pending();
    }
}

impl VulkanHeightGrid {
    pub fn is_available() -> bool {
        crate::context::is_multiresolution_available()
    }

    pub fn new() -> Option<Self> {
        Self::new_with_host_queries(false)
    }

    pub fn new_with_host_queries(host_queries: bool) -> Option<Self> {
        Self::with_stream(Stream::new(), host_queries)
    }

    pub fn with_stream(stream: Stream, host_queries: bool) -> Option<Self> {
        let StreamBackend::Vulkan(context) = &stream.backend else {
            return None;
        };
        if !context.precise_multiresolution {
            return None;
        }
        let context = Arc::clone(context);
        let pipelines = build_height_grid_pipelines(Arc::clone(&context));
        let weights: [f64; 65] = std::array::from_fn(|i| if i == 0 { 0.0 } else { 1.0 / i as f64 });
        let mut inverse_weights = VulkanBuffer::new(&stream, size_of::<f64>(), weights.len());
        inverse_weights.upload(&stream, &weights);
        let pixel_count = HeightGridMap::DEVICE_TILES * HeightGridMap::PIXELS_PER_TILE;
        let host_cache = if host_queries {
            let mut buffer = VulkanBuffer::new_host_readback(
                &stream,
                size_of::<DeviceHeightPixel>(),
                pixel_count,
            );
            buffer.upload(&stream, &vec![DeviceHeightPixel::default(); pixel_count]);
            Some(buffer)
        } else {
            None
        };
        Some(Self {
            update_commands: Mutex::new(ComputeCommandResources::with_dispatch_capacity(
                &context, &pipelines, 1,
            )),
            query_commands: Mutex::new(ComputeCommandResources::with_dispatch_capacity(
                &context, &pipelines, 1,
            )),
            pixels: VulkanBuffer::new(&stream, DEVICE_PIXEL_BYTES, pixel_count),
            host_cache,
            tiles: VulkanBuffer::new_host_visible(&stream, size_of::<DeviceHeightTile>(), 1),
            tiles_device: VulkanBuffer::new(&stream, size_of::<DeviceHeightTile>(), 1),
            points: VulkanBuffer::new_host_visible(
                &stream,
                size_of::<DeviceHeightObservation>(),
                1,
            ),
            queries: VulkanBuffer::new_host_visible(&stream, size_of::<DeviceHeightQuery>(), 1),
            points_device: VulkanBuffer::new(&stream, size_of::<DeviceHeightObservation>(), 1),
            inverse_weights,
            download: VulkanBuffer::new_host_readback(&stream, size_of::<[f32; 4]>(), 1),
            stream,
            context,
            pipelines,
        })
    }

    fn upload<T: Copy>(stream: &Stream, buffer: &mut VulkanBuffer, values: &[T]) {
        if buffer.capacity() < values.len() {
            *buffer = VulkanBuffer::new_host_visible(
                stream,
                size_of::<T>(),
                values.len().next_power_of_two(),
            );
        }
        buffer.upload(stream, values);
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
        self.update_commands.get_mut().unwrap().wait_pending();
        let mut used = [false; HeightGridMap::DEVICE_TILES];
        for tile in tiles {
            assert!((tile.slot as usize) < used.len());
            assert!(!std::mem::replace(&mut used[tile.slot as usize], true));
            assert!(tile.start <= tile.end && tile.end as usize <= points.len());
        }
        Self::upload(&self.stream, &mut self.tiles, tiles);
        Self::upload(&self.stream, &mut self.points, points);
        let stage_to_device = self.host_cache.is_none();
        if stage_to_device && self.tiles_device.capacity() < tiles.len() {
            self.tiles_device = VulkanBuffer::new(
                &self.stream,
                size_of::<DeviceHeightTile>(),
                self.tiles.capacity(),
            );
        }
        if stage_to_device && self.points_device.capacity() < points.len() {
            self.points_device = VulkanBuffer::new(
                &self.stream,
                size_of::<DeviceHeightObservation>(),
                self.points.capacity(),
            );
        }
        let pixels = vk_buffer_handle(&self.pixels);
        let mut commands =
            ComputeCommandSession::begin(&self.context, &self.update_commands, pixels);
        commands.barrier();
        let host_tiles = vk_buffer_handle(&self.tiles);
        let host_points = vk_buffer_handle(&self.points);
        let (tile_buffer, point_buffer) = if stage_to_device {
            let device_tiles = vk_buffer_handle(&self.tiles_device);
            let device_points = vk_buffer_handle(&self.points_device);
            commands.copy_buffer(
                host_tiles,
                device_tiles,
                std::mem::size_of_val(tiles) as u64,
            );
            commands.copy_buffer(
                host_points,
                device_points,
                std::mem::size_of_val(points) as u64,
            );
            commands.transfer_to_shader_barrier();
            (device_tiles, device_points)
        } else {
            (host_tiles, host_points)
        };
        commands.dispatch_height(
            &self.pipelines,
            self.pipelines.height_grid_update,
            &[
                pixels,
                tile_buffer,
                point_buffer,
                vk_buffer_handle(&self.inverse_weights),
                self.host_cache.as_ref().map_or(pixels, vk_buffer_handle),
            ],
            &PushConstants {
                n: tiles.len() as u32,
                scan_number: scan,
                j: u32::from(self.host_cache.is_some()),
                ..PushConstants::default()
            },
            tiles.len() as u32,
        );
        if self.host_cache.is_some() {
            commands.shader_to_readback_barrier();
        }
        commands.submit_deferred();
    }

    pub fn uses_host_queries(&self) -> bool {
        self.host_cache.is_some()
    }

    pub fn host_pixels(&mut self) -> Option<&[DeviceHeightPixel]> {
        let cache = self.host_cache.as_ref()?;
        self.update_commands.get_mut().unwrap().wait_pending();
        // The update fence protects the borrowed pixels until the next &mut
        // access to this grid. Host storage is initialized on construction.
        Some(unsafe { cache.mapped_read() })
    }

    pub fn query(&mut self, queries: &[DeviceHeightQuery], output: &mut Vec<[f32; 4]>) {
        output.resize(queries.len(), [0.0; 4]);
        if queries.is_empty() {
            return;
        }
        Self::upload(&self.stream, &mut self.queries, queries);
        if self.download.capacity() < queries.len() {
            let capacity = queries.len().next_power_of_two();
            self.download =
                VulkanBuffer::new_host_readback(&self.stream, size_of::<[f32; 4]>(), capacity);
        }
        let pixels = vk_buffer_handle(&self.pixels);
        let results = vk_buffer_handle(&self.download);
        let mut commands =
            ComputeCommandSession::begin(&self.context, &self.query_commands, pixels);
        commands.barrier();
        commands.dispatch_height(
            &self.pipelines,
            self.pipelines.height_grid_query,
            &[pixels, vk_buffer_handle(&self.queries), results],
            &PushConstants {
                n: queries.len() as u32,
                dist_cap: HeightGridMap::DEVICE_TILES as u32,
                ..PushConstants::default()
            },
            queries.len() as u32,
        );
        commands.shader_to_readback_barrier();
        commands.submit();
        self.download.download_into(&self.stream, output);
    }
}

#[cfg(all(test, feature = "vulkan_enable"))]
mod tests {
    use super::*;
    use nalgebra::{Isometry3, Point3, Vector3};
    use pelorus_core::{PointXYZIT, adaptive_execution::ExecutionMode};

    #[test]
    fn vulkan_height_grid_matches_cpu_and_clears_recycled_slots() {
        compare_grid(false);
    }

    #[test]
    fn mapped_height_grid_matches_cpu_and_clears_recycled_slots() {
        compare_grid(true);
    }

    fn compare_grid(host_queries: bool) {
        let Some(mut vulkan) = VulkanHeightGrid::new_with_host_queries(host_queries) else {
            assert!(std::env::var_os("PELORUS_REQUIRE_VULKAN_TESTS").is_none());
            return;
        };
        let mut cpu = HeightGridMap::default();
        let mut device = HeightGridMap::default();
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
        let mut tiles = Vec::new();
        let mut pixels = Vec::new();
        let mut results = Vec::new();
        let pose = Isometry3::identity();
        let p = Point3::new(0.35, 0.31, 0.26);
        let normal = Vector3::z();
        for supported in [false, true, false] {
            if !supported && cpu.tile_count() != 0 {
                cpu.clear();
                device.clear();
            }
            cpu.update(&points, &pose, ExecutionMode::Sequential);
            let scan = device.stage_device_update(
                &points,
                &pose,
                ExecutionMode::Sequential,
                false,
                &mut tiles,
                &mut pixels,
            );
            vulkan.update(&tiles, &pixels, scan);
            let (query, axes) = device.device_query(&p, &normal).unwrap();
            let actual = if let Some(pixels) = vulkan.host_pixels() {
                query.evaluate(pixels, axes)
            } else {
                vulkan.query(&[query], &mut results);
                let [residual, du, dv, valid] = results[0];
                (valid != 0.0).then(|| pelorus_localmap::HeightMatch {
                    residual,
                    gradient: axes * Vector3::new(du, dv, 1.0),
                })
            };
            assert_eq!(actual.is_some(), supported);
            if let Some(expected) = cpu.query(&p, &normal) {
                let actual = actual.unwrap();
                assert_eq!(expected.residual, actual.residual);
                assert_eq!(expected.gradient, actual.gradient);
            } else {
                assert!(!supported);
            }
        }
        vulkan.update(&tiles, &pixels, 10);
        drop(vulkan);
    }
}
