use anyhow::{Context, Result, ensure};
use pelorus_localmap::{
    DeviceHeightObservation, DeviceHeightQuery, DeviceHeightTile, HeightGridMap,
};

use crate::{Buffer, Correspondence};

const SHADER: &str = include_str!("height_grid.wgsl");

/// Device-owned height pixels with ordered per-tile integration and async lookup.
pub struct WebGpuHeightGrid {
    device: wgpu::Device,
    queue: wgpu::Queue,
    update_pipeline: wgpu::ComputePipeline,
    query_pipeline: wgpu::ComputePipeline,
    pixels: Buffer,
    tiles: Buffer,
    observations: Buffer,
    queries: Buffer,
    results: Buffer,
    readback: Buffer,
    params: wgpu::Buffer,
    error: std::sync::Arc<std::sync::Mutex<Option<String>>>,
}

impl WebGpuHeightGrid {
    pub async fn new(gpu: &Correspondence) -> Result<Self> {
        gpu.check()?;
        let device = &gpu.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Pelorus height grid"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Pelorus height grid"),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let update_pipeline = pipeline("update");
        let query_pipeline = pipeline("query");
        if let Some(error) = scope.pop().await {
            anyhow::bail!("WebGPU height pipeline: {error}");
        }
        use wgpu::BufferUsages as U;
        let mut pixels = Buffer::new(device, U::STORAGE);
        pixels.reserve(
            device,
            (HeightGridMap::DEVICE_TILES * HeightGridMap::PIXELS_PER_TILE * 12) as u64,
        )?;
        Ok(Self {
            device: device.clone(),
            queue: gpu.queue.clone(),
            update_pipeline,
            query_pipeline,
            pixels,
            tiles: Buffer::new(device, U::STORAGE | U::COPY_DST),
            observations: Buffer::new(device, U::STORAGE | U::COPY_DST),
            queries: Buffer::new(device, U::STORAGE | U::COPY_DST),
            results: Buffer::new(device, U::STORAGE | U::COPY_SRC),
            readback: Buffer::new(device, U::MAP_READ | U::COPY_DST),
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Pelorus height params"),
                size: 16,
                usage: U::UNIFORM | U::COPY_DST,
                mapped_at_creation: false,
            }),
            error: gpu.error.clone(),
        })
    }

    fn check(&self) -> Result<()> {
        if let Some(error) = self.error.lock().unwrap().as_ref() {
            anyhow::bail!("WebGPU height grid: {error}");
        }
        Ok(())
    }

    fn dispatch(
        &self,
        pipeline: &wgpu::ComputePipeline,
        buffers: &[(u32, &wgpu::Buffer)],
        count: usize,
        scan: u32,
    ) -> Result<wgpu::CommandEncoder> {
        self.check()?;
        ensure!(
            count.div_ceil(64)
                <= self.device.limits().max_compute_workgroups_per_dimension as usize,
            "height batch exceeds WebGPU dispatch limit"
        );
        self.queue.write_buffer(
            &self.params,
            0,
            bytemuck::cast_slice(&[count as u32, scan, HeightGridMap::DEVICE_TILES as u32, 0]),
        );
        let entries: Vec<_> = buffers
            .iter()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: *binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Pelorus height batch"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(count.div_ceil(64) as u32, 1, 1);
        }
        Ok(encoder)
    }

    pub fn update(
        &mut self,
        tiles: &[DeviceHeightTile],
        points: &[DeviceHeightObservation],
        scan: u32,
    ) -> Result<()> {
        self.check()?;
        if tiles.is_empty() {
            return Ok(());
        }
        let mut used = [false; HeightGridMap::DEVICE_TILES];
        for tile in tiles {
            ensure!(
                (tile.slot as usize) < used.len(),
                "invalid height tile slot"
            );
            ensure!(
                !std::mem::replace(&mut used[tile.slot as usize], true),
                "duplicate height tile slot"
            );
            ensure!(
                tile.start <= tile.end && tile.end as usize <= points.len(),
                "invalid height observation range"
            );
        }
        self.tiles
            .reserve(&self.device, std::mem::size_of_val(tiles) as u64)?;
        self.observations
            .reserve(&self.device, std::mem::size_of_val(points).max(16) as u64)?;
        self.queue
            .write_buffer(&self.tiles.raw, 0, bytemuck::cast_slice(tiles));
        if !points.is_empty() {
            self.queue
                .write_buffer(&self.observations.raw, 0, bytemuck::cast_slice(points));
        }
        let encoder = self.dispatch(
            &self.update_pipeline,
            &[
                (0, &self.pixels.raw),
                (1, &self.tiles.raw),
                (2, &self.observations.raw),
                (3, &self.params),
            ],
            tiles.len(),
            scan,
        )?;
        self.queue.submit([encoder.finish()]);
        self.check()
    }

    pub async fn query(
        &mut self,
        queries: &[DeviceHeightQuery],
        output: &mut Vec<[f32; 4]>,
    ) -> Result<()> {
        self.check()?;
        output.clear();
        if queries.is_empty() {
            return Ok(());
        }
        let bytes = std::mem::size_of_val(queries) as u64;
        self.queries.reserve(&self.device, bytes)?;
        self.results.reserve(&self.device, bytes)?;
        self.readback.reserve(&self.device, bytes)?;
        self.queue
            .write_buffer(&self.queries.raw, 0, bytemuck::cast_slice(queries));
        let mut encoder = self.dispatch(
            &self.query_pipeline,
            &[
                (0, &self.pixels.raw),
                (3, &self.params),
                (4, &self.queries.raw),
                (5, &self.results.raw),
            ],
            queries.len(),
            0,
        )?;
        encoder.copy_buffer_to_buffer(&self.results.raw, 0, &self.readback.raw, 0, bytes);
        self.queue.submit([encoder.finish()]);
        let slice = self.readback.raw.slice(..bytes);
        let (sender, receiver) = futures_channel::oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(30)),
            })
            .context("waiting for WebGPU height lookup")?;
        receiver
            .await
            .context("height readback cancelled")?
            .context("height readback")?;
        {
            let data = slice
                .get_mapped_range()
                .context("mapping height readback")?;
            output.extend(
                data.as_chunks::<16>()
                    .0
                    .iter()
                    .map(|bytes| bytemuck::pod_read_unaligned::<[f32; 4]>(bytes)),
            );
        }
        self.readback.raw.unmap();
        self.check()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Isometry3, Point3, Vector3};
    use pelorus_core::{PointXYZIT, adaptive_execution::ExecutionMode};

    #[test]
    fn height_shader_validates_against_portable_webgpu() {
        let module = naga::front::wgsl::parse_str(SHADER)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(SHADER)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
    }

    #[test]
    #[ignore = "requires a compute adapter"]
    fn height_grid_matches_cpu_across_updates_and_reset() {
        let _guard = crate::tests::ADAPTER_TEST.lock().unwrap();
        futures_lite::future::block_on(async {
            let gpu = Correspondence::new().await.unwrap();
            let mut device = WebGpuHeightGrid::new(&gpu).await.unwrap();
            let mut cpu = HeightGridMap::default();
            let mut metadata = HeightGridMap::default();
            metadata.enable_device_host_fallback();
            let points: Vec<_> = (1..=24)
                .flat_map(|i| {
                    (1..=24).map(move |j| {
                        let x = i as f32 * 0.02;
                        let y = j as f32 * 0.02;
                        PointXYZIT::from_p(
                            Point3::new(x, y, 0.25 + 0.9 * (x - 0.25).powi(2)),
                            0.0,
                            0.0,
                        )
                    })
                })
                .collect();
            let mut tiles = Vec::new();
            let mut observations = Vec::new();
            let mut results = Vec::new();
            let mut supported = 0;
            for scan in 0..15 {
                if scan == 14 {
                    cpu.clear();
                    metadata.clear();
                }
                cpu.update(&points, &Isometry3::identity(), ExecutionMode::Sequential);
                let scan_id = metadata.stage_device_update(
                    &points,
                    &Isometry3::identity(),
                    ExecutionMode::Sequential,
                    false,
                    &mut tiles,
                    &mut observations,
                );
                device.update(&tiles, &observations, scan_id).unwrap();
                // Dense queries exercise bilinear corners, range gates and buffer growth.
                let mut queries = Vec::new();
                let mut expected = Vec::new();
                for i in 0..41 {
                    let point = Point3::new(0.1 + i as f32 * 0.007, 0.31, 0.26);
                    if let Some((query, axes)) = metadata.device_query(&point, &Vector3::z()) {
                        queries.push(query);
                        let cpu_match = cpu.query(&point, &Vector3::z());
                        let fallback = metadata.query(&point, &Vector3::z());
                        assert_eq!(cpu_match.is_some(), fallback.is_some());
                        if let (Some(cpu), Some(fallback)) = (&cpu_match, fallback) {
                            assert_eq!(cpu.residual, fallback.residual);
                            assert_eq!(cpu.gradient, fallback.gradient);
                        }
                        expected.push((cpu_match, axes));
                    }
                }
                device.query(&queries, &mut results).await.unwrap();
                assert_eq!(results.len(), expected.len());
                for ((expected, axes), &[residual, du, dv, valid]) in
                    expected.into_iter().zip(&results)
                {
                    assert_eq!(
                        expected.is_some(),
                        valid != 0.0,
                        "support differs at scan {scan}"
                    );
                    if let Some(expected) = expected {
                        supported += 1;
                        assert_eq!(
                            expected.residual, residual,
                            "residual differs at scan {scan}"
                        );
                        assert_eq!(expected.gradient, axes * Vector3::new(du, dv, 1.0));
                    }
                }
            }
            assert!(supported > 0);
            device.query(&[], &mut results).await.unwrap();
            assert!(results.is_empty());
            // Dropping after an outstanding update must retain submitted buffers.
            device.update(&tiles, &observations, 16).unwrap();
        });
    }
}
