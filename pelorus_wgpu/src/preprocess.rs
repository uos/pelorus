//! Scan preprocessing on the WebGPU device: the photometric brightness
//! normalization of the raw intensities and the voxel downsampling, as the
//! CUDA, Vulkan and Metal backends run them.
//!
//! Each step uploads its input, runs as one submission and awaits one
//! readback. Nothing blocks a browser.

use crate::Buffer;
use crate::intensity::{finish_readback, start_readback};
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use pelorus_core::PointXYZIT;

const PHOTOMETRIC: &str = concat!(
    include_str!("float.wgsl"),
    include_str!("atan.wgsl"),
    include_str!("photometric.wgsl")
);
const DOWNSAMPLE: &str = concat!(
    include_str!("float.wgsl"),
    include_str!("downsample.wgsl"),
    include_str!("radix.wgsl")
);
const WORKGROUP: u32 = 64;
// Pairs per workgroup of the radix sort, see downsample.wgsl.
const TILE: u32 = 1024;

/// Header words of the photometric parameter block, see
/// `pelorus_sync::photometric::device_params`.
const P_ORGANIZED: usize = 0;
const P_WIDTH: usize = 1;
const P_HEIGHT: usize = 2;
const P_HP_LEN: usize = 11;
const P_LP_LEN: usize = 12;
const P_COUNT: usize = 14;
const P_ZERO: usize = 19;
const P_HEADER: usize = 20;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DownsampleParams {
    count: u32,
    tiles: u32,
    shift: u32,
    point_skip: u32,
    inverse_voxel: f32,
    zero: u32,
    padding: [u32; 2],
}

/// The photometric kernels in the order they run.
struct PhotometricPipelines {
    clear: wgpu::ComputePipeline,
    project: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
    fir: [wgpu::ComputePipeline; 2],
    box_rows: wgpu::ComputePipeline,
    box_columns: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
}

struct DownsamplePipelines {
    keys: wgpu::ComputePipeline,
    radix: [wgpu::ComputePipeline; 3],
    run_counts: wgpu::ComputePipeline,
    run_offsets: wgpu::ComputePipeline,
    run_starts: wgpu::ComputePipeline,
    medoids: wgpu::ComputePipeline,
}

/// Buffers in the binding order of photometric.wgsl.
struct PhotometricBuffers {
    points: Buffer,
    pixel_of: Buffer,
    winner: Buffer,
    image: Buffer,
    high: Buffer,
    row_box: Buffer,
    out: Buffer,
    params: Buffer,
}

struct DownsampleBuffers {
    input: Buffer,
    pairs: [Buffer; 2],
    histogram: Buffer,
    runs: Buffer,
    medoids: Buffer,
    // The parameters of each radix pass, by bit offset of its digit.
    params: [wgpu::Buffer; 4],
}

/// The preprocessing kernels of one device and their scratch buffers.
pub(crate) struct Preprocessing {
    device: wgpu::Device,
    queue: wgpu::Queue,
    photometric_layout: wgpu::BindGroupLayout,
    downsample_layout: wgpu::BindGroupLayout,
    photometric: PhotometricPipelines,
    downsample: DownsamplePipelines,
    photometric_buffers: PhotometricBuffers,
    downsample_buffers: DownsampleBuffers,
    readback: Buffer,
}

pub(crate) fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// A shader module and a pipeline of each of its `entries` with `layout`.
pub(crate) fn pipelines<const N: usize>(
    device: &wgpu::Device,
    label: &str,
    source: &str,
    layout: &wgpu::BindGroupLayout,
    entries: [&str; N],
) -> [wgpu::ComputePipeline; N] {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    entries.map(|entry| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    })
}

pub(crate) fn bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<_> = buffers
        .iter()
        .enumerate()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Pelorus preprocessing"),
        layout,
        entries: &entries,
    })
}

pub(crate) fn bytes(words: usize) -> u64 {
    (words.max(1) * 4) as u64
}

impl Preprocessing {
    pub(crate) async fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Self> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let photometric_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Pelorus photometric"),
                entries: &(0..8).map(storage_entry).collect::<Vec<_>>(),
            });
        let mut entries: Vec<_> = (0..6).map(storage_entry).collect();
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 6,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        let downsample_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Pelorus downsample"),
            entries: &entries,
        });
        let [
            clear,
            project,
            scatter,
            fir_vertical,
            fir_horizontal,
            box_rows,
            box_columns,
            gather,
        ] = pipelines(
            device,
            "Pelorus photometric",
            PHOTOMETRIC,
            &photometric_layout,
            [
                "clear",
                "project",
                "scatter",
                "fir_vertical",
                "fir_horizontal",
                "box_rows",
                "box_columns",
                "gather",
            ],
        );
        let [
            keys,
            radix_histogram,
            radix_prefix,
            radix_scatter,
            run_counts,
            run_offsets,
            run_starts,
            medoids,
        ] = pipelines(
            device,
            "Pelorus downsample",
            DOWNSAMPLE,
            &downsample_layout,
            [
                "keys",
                "radix_histogram",
                "radix_prefix",
                "radix_scatter",
                "run_counts",
                "run_offsets",
                "run_starts",
                "medoids_of_runs",
            ],
        );
        if let Some(error) = scope.pop().await {
            anyhow::bail!("WebGPU preprocessing pipeline: {error}");
        }
        use wgpu::BufferUsages as U;
        let storage = || Buffer::new(device, U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let uniform = || {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Pelorus downsample"),
                size: size_of::<DownsampleParams>() as u64,
                usage: U::UNIFORM | U::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Ok(Self {
            photometric: PhotometricPipelines {
                clear,
                project,
                scatter,
                fir: [fir_vertical, fir_horizontal],
                box_rows,
                box_columns,
                gather,
            },
            downsample: DownsamplePipelines {
                keys,
                radix: [radix_histogram, radix_prefix, radix_scatter],
                run_counts,
                run_offsets,
                run_starts,
                medoids,
            },
            photometric_buffers: PhotometricBuffers {
                points: storage(),
                pixel_of: storage(),
                winner: storage(),
                image: storage(),
                high: storage(),
                row_box: storage(),
                out: storage(),
                params: storage(),
            },
            downsample_buffers: DownsampleBuffers {
                input: storage(),
                pairs: [storage(), storage()],
                histogram: storage(),
                runs: storage(),
                medoids: storage(),
                params: std::array::from_fn(|_| uniform()),
            },
            readback: Buffer::new(device, U::MAP_READ | U::COPY_DST),
            photometric_layout,
            downsample_layout,
            device: device.clone(),
            queue: queue.clone(),
        })
    }

    fn check_groups(&self, groups: u32) -> Result<()> {
        let limit = self.device.limits().max_compute_workgroups_per_dimension;
        ensure!(
            groups <= limit,
            "{groups} workgroups exceed the WebGPU dispatch limit {limit}"
        );
        Ok(())
    }

    /// Normalize the raw intensities of `points` as
    /// `pelorus_sync::photometric::normalize`. `params` is the word block of
    /// `pelorus_sync::photometric::device_params` for `points.len()` points.
    pub(crate) async fn normalize_photometric(
        &mut self,
        points: &mut [PointXYZIT],
        params: &[u32],
    ) -> Result<()> {
        let n = points.len();
        ensure!(
            params.len() >= P_HEADER && params[P_COUNT] as usize == n && params[P_ZERO] == 0,
            "photometric parameter block does not describe {n} points"
        );
        let pixels = params[P_WIDTH] as usize * params[P_HEIGHT] as usize;
        ensure!(
            params[P_ORGANIZED] == 0 || n == pixels,
            "photometric organized image expects {pixels} points, received {n}"
        );
        if n == 0 {
            return Ok(());
        }
        let groups = |count: usize| (count as u32).div_ceil(WORKGROUP);
        self.check_groups(groups(n.max(pixels)))?;
        let device = &self.device;
        let b = &mut self.photometric_buffers;
        b.points.reserve(device, bytes(5 * n))?;
        b.pixel_of.reserve(device, bytes(n))?;
        b.winner.reserve(device, bytes(pixels))?;
        b.image.reserve(device, bytes(pixels))?;
        b.high.reserve(device, bytes(pixels))?;
        b.row_box.reserve(device, bytes(2 * pixels))?;
        b.out.reserve(device, bytes(n))?;
        b.params.reserve(device, bytes(params.len()))?;
        self.readback.reserve(device, bytes(n))?;
        self.queue
            .write_buffer(&b.points.raw, 0, bytemuck::cast_slice(points));
        self.queue
            .write_buffer(&b.params.raw, 0, bytemuck::cast_slice(params));
        let group = bind(
            device,
            &self.photometric_layout,
            &[
                &b.points.raw,
                &b.pixel_of.raw,
                &b.winner.raw,
                &b.image.raw,
                &b.high.raw,
                &b.row_box.raw,
                &b.out.raw,
                &b.params.raw,
            ],
        );
        let k = &self.photometric;
        let mut steps = vec![
            (&k.clear, groups(pixels)),
            (&k.project, groups(n)),
            (&k.scatter, groups(n)),
        ];
        if params[P_HP_LEN] > 0 && params[P_LP_LEN] > 0 {
            steps.extend(k.fir.iter().map(|pipeline| (pipeline, groups(pixels))));
        }
        steps.extend([
            (&k.box_rows, groups(params[P_HEIGHT] as usize)),
            (&k.box_columns, groups(params[P_WIDTH] as usize)),
            (&k.gather, groups(n)),
        ]);
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &group, &[]);
            for (pipeline, groups) in steps {
                pass.set_pipeline(pipeline);
                pass.dispatch_workgroups(groups, 1, 1);
            }
        }
        let pending = start_readback(
            &self.queue,
            encoder,
            &[(&b.out.raw, (n * 4) as u64)],
            &self.readback.raw,
        );
        let words = finish_readback(device, pending).await?;
        for (point, word) in points.iter_mut().zip(words) {
            point.intensity = f32::from_bits(word);
        }
        Ok(())
    }

    /// The medoid of each voxel of edge `voxel_size` among every
    /// `point_skip`-th point, as `cpu_downsample` in pelorus_sync before its
    /// sort by time: voxels in the order of their signed hash. Each voxel sums
    /// its points in scan order, as the Metal backend does, so a medoid can
    /// differ from the CPU where the centroid rounds differently.
    pub(crate) async fn downsample(
        &mut self,
        points: &[PointXYZIT],
        point_skip: usize,
        voxel_size: f32,
    ) -> Result<Vec<PointXYZIT>> {
        let point_skip = point_skip.max(1);
        let selected = points.len().div_ceil(point_skip);
        if selected == 0 {
            return Ok(Vec::new());
        }
        ensure!(
            u32::try_from(points.len()).is_ok_and(|n| n < u32::MAX / 5),
            "a scan of {} points exceeds the WebGPU downsampling",
            points.len()
        );
        let tiles = (selected as u32).div_ceil(TILE);
        let groups = (selected as u32).div_ceil(WORKGROUP);
        self.check_groups(groups.max(tiles))?;
        let device = &self.device;
        let b = &mut self.downsample_buffers;
        b.input.reserve(device, bytes(5 * points.len()))?;
        for pairs in &mut b.pairs {
            pairs.reserve(device, bytes(2 * selected))?;
        }
        b.histogram.reserve(device, bytes(256 * tiles as usize))?;
        b.runs.reserve(device, bytes(2 + selected))?;
        b.medoids.reserve(device, bytes(5 * selected))?;
        self.readback.reserve(device, bytes(1 + 5 * selected))?;
        self.queue
            .write_buffer(&b.input.raw, 0, bytemuck::cast_slice(points));
        for (pass, buffer) in b.params.iter().enumerate() {
            let params = DownsampleParams {
                count: selected as u32,
                tiles,
                shift: 8 * pass as u32,
                point_skip: point_skip as u32,
                inverse_voxel: 1.0 / voxel_size,
                ..DownsampleParams::zeroed()
            };
            self.queue
                .write_buffer(buffer, 0, bytemuck::bytes_of(&params));
        }
        // The pairs go from the first buffer to the second in even radix
        // passes and back in odd ones, so each sort of four passes ends in
        // the first.
        let group = |pass: usize| {
            bind(
                device,
                &self.downsample_layout,
                &[
                    &b.input.raw,
                    &b.pairs[pass % 2].raw,
                    &b.pairs[(pass + 1) % 2].raw,
                    &b.histogram.raw,
                    &b.runs.raw,
                    &b.medoids.raw,
                    &b.params[pass],
                ],
            )
        };
        let groups_of_pass: Vec<_> = (0..4).map(group).collect();
        // The keys write the first buffer, as `sort_out` of an odd pass.
        let keys = group(1);
        let k = &self.downsample;
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &keys, &[]);
            pass.set_pipeline(&k.keys);
            pass.dispatch_workgroups(groups, 1, 1);
            // The sort by voxel.
            for group in &groups_of_pass {
                pass.set_bind_group(0, group, &[]);
                for (pipeline, count) in k.radix.iter().zip([tiles, 1, tiles]) {
                    pass.set_pipeline(pipeline);
                    pass.dispatch_workgroups(count, 1, 1);
                }
            }
            pass.set_bind_group(0, &groups_of_pass[0], &[]);
            for (pipeline, count) in [
                (&k.run_counts, tiles),
                (&k.run_offsets, 1),
                (&k.run_starts, tiles),
                (&k.medoids, groups),
            ] {
                pass.set_pipeline(pipeline);
                pass.dispatch_workgroups(count, 1, 1);
            }
        }
        let pending = start_readback(
            &self.queue,
            encoder,
            &[
                (&b.runs.raw, 4),
                (&b.medoids.raw, (5 * selected * 4) as u64),
            ],
            &self.readback.raw,
        );
        let words = finish_readback(device, pending).await?;
        let count = words[0] as usize;
        ensure!(
            (1..=selected).contains(&count),
            "WebGPU downsampling found {count} voxels among {selected} points"
        );
        Ok(bytemuck::cast_slice::<u32, PointXYZIT>(&words[1..1 + 5 * count]).to_vec())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::Correspondence;
    use crate::tests::ADAPTER_TEST;
    use pelorus_core::PhotometricParameters;
    use pelorus_sync::photometric::{device_params, normalize};

    #[test]
    fn shaders_validate_against_portable_webgpu() {
        for source in [PHOTOMETRIC, DOWNSAMPLE] {
            let module = naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap();
        }
        assert_eq!(size_of::<DownsampleParams>(), 32);
    }

    /// A 64-beam spinning scan of a room with a ground plane, in scan order
    /// with one row per beam. Beams have their own gain, which the FIR filters
    /// remove. Some returns are missing and some point outside the field of
    /// view.
    pub(crate) fn synthetic_scan(columns: usize) -> Vec<PointXYZIT> {
        let mut points = Vec::with_capacity(64 * columns);
        for ring in 0..64 {
            let elevation = (52.0 - ring as f32 * 104.0 / 63.0).to_radians();
            let gain = 1.0 + 0.3 * ((ring % 4) as f32 - 1.5) / 1.5;
            for column in 0..columns {
                let index = ring * columns + column;
                let azimuth = column as f32 / columns as f32 * std::f32::consts::TAU
                    - std::f32::consts::PI
                    + 0.001 * ((index * 7919) % 13) as f32;
                let (sin_e, cos_e) = elevation.sin_cos();
                let (sin_a, cos_a) = azimuth.sin_cos();
                let wall = 8.0 / cos_a.abs().max(sin_a.abs() * 1.6);
                let ground = if sin_e < 0.0 { 1.6 / -sin_e } else { f32::MAX };
                let range = wall.min(ground) / cos_e.max(0.05);
                let range = range.min(60.0) * (1.0 + 0.01 * (index as f32).sin());
                let mut point = PointXYZIT {
                    x: range * cos_e * cos_a,
                    y: range * cos_e * sin_a,
                    z: range * sin_e,
                    timestamp: index as f32 * 1e-6,
                    intensity: gain
                        * (40.0
                            + 30.0 * (azimuth * 7.0).sin()
                            + 15.0 * (range * 3.0).cos()
                            + if index % 211 < 5 { 600.0 } else { 0.0 })
                        / 255.0,
                };
                if index.is_multiple_of(97) {
                    point = PointXYZIT {
                        x: f32::NAN,
                        y: f32::NAN,
                        z: f32::NAN,
                        intensity: 0.0,
                        timestamp: f32::NAN,
                    };
                } else if index.is_multiple_of(101) {
                    point.intensity = 0.0;
                } else if index.is_multiple_of(389) {
                    point.z = range * 4.0;
                }
                points.push(point);
            }
        }
        points
    }

    fn photometric_parameters(organized: bool) -> PhotometricParameters {
        PhotometricParameters {
            organized,
            width: if organized { 512 } else { 360 },
            height: 64,
            fov_up_deg: 53.0,
            fov_down_deg: -53.0,
            window: [31, 7],
            offset_lut: if organized {
                (0..64)
                    .map(|row| (row % 4) * 3 - 4 + 512 * (row % 3 - 1))
                    .collect()
            } else {
                Vec::new()
            },
            high_pass_fir: vec![-0.25, 0.5, -0.25],
            low_pass_fir: vec![0.1, 0.2, 0.4, 0.2, 0.1],
            masks: vec![[10, 5, 20, 8], [300, 60, 100, 100]],
            intensity_scale: if organized { 1.0 } else { 1.3 },
        }
    }

    /// The device matches the CPU bit for bit, points without a pixel
    /// included.
    async fn assert_photometric_matches(
        gpu: &mut Correspondence,
        points: &[PointXYZIT],
        parameters: &PhotometricParameters,
    ) {
        let mut cpu = points.to_vec();
        normalize(&mut cpu, parameters).unwrap();
        let mut device = points.to_vec();
        gpu.normalize_photometric(&mut device, &device_params(points.len(), parameters))
            .await
            .unwrap();
        let valid = cpu.iter().filter(|p| p.intensity >= 0.0).count();
        assert!(valid > points.len() / 2, "only {valid} points have a pixel");
        let differing: Vec<_> = device
            .iter()
            .zip(&cpu)
            .enumerate()
            .filter(|(_, (a, b))| bytemuck::bytes_of(*a) != bytemuck::bytes_of(*b))
            .collect();
        assert!(
            differing.is_empty(),
            "{} of {} points differ, first {:?}",
            differing.len(),
            cpu.len(),
            &differing[..differing.len().min(4)]
        );
    }

    /// Runs `expression` of `a` and `b`, which may call the functions of
    /// float.wgsl and photometric.wgsl, on the device for each pair.
    async fn evaluate(gpu: &Correspondence, expression: &str, pairs: &[[f32; 2]]) -> Vec<f32> {
        use wgpu::util::DeviceExt;
        // The zero word comes from the data, so the compiler cannot see it.
        let source = format!(
            "{PHOTOMETRIC}
@group(0) @binding(8) var<storage, read_write> io: array<f32>;
@compute @workgroup_size(64)
fn evaluate(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.x;
    if (i >= arrayLength(&io) / 3u) {{ return; }}
    zero = bitcast<u32>(io[3u * i]);
    let a = io[3u * i + 1u];
    let b = io[3u * i + 2u];
    io[3u * i + 1u] = {expression};
}}"
        );
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("evaluate"),
            compilation_options: Default::default(),
            cache: None,
        });
        let data: Vec<f32> = pairs.iter().flat_map(|[a, b]| [0.0, *a, *b]).collect();
        let bytes = (data.len() * 4) as u64;
        let io = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&data),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 8,
                resource: io.as_entire_binding(),
            }],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups((pairs.len() as u32).div_ceil(WORKGROUP), 1, 1);
        }
        let pending = start_readback(&gpu.queue, encoder, &[(&io, bytes)], &readback);
        let words = finish_readback(device, pending).await.unwrap();
        words.chunks(3).map(|w| f32::from_bits(w[1])).collect()
    }

    /// Division, square root and arc tangent agree with the CPU bit for bit,
    /// apart from subnormal results.
    #[test]
    #[ignore = "requires a compute adapter"]
    fn exact_functions_match_the_cpu() {
        let _adapter_guard = ADAPTER_TEST.lock().unwrap();
        futures_lite::future::block_on(async {
            let gpu = Correspondence::new().await.unwrap();
            let mut state = 0x2545_f491u32;
            let mut next = || {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                // Both signs over binades from 2^-32 to 2^32, and exact zeros.
                let exponent = 95 + (state >> 8) % 64;
                let bits =
                    (state & 0x8000_0000) | (exponent << 23) | (state.rotate_left(9) & 0x7f_ffff);
                if state.is_multiple_of(61) {
                    0.0
                } else {
                    f32::from_bits(bits)
                }
            };
            let mut pairs: Vec<[f32; 2]> = (0..1 << 16).map(|_| [next(), next()]).collect();
            pairs.extend([
                [1.0, 0.0],
                [-1.0, -0.0],
                [0.0, -1.0],
                [f32::INFINITY, 2.0],
                [2.0, f32::NEG_INFINITY],
                [f32::INFINITY, f32::INFINITY],
                [f32::NAN, 1.0],
                [1e-40, 3.0],
                [3.0, 1e-40],
                [1e30, 1e-30],
                [5.0, 1.0],
                [-5.0, 1.0],
            ]);
            type Reference = fn(f32, f32) -> f32;
            let functions: [(&str, Reference); 3] = [
                ("exact_div(a, b)", |a, b| a / b),
                // abs() of a subnormal flushes it to zero on some GPUs.
                (
                    "exact_sqrt(bitcast<f32>(bitcast<u32>(a) & 0x7fffffffu))",
                    |a, _| a.abs().sqrt(),
                ),
                ("atan2_libm(a, b)", libm::atan2f),
            ];
            for (expression, reference) in functions {
                let device = evaluate(&gpu, expression, &pairs).await;
                let differing: Vec<_> = pairs
                    .iter()
                    .zip(&device)
                    .filter(|([a, b], d)| {
                        let expected = reference(*a, *b);
                        // GPUs may flush subnormal results to zero.
                        let flushed = expected.is_subnormal() && **d == 0.0;
                        d.to_bits() != expected.to_bits()
                            && !(d.is_nan() && expected.is_nan())
                            && !flushed
                    })
                    .take(5)
                    .collect();
                assert!(
                    differing.is_empty(),
                    "{expression} differs for {differing:?}"
                );
            }
        });
    }

    #[test]
    #[ignore = "requires a compute adapter"]
    fn photometric_matches_cpu() {
        let _adapter_guard = ADAPTER_TEST.lock().unwrap();
        futures_lite::future::block_on(async {
            let mut gpu = Correspondence::new().await.unwrap();
            let mut parameters = photometric_parameters(false);
            assert_photometric_matches(&mut gpu, &synthetic_scan(600), &parameters).await;
            parameters.high_pass_fir.clear();
            parameters.masks.clear();
            assert_photometric_matches(&mut gpu, &synthetic_scan(600), &parameters).await;
            let mut parameters = photometric_parameters(true);
            assert_photometric_matches(&mut gpu, &synthetic_scan(512), &parameters).await;
            parameters.offset_lut.clear();
            parameters.window = [5, 1];
            assert_photometric_matches(&mut gpu, &synthetic_scan(512), &parameters).await;
            // Buffers shrink back to a smaller scan.
            let parameters = photometric_parameters(false);
            assert_photometric_matches(&mut gpu, &synthetic_scan(200), &parameters).await;
            let organized = photometric_parameters(true);
            let mut wrong_shape = synthetic_scan(100);
            let wrong_params = device_params(wrong_shape.len(), &organized);
            assert!(
                gpu.normalize_photometric(&mut wrong_shape, &wrong_params)
                    .await
                    .is_err()
            );
            assert!(
                gpu.normalize_photometric(&mut wrong_shape, &device_params(5, &parameters))
                    .await
                    .is_err()
            );
            gpu.normalize_photometric(&mut [], &device_params(0, &parameters))
                .await
                .unwrap();
        });
    }

    /// The CPU downsampling of pelorus_sync without its sort by time.
    fn cpu_downsample(points: &[PointXYZIT], point_skip: usize, voxel: f32) -> Vec<PointXYZIT> {
        pelorus_sync::downsample_points(points, point_skip, voxel, false)
    }

    fn point(x: f32, y: f32, z: f32, intensity: f32, timestamp: f32) -> PointXYZIT {
        PointXYZIT {
            x,
            y,
            z,
            intensity,
            timestamp,
        }
    }

    /// Ties in distance that the time and the coordinates break.
    fn adversarial_cloud() -> Vec<PointXYZIT> {
        vec![
            point(0.25, 0.5, 0.5, 30.0, 3.0),
            point(1.75, 0.5, 0.5, 20.0, 2.0),
            point(0.75, 0.5, 0.5, 10.0, 1.0),
            point(1.25, 0.5, 0.5, 40.0, 2.0),
            point(2.25, 0.5, 0.5, 50.0, 0.0),
            point(-46.769, 0.041, -0.66800004, 27.000002, 0.00058619),
            point(-46.989002, 0.32900003, -0.67200005, 41.000004, 0.00068444),
        ]
    }

    /// 4096 voxels of 16 jittered points each, voxels interleaved in time.
    fn dense_cloud() -> Vec<PointXYZIT> {
        let voxels = 4096usize;
        let per_voxel = 16usize;
        let mut state = 0x9e37_79b9u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        let mut points = Vec::with_capacity(voxels * per_voxel);
        for sample in 0..per_voxel {
            for voxel in 0..voxels {
                let [jx, jy, jz] = [(); 3].map(|_| ((next() & 0xff) as f32 / 255.0 - 0.5) * 0.4);
                let vx = (voxel % 32) as i32 - 16;
                let vy = ((voxel / 32) % 32) as i32 - 16;
                let vz = (voxel / (32 * 32)) as i32 - 2;
                points.push(point(
                    vx as f32 + 0.5 + jx,
                    vy as f32 + 0.5 + jy,
                    vz as f32 + 0.5 + jz,
                    (next() & 0xffff) as f32 / 65535.0,
                    (sample * voxels + voxel) as f32 / (voxels * per_voxel) as f32,
                ));
            }
        }
        points
    }

    /// A cloud without point times, as from a lidar without them.
    fn untimed(points: &[PointXYZIT]) -> Vec<PointXYZIT> {
        points
            .iter()
            .map(|p| PointXYZIT {
                timestamp: 0.0,
                ..*p
            })
            .collect()
    }

    /// Points without times on a millimetre grid, as lidars quantize them,
    /// and on a coarse grid of x. Many in a voxel share time and x, and
    /// distances tie often, so the order of the centroid sums decides
    /// medoids. The order is unlike the CPU's.
    fn shared_times(points: &[PointXYZIT]) -> Vec<PointXYZIT> {
        let grid = |v: f32, step: f32| (v / step).round() * step;
        points
            .iter()
            .rev()
            .map(|p| PointXYZIT {
                x: grid(p.x, 0.05),
                y: grid(p.y, 0.004),
                z: grid(p.z, 0.004),
                timestamp: 0.0,
                ..*p
            })
            .collect()
    }

    /// The voxel of `p` as the downsampling keys it.
    fn voxel_of(p: &PointXYZIT, voxel: f32) -> [i32; 3] {
        let inverse = 1.0 / voxel;
        [p.x, p.y, p.z].map(|v| (v * inverse).floor() as i32)
    }

    #[test]
    #[ignore = "requires a compute adapter"]
    fn downsample_matches_cpu() {
        let _adapter_guard = ADAPTER_TEST.lock().unwrap();
        futures_lite::future::block_on(async {
            let mut gpu = Correspondence::new().await.unwrap();
            let scan: Vec<_> = synthetic_scan(1800)
                .into_iter()
                .filter(|p| p.x.is_finite())
                .collect();
            // Clouds whose times rise in scan order, so each voxel sums its
            // points in the order of the CPU and the medoids match exactly.
            // On the others, points of a voxel share times, and the sums can
            // round differently.
            for (cloud, skip, voxel, exact) in [
                (adversarial_cloud(), 1, 1.0, true),
                (dense_cloud(), 1, 1.0, true),
                (dense_cloud(), 3, 0.5, true),
                (scan.clone(), 1, 0.5, true),
                (scan.clone(), 2, 0.25, true),
                (scan[..1000].to_vec(), 1, 0.5, true),
                (vec![point(1.0, 2.0, 3.0, 4.0, 5.0)], 1, 0.5, true),
                (untimed(&scan), 1, 0.5, false),
                (untimed(&dense_cloud()), 1, 1.0, false),
                (shared_times(&scan), 1, 0.5, false),
            ] {
                let expected = cpu_downsample(&cloud, skip, voxel);
                let actual = gpu.downsample(&cloud, skip, voxel).await.unwrap();
                assert_eq!(
                    actual.len(),
                    expected.len(),
                    "{} voxels on the device, {} on the CPU",
                    actual.len(),
                    expected.len()
                );
                let selected: std::collections::HashSet<&[u8]> =
                    cloud.iter().step_by(skip).map(bytemuck::bytes_of).collect();
                let mut differing = 0;
                for (a, b) in actual.iter().zip(&expected) {
                    if bytemuck::bytes_of(a) == bytemuck::bytes_of(b) {
                        continue;
                    }
                    differing += 1;
                    // The same voxel, in the same order, and a point of it.
                    assert_eq!(voxel_of(a, voxel), voxel_of(b, voxel));
                    assert!(selected.contains(bytemuck::bytes_of(a)));
                }
                eprintln!(
                    "{differing} of {} medoids differ for {} points, skip {skip}, voxel {voxel}",
                    expected.len(),
                    cloud.len()
                );
                if exact {
                    assert_eq!(differing, 0);
                }
            }
            assert!(gpu.downsample(&[], 1, 0.5).await.unwrap().is_empty());
        });
    }
}
