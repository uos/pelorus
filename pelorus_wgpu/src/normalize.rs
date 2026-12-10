//! The brightness normalization of the scan of photometric registration on
//! the WebGPU device, as `pelorus_localmap::normalize_scan_intensity`. It
//! runs on the scan the intensity images hold, see normalize.wgsl.

use crate::Buffer;
use crate::preprocess::{bind, bytes, pipelines, storage_entry};
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use pelorus_localmap::{NORMALIZATION_COLUMNS, NORMALIZATION_ROWS, ScanNormalization};

const SHADER: &str = concat!(
    include_str!("float.wgsl"),
    include_str!("atan.wgsl"),
    include_str!("normalize.wgsl")
);
const WORKGROUP: u32 = 64;
const CELLS: usize = NORMALIZATION_COLUMNS * NORMALIZATION_ROWS;
// Words of `counts` in normalize.wgsl: two bounds, then a count a cell.
const COUNTS: usize = 2 + CELLS;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    count: u32,
    scale: f32,
    zero: u32,
    padding: u32,
}

struct Pipelines {
    preprocessed: wgpu::ComputePipeline,
    clear: wgpu::ComputePipeline,
    accumulate: wgpu::ComputePipeline,
    means: wgpu::ComputePipeline,
    apply: wgpu::ComputePipeline,
}

/// The normalization kernels and their scratch buffers.
pub(crate) struct ScanNormalizer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    pipelines: Pipelines,
    cells: Buffer,
    counts: Buffer,
    sums: Buffer,
    normalized: Buffer,
    params: wgpu::Buffer,
}

impl ScanNormalizer {
    pub(crate) async fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Self> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut entries: Vec<_> = (0..5).map(storage_entry).collect();
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 5,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Pelorus scan normalization"),
            entries: &entries,
        });
        let [preprocessed, clear, accumulate, means, apply] = pipelines(
            device,
            "Pelorus scan normalization",
            SHADER,
            &layout,
            ["preprocessed", "clear", "accumulate", "cell_means", "apply"],
        );
        if let Some(error) = scope.pop().await {
            anyhow::bail!("WebGPU scan normalization pipeline: {error}");
        }
        use wgpu::BufferUsages as U;
        let storage = || Buffer::new(device, U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let mut normalizer = Self {
            pipelines: Pipelines {
                preprocessed,
                clear,
                accumulate,
                means,
                apply,
            },
            cells: storage(),
            counts: storage(),
            sums: storage(),
            normalized: storage(),
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Pelorus scan normalization"),
                size: size_of::<Params>() as u64,
                usage: U::UNIFORM | U::COPY_DST,
                mapped_at_creation: false,
            }),
            layout,
            device: device.clone(),
            queue: queue.clone(),
        };
        normalizer.counts.reserve(device, bytes(COUNTS))?;
        normalizer.sums.reserve(device, bytes(2 * CELLS))?;
        Ok(normalizer)
    }

    /// The normalized intensity of each point of the last scan on 0..1, NaN
    /// where it is unusable.
    pub(crate) fn normalized(&self) -> &wgpu::Buffer {
        &self.normalized.raw
    }

    /// Record the normalization of the `n` points of `points` into `encoder`.
    /// `points` holds the scan of the intensity images, five words a point
    /// with the raw intensity last. The kernels overwrite it with the
    /// normalized intensity times 255, -1 where it is unusable, which is how
    /// the images take an intensity.
    pub(crate) fn encode(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        points: &wgpu::Buffer,
        n: usize,
        normalization: ScanNormalization,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let count = u32::try_from(n)?;
        let groups = count.div_ceil(WORKGROUP);
        let limit = self.device.limits().max_compute_workgroups_per_dimension;
        ensure!(
            groups <= limit,
            "{groups} workgroups exceed the WebGPU dispatch limit {limit}"
        );
        let device = &self.device;
        self.cells.reserve(device, bytes(n))?;
        self.normalized.reserve(device, bytes(n))?;
        let params = Params {
            count,
            scale: normalization.scale,
            ..Params::zeroed()
        };
        self.queue
            .write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        let group = bind(
            device,
            &self.layout,
            &[
                points,
                &self.cells.raw,
                &self.counts.raw,
                &self.sums.raw,
                &self.normalized.raw,
                &self.params,
            ],
        );
        let k = &self.pipelines;
        let cell_groups = (CELLS as u32).div_ceil(WORKGROUP);
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_bind_group(0, &group, &[]);
        let steps = if normalization.preprocessed {
            vec![(&k.preprocessed, groups)]
        } else {
            vec![
                (&k.clear, (COUNTS as u32).div_ceil(WORKGROUP)),
                (&k.accumulate, groups),
                (&k.means, cell_groups),
                (&k.apply, groups),
            ]
        };
        for (pipeline, count) in steps {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(count, 1, 1);
        }
        Ok(())
    }
}

// normalize.wgsl hard-codes the sphere of `pelorus_localmap`.
const _: () = assert!(NORMALIZATION_COLUMNS == 90 && NORMALIZATION_ROWS == 45);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Correspondence;
    use crate::preprocess::tests::synthetic_scan;
    use crate::tests::ADAPTER_TEST;
    use pelorus_core::PointXYZIT;
    use pelorus_localmap::{IntensitySettings, NormalizedScan, normalize_scan_intensity};

    #[test]
    fn shader_validates_against_portable_webgpu() {
        let module = naga::front::wgsl::parse_str(SHADER)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(SHADER)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
        assert_eq!(size_of::<Params>(), 16);
    }

    /// Scans that reach every branch of the normalization: raw and scaled
    /// intensities, negative and missing ones, and a constant placeholder.
    fn scans() -> Vec<(&'static str, Vec<PointXYZIT>)> {
        let scan = synthetic_scan(1024);
        let mut odd = scan.clone();
        for (k, point) in odd.iter_mut().enumerate() {
            match k % 53 {
                0 => point.intensity = -0.5,
                1 => point.intensity = f32::NAN,
                2 => point.intensity = f32::INFINITY,
                3 => point.x = f32::NAN,
                4 => [point.x, point.y] = [0.0, 0.0],
                _ => {}
            }
        }
        let constant = scan
            .iter()
            .map(|&point| PointXYZIT {
                intensity: 0.25,
                ..point
            })
            .collect();
        let dark = scan
            .iter()
            .map(|&point| PointXYZIT {
                intensity: 0.0,
                ..point
            })
            .collect();
        vec![
            ("scan", scan),
            ("odd", odd),
            ("constant", constant),
            ("dark", dark),
            ("one point", synthetic_scan(1024)[1..2].to_vec()),
        ]
    }

    #[test]
    #[ignore = "requires a compute adapter"]
    fn scan_normalization_matches_cpu() {
        let _adapter_guard = ADAPTER_TEST.lock().unwrap();
        futures_lite::future::block_on(async {
            let mut gpu = Correspondence::new().await.unwrap();
            gpu.enable_intensity(IntensitySettings::default(), 1.0)
                .await
                .unwrap();
            let mut out = NormalizedScan::default();
            for (name, points) in scans() {
                for normalization in [
                    ScanNormalization::new(1.0, false),
                    ScanNormalization::new(255.0, false),
                    ScanNormalization::new(3.7, false),
                    ScanNormalization::new(1.0, true),
                ] {
                    let normalization = normalization.unwrap();
                    let expected = normalize_scan_intensity(&points, normalization, &mut out);
                    gpu.load_intensity_scan(&points, normalization).unwrap();
                    let images = gpu.intensity.as_mut().unwrap();
                    let (normalized, stored) = images.normalized_scan().await.unwrap();
                    assert_eq!(gpu.failure(), None);
                    assert_eq!(normalized.len(), points.len());
                    // The cell sums add up in no particular order, so the
                    // intensities match the CPU to rounding. Without sums
                    // they match bit for bit.
                    let tolerance = if normalization.preprocessed {
                        0.0
                    } else {
                        1e-5
                    };
                    let mut mismatches = 0;
                    let mut deviation = 0.0f32;
                    for (k, point) in expected.iter().enumerate() {
                        let cpu = point.intensity;
                        let image = if cpu.is_finite() && cpu >= 0.0 {
                            cpu * 255.0
                        } else {
                            -1.0
                        };
                        let close = |a: f32, b: f32, scale: f32| {
                            a.to_bits() == b.to_bits()
                                || a.is_nan() && b.is_nan()
                                || (a - b).abs() <= tolerance * scale
                        };
                        if cpu.is_finite() && normalized[k].is_finite() {
                            deviation = deviation.max((cpu - normalized[k]).abs());
                        }
                        if !close(cpu, normalized[k], 1.0) || !close(image, stored[k], 255.0) {
                            if mismatches < 5 {
                                eprintln!(
                                    "{name} {normalization:?} point {k}: cpu {cpu} device {} stored {}",
                                    normalized[k], stored[k]
                                );
                            }
                            mismatches += 1;
                        }
                    }
                    eprintln!("{name} {normalization:?}: largest deviation {deviation:e}");
                    assert_eq!(mismatches, 0, "{name} {normalization:?}");
                }
            }
        });
    }
}
