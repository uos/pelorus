//! Raw-scan intensity projection and brightness normalization.
//! Image filtering follows COIN-BIEVR's published preprocessing order.
use alloc::{vec, vec::Vec};
use pelorus_core::{PhotometricParameters, PointXYZIT};

fn reflect(index: isize, size: usize, repeat_edge: bool) -> usize {
    if size == 1 {
        return 0;
    }
    let period = if repeat_edge { 2 * size } else { 2 * size - 2 } as isize;
    let index = index.rem_euclid(period) as usize;
    if index < size {
        index
    } else if repeat_edge {
        2 * size - index - 1
    } else {
        2 * size - index - 2
    }
}

fn convolve(
    image: &[f32],
    width: usize,
    height: usize,
    kernel: &[f32],
    vertical: bool,
) -> Vec<f32> {
    let mut output = vec![0.0; image.len()];
    let radius = (kernel.len() / 2) as isize;
    for y in 0..height {
        for x in 0..width {
            let mut value = 0.0;
            for (i, coefficient) in kernel.iter().enumerate() {
                let offset = i as isize - radius;
                let (u, v) = if vertical {
                    (x, reflect(y as isize + offset, height, false))
                } else {
                    (reflect(x as isize + offset, width, false), y)
                };
                value += coefficient * image[v * width + u];
            }
            output[y * width + x] = value;
        }
    }
    output
}

fn box_sum(image: &[f32], width: usize, height: usize, window: [usize; 2]) -> Vec<f32> {
    let mut horizontal = vec![0.0; image.len()];
    let rx = (window[0] / 2) as isize;
    for y in 0..height {
        let mut sum = (-rx..=rx)
            .map(|x| image[y * width + reflect(x, width, true)])
            .sum::<f32>();
        for x in 0..width {
            horizontal[y * width + x] = sum;
            sum += image[y * width + reflect(x as isize + rx + 1, width, true)]
                - image[y * width + reflect(x as isize - rx, width, true)];
        }
    }
    let mut output = vec![0.0; image.len()];
    let ry = (window[1] / 2) as isize;
    for x in 0..width {
        let mut sum = (-ry..=ry)
            .map(|y| horizontal[reflect(y, height, true) * width + x])
            .sum::<f32>();
        for y in 0..height {
            output[y * width + x] = sum;
            sum += horizontal[reflect(y as isize + ry + 1, height, true) * width + x]
                - horizontal[reflect(y as isize - ry, height, true) * width + x];
        }
    }
    output
}

fn mask(image: &mut [f32], config: &PhotometricParameters, value: f32) {
    for &[x, y, width, height] in &config.masks {
        for row in y.min(config.height)..y.saturating_add(height).min(config.height) {
            for col in x.min(config.width)..x.saturating_add(width).min(config.width) {
                image[row * config.width + col] = value;
            }
        }
    }
}

/// An organized image needs exactly one point per pixel.
fn check_shape(points: usize, config: &PhotometricParameters) -> anyhow::Result<()> {
    let pixels = config.width * config.height;
    anyhow::ensure!(
        !config.organized || points == pixels,
        "photometric organized image expects {pixels} points, received {points}"
    );
    Ok(())
}

/// Words of the device parameter block header.
const HEADER_WORDS: usize = 20;

/// The parameter block of the device kernels for `points` points, as 32-bit
/// words. The header holds, by word: 0 organized, 1 width, 2 height, 3 upper
/// and 4 lower field of view edge, 5 field of view span, 6 width and 7 height
/// as floats, 8 intensity scale, 9 and 10 box window radii, 11 high-pass and
/// 12 low-pass FIR length, 13 mask count, 14 point count, then the start words
/// of 15 the row offsets, 16 the high-pass and 17 the low-pass FIR and 18 the
/// masks. Floats are stored by their bits. Row offsets are reduced to
/// 0..width, masks are clipped to the image as [column start, column end, row
/// start, row end).
pub fn device_params(points: usize, config: &PhotometricParameters) -> Vec<u32> {
    let (width, height) = (config.width, config.height);
    let offsets = if config.organized { height } else { 0 };
    let hp_start = HEADER_WORDS + offsets;
    let lp_start = hp_start + config.high_pass_fir.len();
    let mask_start = lp_start + config.low_pass_fir.len();
    let mut words = vec![0u32; mask_start + 4 * config.masks.len()];
    let header = [
        u32::from(config.organized),
        width as u32,
        height as u32,
        config.fov_up_deg.to_bits(),
        config.fov_down_deg.to_bits(),
        (config.fov_up_deg - config.fov_down_deg).to_bits(),
        (width as f32).to_bits(),
        (height as f32).to_bits(),
        config.intensity_scale.to_bits(),
        (config.window[0] / 2) as u32,
        (config.window[1] / 2) as u32,
        config.high_pass_fir.len() as u32,
        config.low_pass_fir.len() as u32,
        config.masks.len() as u32,
        points as u32,
        HEADER_WORDS as u32,
        hp_start as u32,
        lp_start as u32,
        mask_start as u32,
        0,
    ];
    words[..HEADER_WORDS].copy_from_slice(&header);
    for row in 0..offsets {
        let offset = i64::from(config.offset_lut.get(row).copied().unwrap_or(0));
        words[HEADER_WORDS + row] = offset.rem_euclid(width as i64) as u32;
    }
    for (word, value) in words[hp_start..]
        .iter_mut()
        .zip(config.high_pass_fir.iter().chain(&config.low_pass_fir))
    {
        *word = value.to_bits();
    }
    for (i, &[x, y, w, h]) in config.masks.iter().enumerate() {
        words[mask_start + 4 * i..mask_start + 4 * i + 4].copy_from_slice(&[
            x.min(width) as u32,
            x.saturating_add(w).min(width) as u32,
            y.min(height) as u32,
            y.saturating_add(h).min(height) as u32,
        ]);
    }
    words
}

/// Normalizes on the device registration runs on, see
/// [`crate::set_preprocessing_device`], else on the first available in the
/// order CUDA, Metal, Vulkan, ROCm, the order of the downsample. Returns
/// false without a backend, then the points are unchanged.
#[cfg(device_backend)]
pub(crate) fn normalize_on_backend(
    points: &mut [PointXYZIT],
    config: &PhotometricParameters,
) -> anyhow::Result<bool> {
    check_shape(points.len(), config)?;
    if points.is_empty() {
        return Ok(true);
    }
    let params = device_params(points.len(), config);
    let mut intensities = vec![0.0f32; points.len()];
    let mut done = false;
    #[cfg(feature = "cuda")]
    {
        static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !done
            && crate::preprocesses_on(pelorus_core::ComputeBackend::Cuda)
            && *AVAILABLE.get_or_init(pelorus_cuda::is_available)
        {
            done = crate::CUDA_DOWNSAMPLE_STREAM.with(|stream| {
                pelorus_cuda::photometric_normalize_cuda(stream, points, &params, &mut intensities)
            });
        }
    }
    #[cfg(feature = "metal")]
    {
        static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !done
            && crate::preprocesses_on(pelorus_core::ComputeBackend::Metal)
            && *AVAILABLE.get_or_init(pelorus_metal::is_available)
        {
            done = crate::METAL_DOWNSAMPLE_STREAM.with(|stream| {
                pelorus_metal::photometric_normalize_metal(
                    stream,
                    points,
                    &params,
                    &mut intensities,
                )
            });
        }
    }
    #[cfg(feature = "vulkan")]
    {
        static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !done
            && crate::preprocesses_on(pelorus_core::ComputeBackend::Vulkan)
            && *AVAILABLE.get_or_init(pelorus_vulkan::is_available)
        {
            done = crate::VULKAN_DOWNSAMPLE_STREAM.with(|stream| {
                pelorus_vulkan::photometric_normalize_vulkan(
                    stream,
                    points,
                    &params,
                    &mut intensities,
                )
            });
        }
    }
    // After Vulkan, as in `parallelism.backend = Auto`.
    #[cfg(feature = "rocm")]
    {
        static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !done
            && crate::preprocesses_on(pelorus_core::ComputeBackend::Rocm)
            && *AVAILABLE.get_or_init(pelorus_rocm::is_available)
        {
            done = crate::ROCM_DOWNSAMPLE_STREAM.with(|stream| {
                pelorus_rocm::photometric_normalize_rocm(stream, points, &params, &mut intensities)
            });
        }
    }
    if done {
        for (point, intensity) in points.iter_mut().zip(intensities) {
            point.intensity = intensity;
        }
    }
    Ok(done)
}

/// Inputs and outputs use the point decoder's raw/255 intensity convention.
/// Preserve scan order until this completes, including invalid point placeholders.
pub fn normalize(points: &mut [PointXYZIT], config: &PhotometricParameters) -> anyhow::Result<()> {
    let (width, height) = (config.width, config.height);
    check_shape(points.len(), config)?;
    let mut image = vec![0.0; width * height];
    let mut indices = Vec::with_capacity(points.len());
    for (index, point) in points.iter().enumerate() {
        let pixel = if config.organized {
            let row = index / width;
            let offset = config.offset_lut.get(row).copied().unwrap_or(0) as i64;
            let col = (index as i64 % width as i64 + offset).rem_euclid(width as i64) as usize;
            Some(row * width + col)
        } else {
            let elevation =
                libm::atan2f(point.z, libm::sqrtf(point.x * point.x + point.y * point.y))
                    .to_degrees();
            let azimuth = libm::atan2f(point.y, point.x);
            let row = ((config.fov_up_deg - elevation) / (config.fov_up_deg - config.fov_down_deg)
                * height as f32) as usize;
            let col = ((azimuth + core::f32::consts::PI) / core::f32::consts::TAU * width as f32)
                as usize
                % width;
            (elevation.is_finite()
                && azimuth.is_finite()
                && elevation <= config.fov_up_deg
                && elevation >= config.fov_down_deg
                && row < height)
                .then_some(row * width + col)
        };
        if let Some(pixel) = pixel {
            let value = point.intensity * 255.0 * config.intensity_scale;
            image[pixel] = if value.is_finite() {
                value.max(0.0)
            } else {
                0.0
            };
        }
        indices.push(pixel);
    }
    if !config.organized {
        mask(&mut image, config, 0.0);
    }
    if !config.high_pass_fir.is_empty() && !config.low_pass_fir.is_empty() {
        let high = convolve(&image, width, height, &config.high_pass_fir, true);
        let lines = convolve(&high, width, height, &config.low_pass_fir, false);
        for (value, line) in image.iter_mut().zip(lines) {
            *value = (*value - line).max(0.0);
        }
    }
    let sum = box_sum(&image, width, height, config.window);
    let valid: Vec<_> = image
        .iter()
        .map(|value| if *value > 0.0 { 1.0 } else { 0.0 })
        .collect();
    let count = box_sum(&valid, width, height, config.window);
    for ((value, sum), count) in image.iter_mut().zip(sum).zip(count) {
        *value = (140.0 * *value / (sum / (count + 1.0) + 1.0)).clamp(0.0, 255.0) / 255.0;
    }
    if config.organized {
        mask(&mut image, config, -1.0);
    }
    for (point, pixel) in points.iter_mut().zip(indices) {
        point.intensity = pixel.map_or(-1.0, |index| image[index]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> PhotometricParameters {
        PhotometricParameters {
            organized: true,
            width: 3,
            height: 1,
            fov_up_deg: 90.0,
            fov_down_deg: -90.0,
            window: [3, 1],
            offset_lut: vec![],
            high_pass_fir: vec![],
            low_pass_fir: vec![],
            masks: vec![],
            intensity_scale: 1.0,
        }
    }

    #[test]
    fn box_filter_matches_reflected_neighborhoods() {
        let values = [1.0, 3.0, 0.0, 4.0, 5.0, 7.0];
        let actual = box_sum(&values, 3, 2, [5, 3]);
        for y in 0..2 {
            for x in 0..3 {
                let mut expected = 0.0;
                for dy in -1..=1 {
                    for dx in -2..=2 {
                        expected += values[reflect(y as isize + dy, 2, true) * 3
                            + reflect(x as isize + dx, 3, true)];
                    }
                }
                assert_eq!(actual[y * 3 + x], expected);
            }
        }
    }

    #[test]
    fn raw_intensity_normalization_keeps_zero_pixels_out_of_mean() {
        let mut points: Vec<_> = [2.0, 0.0, 8.0]
            .into_iter()
            .map(|value| PointXYZIT {
                x: 1.0,
                y: 0.0,
                z: 0.0,
                timestamp: 0.0,
                intensity: value / 255.0,
            })
            .collect();
        normalize(&mut points, &config()).unwrap();
        // Reflected neighborhoods are [2,2,0], [2,0,8], and [0,8,8].
        let expected = [
            140.0 * 2.0 / (4.0 / 3.0 + 1.0),
            0.0,
            140.0 * 8.0 / (16.0 / 3.0 + 1.0),
        ];
        for (point, expected) in points.iter().zip(expected) {
            assert!((point.intensity * 255.0 - expected).abs() < 1e-4);
        }
    }

    /// A 64-beam spinning scan of a room with a ground plane, in scan order
    /// with one row per beam. Beams have their own gain, which the FIR filters
    /// remove. Some returns are missing and some point outside the field of
    /// view.
    #[cfg(device_backend)]
    fn synthetic_scan(columns: usize) -> Vec<PointXYZIT> {
        let mut points = Vec::with_capacity(64 * columns);
        for ring in 0..64 {
            let elevation = (52.0 - ring as f32 * 104.0 / 63.0).to_radians();
            let gain = 1.0 + 0.3 * ((ring % 4) as f32 - 1.5) / 1.5;
            for column in 0..columns {
                let index = ring * columns + column;
                let azimuth = column as f32 / columns as f32 * core::f32::consts::TAU
                    - core::f32::consts::PI
                    + 0.001 * ((index * 7919) % 13) as f32;
                let (sin_e, cos_e) = libm::sincosf(elevation);
                let (sin_a, cos_a) = libm::sincosf(azimuth);
                let wall = 8.0 / cos_a.abs().max(sin_a.abs() * 1.6);
                let ground = if sin_e < 0.0 { 1.6 / -sin_e } else { f32::MAX };
                let range = wall.min(ground) / cos_e.max(0.05);
                let range = range.min(60.0) * (1.0 + 0.01 * libm::sinf(index as f32));
                let mut point = PointXYZIT {
                    x: range * cos_e * cos_a,
                    y: range * cos_e * sin_a,
                    z: range * sin_e,
                    timestamp: index as f32 * 1e-6,
                    intensity: gain
                        * (40.0
                            + 30.0 * libm::sinf(azimuth * 7.0)
                            + 15.0 * libm::cosf(range * 3.0)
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

    fn filters(parameters: &mut PhotometricParameters) {
        parameters.high_pass_fir = vec![-0.25, 0.5, -0.25];
        parameters.low_pass_fir = vec![0.1, 0.2, 0.4, 0.2, 0.1];
        parameters.masks = vec![[10, 5, 20, 8], [300, 60, 100, 100]];
        parameters.window = [31, 7];
    }

    #[cfg(device_backend)]
    fn unorganized() -> PhotometricParameters {
        let mut parameters = config();
        parameters.organized = false;
        parameters.width = 360;
        parameters.height = 64;
        parameters.fov_up_deg = 53.0;
        parameters.fov_down_deg = -53.0;
        parameters.intensity_scale = 1.3;
        filters(&mut parameters);
        parameters
    }

    fn organized() -> PhotometricParameters {
        let mut parameters = config();
        parameters.width = 512;
        parameters.height = 64;
        parameters.offset_lut = (0..64)
            .map(|row| (row % 4) * 3 - 4 + 512 * (row % 3 - 1))
            .collect();
        filters(&mut parameters);
        parameters
    }

    #[test]
    fn device_params_layout() {
        let parameters = organized();
        let words = device_params(64 * 512, &parameters);
        assert_eq!(words[1], 512);
        assert_eq!(words[14], 64 * 512);
        assert_eq!(
            words[words[15] as usize + 1],
            (-1i32 - 512).rem_euclid(512) as u32
        );
        assert_eq!(f32::from_bits(words[words[17] as usize + 2]), 0.4);
        let masks = words[18] as usize;
        assert_eq!(words[masks + 4..masks + 8], [300, 400, 60, 64]);
    }

    /// Runs the backend and the CPU on the same scan. None without a device.
    #[cfg(device_backend)]
    fn backend_and_cpu(
        points: &[PointXYZIT],
        parameters: &PhotometricParameters,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        let mut device = points.to_vec();
        if !normalize_on_backend(&mut device, parameters).unwrap() {
            std::eprintln!("no GPU backend available, skipping");
            return None;
        }
        let mut cpu = points.to_vec();
        normalize(&mut cpu, parameters).unwrap();
        Some((
            device.iter().map(|p| p.intensity).collect(),
            cpu.iter().map(|p| p.intensity).collect(),
        ))
    }

    /// CUDA and Vulkan match the CPU bit for bit. Metal sums the box windows
    /// in a different order, so it matches within a tight tolerance.
    #[cfg(device_backend)]
    fn assert_backend_matches(points: &[PointXYZIT], parameters: &PhotometricParameters) {
        let Some((device, cpu)) = backend_and_cpu(points, parameters) else {
            return;
        };
        let valid = cpu.iter().filter(|v| **v >= 0.0).count();
        assert!(valid > points.len() / 2, "only {valid} points have a pixel");
        let differing: Vec<_> = device
            .iter()
            .zip(&cpu)
            .enumerate()
            .filter(|(_, (a, b))| a.to_bits() != b.to_bits())
            .collect();
        if cfg!(any(feature = "cuda", feature = "rocm", feature = "vulkan")) {
            assert!(
                differing.is_empty(),
                "{} of {} intensities differ, first {:?}",
                differing.len(),
                cpu.len(),
                &differing[..differing.len().min(8)]
            );
        } else {
            let largest = differing
                .iter()
                .map(|(_, (a, b))| (**a - **b).abs())
                .fold(0.0f32, f32::max);
            assert!(largest <= 5e-5, "intensities differ by up to {largest}");
            assert!(
                device
                    .iter()
                    .zip(&cpu)
                    .all(|(a, b)| (*a < 0.0) == (*b < 0.0))
            );
        }
    }

    #[cfg(device_backend)]
    #[test]
    fn backend_matches_cpu_unorganized() {
        let mut parameters = unorganized();
        assert_backend_matches(&synthetic_scan(600), &parameters);
        parameters.high_pass_fir.clear();
        parameters.masks.clear();
        assert_backend_matches(&synthetic_scan(600), &parameters);
    }

    #[cfg(device_backend)]
    #[test]
    fn backend_matches_cpu_organized() {
        let mut parameters = organized();
        assert_backend_matches(&synthetic_scan(512), &parameters);
        parameters.offset_lut.clear();
        parameters.window = [5, 1];
        assert_backend_matches(&synthetic_scan(512), &parameters);
    }

    #[cfg(device_backend)]
    #[test]
    fn backend_rejects_organized_shape_mismatch() {
        assert!(normalize_on_backend(&mut synthetic_scan(100), &organized()).is_err());
    }

    #[test]
    fn organized_shape_mismatch_is_an_error() {
        assert!(normalize(&mut [], &config()).is_err());
    }

    #[test]
    fn spherical_points_outside_fov_are_invalidated() {
        let mut parameters = config();
        parameters.organized = false;
        parameters.fov_up_deg = 50.0;
        parameters.fov_down_deg = -10.0;
        let mut points = [PointXYZIT {
            x: 0.0,
            y: 0.0,
            z: 1.0,
            timestamp: 0.0,
            intensity: 1.0,
        }];
        normalize(&mut points, &parameters).unwrap();
        assert_eq!(points[0].intensity, -1.0);
    }
}
