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

/// Inputs and outputs use the point decoder's raw/255 intensity convention.
/// Preserve scan order until this completes, including invalid point placeholders.
pub(crate) fn normalize(
    points: &mut [PointXYZIT],
    config: &PhotometricParameters,
) -> anyhow::Result<()> {
    let (width, height) = (config.width, config.height);
    anyhow::ensure!(
        !config.organized || points.len() == width * height,
        "photometric organized image expects {} points, received {}",
        width * height,
        points.len()
    );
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
            enabled: true,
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
