//! Bounded CPU map of voxel-local surface height grids.

use crate::{FxHashMap, sort_unstable_by_key};
use alloc::{boxed::Box, vec, vec::Vec};
use bytemuck::{Pod, Zeroable};
#[allow(unused_imports)]
use nalgebra::ComplexField;
use nalgebra::{Isometry3, Matrix3, Point3, SymmetricEigen, Vector3};
use pelorus_core::{PointXYZIT, Real, adaptive_execution::ExecutionMode};
#[cfg(feature = "rayon")]
use rayon::prelude::*;

const VOXEL: f32 = 0.5;
const PIXEL: f32 = 0.05;
// The longest projection of a 50 cm voxel is its 87 cm diagonal.
const SIDE: usize = 20;
const MAX_TILES: usize = 8192;
const MAX_RANGE_SQUARED: f32 = 12.0 * 12.0;
const FINE_RESOLUTION: f32 = 0.1;
const CONSTRAINTS_PER_TILE: usize = 8;
const FINE_BUDGET: usize = 800;

type Key = [i32; 3];
type Observation = (Key, Point3<f32>, f32, f32);

/// One contiguous batch for a resident device tile.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct DeviceHeightTile {
    pub slot: u32,
    pub start: u32,
    pub end: u32,
    pub reset: u32,
    pub center: [f32; 4],
    pub axes: [[f32; 4]; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct DeviceHeightObservation {
    pub position: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct DeviceHeightQuery {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub slot: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub struct DeviceHeightPixel {
    height: f32,
    supported: u32,
}

impl DeviceHeightQuery {
    pub fn evaluate(
        self,
        pixels: &[DeviceHeightPixel],
        axes: &Matrix3<f32>,
    ) -> Option<HeightMatch> {
        let i = self.x as usize;
        let j = self.y as usize;
        if !(self.x >= 0.0 && self.y >= 0.0 && i < SIDE - 1 && j < SIDE - 1) {
            return None;
        }
        let base = self.slot as usize * SIDE * SIDE + i * SIDE + j;
        let tile = pixels.get(base..base + SIDE + 2)?;
        let corners = [tile[0], tile[SIDE], tile[1], tile[SIDE + 1]];
        if corners.iter().any(|pixel| pixel.supported == 0) {
            return None;
        }
        let (height, du, dv) = Tile::interpolate(
            self.x - i as f32,
            self.y - j as f32,
            corners.map(|pixel| pixel.height),
        );
        Tile::height_match(self.z - height, du, dv, axes)
    }
}

/// The geometric residual and its derivative in the map's coordinate frame.
#[derive(Debug)]
pub struct HeightMatch {
    pub residual: f32,
    pub gradient: Vector3<f32>,
}

#[derive(Clone, Copy, Default)]
struct Pixel {
    height: f32,
    smoothed_height: f32,
    weight: f32,
    last_scan: u32,
    scans: u32,
    intensity: f32,
    smoothed_intensity: f32,
    intensity_weight: f32,
    first_intensity_scan: u32,
    last_intensity_scan: u32,
}

impl Pixel {
    fn add(&mut self, height: f32, intensity: f32, weight: f32, scan: u32) {
        if self.scans == 0 || self.last_scan != scan {
            self.scans = self.scans.saturating_add(1);
            self.last_scan = scan;
        }
        self.weight = (self.weight + weight).min(64.0);
        self.height += (height - self.height) * weight / self.weight;
        self.smoothed_height = self.height;
        if intensity.is_finite() {
            if self.intensity_weight == 0.0 {
                self.first_intensity_scan = scan;
            }
            self.intensity_weight = (self.intensity_weight + weight).min(64.0);
            self.intensity += (intensity - self.intensity) * (weight / self.intensity_weight);
            self.smoothed_intensity = self.intensity;
            self.last_intensity_scan = scan;
        }
    }
}

struct Tile {
    center: Point3<f32>,
    // Columns are the two tangents and the dominant surface normal.
    axes: Matrix3<f32>,
    pixels: Box<[Pixel]>,
    last_scan: u32,
    device_slot: Option<u32>,
}

impl Tile {
    fn fit(
        center: Point3<f32>,
        points: &[Observation],
        scan: u32,
        on_device: bool,
    ) -> Option<Self> {
        if points.len() < 20 {
            return None;
        }
        // Fit using voxel-local coordinates to keep the covariance well conditioned.
        let count = points.len() as f32;
        let mean = points
            .iter()
            .map(|(_, p, _, _)| p - center)
            .sum::<Vector3<f32>>()
            / count;
        let mut covariance = Matrix3::zeros();
        for (_, p, _, _) in points {
            let offset = p - center - mean;
            covariance += offset * offset.transpose();
        }
        let eigen = SymmetricEigen::new(covariance / count);
        let mut index = [0, 1, 2];
        index.sort_unstable_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
        if eigen.eigenvalues[index[0]] > 0.06 * 0.06 || eigen.eigenvalues[index[1]] < PIXEL * PIXEL
        {
            return None;
        }
        let axes = Matrix3::from_columns(&[
            eigen.eigenvectors.column(index[2]).into_owned(),
            eigen.eigenvectors.column(index[1]).into_owned(),
            eigen.eigenvectors.column(index[0]).into_owned(),
        ]);
        Some(Self {
            center,
            axes,
            pixels: if on_device {
                Box::default()
            } else {
                vec![Pixel::default(); SIDE * SIDE].into_boxed_slice()
            },
            last_scan: scan,
            device_slot: None,
        })
    }

    fn pixel_at(&self, point: &Point3<f32>) -> (usize, usize, f32) {
        let local = self.axes.transpose() * (point - self.center);
        let x = local.x / PIXEL + SIDE as f32 * 0.5;
        let y = local.y / PIXEL + SIDE as f32 * 0.5;
        // Voxel membership guarantees the projection lies inside the tile.
        (x as usize, y as usize, local.z)
    }

    fn insert(
        &mut self,
        points: &[Observation],
        scan: u32,
        smooth_geometry: bool,
        smooth_intensity: bool,
    ) {
        self.last_scan = scan;
        let mut dirty = [false; SIDE * SIDE];
        for (_, point, intensity, weight) in points {
            let (x, y, height) = self.pixel_at(point);
            self.pixels[x * SIDE + y].add(height, *intensity, *weight, scan);
            if smooth_geometry || (smooth_intensity && intensity.is_finite()) {
                for i in x.saturating_sub(1)..=(x + 1).min(SIDE - 1) {
                    for j in y.saturating_sub(1)..=(y + 1).min(SIDE - 1) {
                        dirty[i * SIDE + j] = true;
                    }
                }
            }
        }
        if smooth_geometry || smooth_intensity {
            for (index, _) in dirty.iter().enumerate().filter(|(_, changed)| **changed) {
                let center = self.pixels[index];
                if center.scans == 0 {
                    continue;
                }
                let (x, y) = (index / SIDE, index % SIDE);
                let mut height = 0.0;
                let mut height_support = 0.0;
                let mut intensity = 0.0;
                let mut intensity_support = 0.0;
                for i in x.saturating_sub(1)..=(x + 1).min(SIDE - 1) {
                    for j in y.saturating_sub(1)..=(y + 1).min(SIDE - 1) {
                        let neighbor = self.pixels[i * SIDE + j];
                        let weight = ((2 - i.abs_diff(x)) * (2 - j.abs_diff(y))) as f32;
                        if smooth_geometry && neighbor.scans > 0 {
                            height += weight * neighbor.height;
                            height_support += weight;
                        }
                        if neighbor.intensity_weight > 0.0 {
                            intensity += weight * neighbor.intensity;
                            intensity_support += weight;
                        }
                    }
                }
                if smooth_geometry {
                    self.pixels[index].smoothed_height = height / height_support;
                }
                if intensity_support > 0.0 {
                    self.pixels[index].smoothed_intensity = intensity / intensity_support;
                }
            }
        }
    }

    fn sample(&self, point: &Point3<f32>) -> Option<(f32, f32, f32, [Pixel; 4])> {
        if self.pixels.is_empty() {
            return None;
        }
        let local = self.axes.transpose() * (point - self.center);
        // Heights live at pixel centers, so interpolate between those centers.
        let x = local.x / PIXEL + SIDE as f32 * 0.5 - 0.5;
        let y = local.y / PIXEL + SIDE as f32 * 0.5 - 0.5;
        let i = x as usize;
        let j = y as usize;
        if !(x >= 0.0 && y >= 0.0 && i < SIDE - 1 && j < SIDE - 1) {
            return None;
        }
        let (u, v) = (x - i as f32, y - j as f32);
        let corners = [
            self.pixels[i * SIDE + j],
            self.pixels[(i + 1) * SIDE + j],
            self.pixels[i * SIDE + j + 1],
            self.pixels[(i + 1) * SIDE + j + 1],
        ];
        if corners.iter().any(|pixel| pixel.scans < 2) {
            return None;
        }
        Some((local.z, u, v, corners))
    }

    fn interpolate(u: f32, v: f32, [z00, z10, z01, z11]: [f32; 4]) -> (f32, f32, f32) {
        let left = z00 + v * (z01 - z00);
        let right = z10 + v * (z11 - z10);
        let height = left + u * (right - left);
        let du = (right - left) / PIXEL;
        let dv = ((1.0 - u) * (z01 - z00) + u * (z11 - z10)) / PIXEL;
        (height, du, dv)
    }

    fn geometry(&self, z: f32, u: f32, v: f32, corners: [Pixel; 4]) -> Option<HeightMatch> {
        let (height, du, dv) = Self::interpolate(u, v, corners.map(|pixel| pixel.smoothed_height));
        Self::height_match(z - height, du, dv, &self.axes)
    }

    fn height_match(residual: f32, du: f32, dv: f32, axes: &Matrix3<f32>) -> Option<HeightMatch> {
        if residual.abs() > 0.08 || du * du + dv * dv > 1.0 {
            return None;
        }
        Some(HeightMatch {
            residual,
            gradient: axes * Vector3::new(-du, -dv, 1.0),
        })
    }

    fn photometry(
        &self,
        u: f32,
        v: f32,
        corners: [Pixel; 4],
        intensity: f32,
    ) -> Option<HeightMatch> {
        if !intensity.is_finite()
            || corners.iter().any(|pixel| {
                pixel.intensity_weight == 0.0
                    || pixel.first_intensity_scan == pixel.last_intensity_scan
            })
        {
            return None;
        }
        let (value, du, dv) =
            Self::interpolate(u, v, corners.map(|pixel| pixel.smoothed_intensity));
        Some(HeightMatch {
            residual: intensity - value,
            gradient: self.axes * Vector3::new(-du, -dv, 0.0),
        })
    }
}

/// A local surface layer kept alongside the normal plane map.
#[derive(Default)]
pub struct HeightGridMap {
    tiles: FxHashMap<Key, Tile>,
    // Grid alignment in the computation frame. Recentring can move by a
    // distance that is not an integer multiple of the height-grid voxel size.
    phase: Vector3<f32>,
    scan: u32,
    scratch: Vec<Observation>,
    informed: bool,
    smooth_geometry: bool,
    intensity_scale: f32,
    intensity_preprocessed: bool,
    free_device_slots: Vec<u32>,
    next_device_slot: u32,
    device_batch_keys: Vec<Key>,
    mirror_device_pixels: bool,
}

impl HeightGridMap {
    pub const DEVICE_TILES: usize = MAX_TILES;
    pub const PIXELS_PER_TILE: usize = SIDE * SIDE;

    pub fn new(informed: bool, smooth_geometry: bool, intensity_scale: f32) -> Self {
        Self {
            informed,
            smooth_geometry,
            intensity_scale,
            ..Self::default()
        }
    }

    /// Retain CPU pixels for recovery after a browser device is lost.
    /// Call before the first device update so both copies start together.
    pub fn enable_device_host_fallback(&mut self) {
        assert!(self.tiles.is_empty());
        self.mirror_device_pixels = true;
    }

    pub fn set_intensity_preprocessed(&mut self, enabled: bool) {
        self.intensity_preprocessed = enabled;
    }

    pub fn uses_informed_sampling(&self) -> bool {
        self.informed || self.intensity_scale > 0.0
    }

    fn key(phase: Vector3<f32>, point: &Point3<f32>) -> Key {
        ((point.coords + phase) / VOXEL)
            .map(|v| v.floor() as i32)
            .into()
    }

    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    pub fn clear(&mut self) {
        self.tiles.clear();
        self.scratch.clear();
        self.phase = Vector3::zeros();
        self.scan = 0;
        self.free_device_slots.clear();
        self.next_device_slot = 0;
        self.device_batch_keys.clear();
    }

    pub fn shift(&mut self, metres: Vector3<f32>) {
        let shift = self.phase + metres;
        let cells = (shift / VOXEL).map(|x| x.round() as i32);
        self.phase = shift - cells.cast::<f32>() * VOXEL;
        let mut shifted = FxHashMap::with_capacity_and_hasher(self.tiles.len(), Default::default());
        for (key, mut tile) in self.tiles.drain() {
            tile.center -= metres;
            shifted.insert(core::array::from_fn(|i| key[i] - cells[i]), tile);
        }
        self.tiles = shifted;
    }

    fn stage_points(
        &mut self,
        points: &[PointXYZIT],
        pose: &Isometry3<Real>,
        mode: ExecutionMode,
        parallel_projection: bool,
    ) {
        self.scan = self.scan.wrapping_add(1);
        let pose = pose.cast::<f32>();
        self.scratch.clear();
        let project = |point: &PointXYZIT| {
            let intensity = point.intensity;
            let local = Point3::new(point.x, point.y, point.z);
            if !(local.coords.norm_squared() <= MAX_RANGE_SQUARED) {
                return None;
            }
            let point = pose * local;
            if !point.coords.iter().all(|coordinate| coordinate.is_finite()) {
                return None;
            }
            let weight = if self.informed {
                local.coords.norm().recip().min(0.5)
            } else {
                1.0
            };
            let intensity = if self.intensity_scale > 0.0 {
                intensity
            } else {
                f32::NAN
            };
            Some((Self::key(self.phase, &point), point, intensity, weight))
        };
        #[cfg(feature = "rayon")]
        if parallel_projection && points.len() >= 16_384 {
            // Preserve input order for equal voxel keys before the common sort.
            self.scratch
                .par_extend(points.par_iter().with_min_len(4096).filter_map(project));
        } else {
            self.scratch.extend(points.iter().filter_map(project));
        }
        #[cfg(not(feature = "rayon"))]
        {
            let _ = parallel_projection;
            self.scratch.extend(points.iter().filter_map(project));
        }
        sort_unstable_by_key(&mut self.scratch, |point| point.0, mode);
    }

    pub fn update(&mut self, points: &[PointXYZIT], pose: &Isometry3<Real>, mode: ExecutionMode) {
        self.stage_points(points, pose, mode, false);
        let smooth_intensity = self.intensity_scale > 0.0;
        for group in self.scratch.chunk_by(|a, b| a.0 == b.0) {
            let key = group[0].0;
            if let Some(tile) = self.tiles.get_mut(&key) {
                tile.insert(group, self.scan, self.smooth_geometry, smooth_intensity);
            } else {
                let center =
                    Point3::from(Vector3::from(key).map(|x| (x as f32 + 0.5) * VOXEL) - self.phase);
                if let Some(mut tile) = Tile::fit(center, group, self.scan, false) {
                    tile.insert(group, self.scan, self.smooth_geometry, smooth_intensity);
                    self.tiles.insert(key, tile);
                }
            }
        }
        self.evict();
    }

    fn evict(&mut self) {
        if self.tiles.len() > MAX_TILES {
            let mut ages: Vec<_> = self
                .tiles
                .iter()
                .map(|(key, tile)| (self.scan.wrapping_sub(tile.last_scan), *key))
                .collect();
            let drop_count = ages.len() - MAX_TILES;
            ages.select_nth_unstable_by(drop_count, |a, b| b.cmp(a));
            for (_, key) in &ages[..drop_count] {
                if let Some(slot) = self.tiles.remove(key).and_then(|tile| tile.device_slot) {
                    self.free_device_slots.push(slot);
                }
            }
        }
    }

    /// Keep voxel ownership and plane fitting on the host. The device owns the
    /// pixel values, and slots are recycled only after selecting the retained map.
    pub fn stage_device_update(
        &mut self,
        points: &[PointXYZIT],
        pose: &Isometry3<Real>,
        mode: ExecutionMode,
        parallel_projection: bool,
        tiles: &mut Vec<DeviceHeightTile>,
        pixels: &mut Vec<DeviceHeightObservation>,
    ) -> u32 {
        self.stage_points(points, pose, mode, parallel_projection);
        self.device_batch_keys.clear();
        tiles.clear();
        pixels.clear();
        for group in self.scratch.chunk_by(|a, b| a.0 == b.0) {
            let key = group[0].0;
            let tile = match self.tiles.entry(key) {
                hashbrown::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                hashbrown::hash_map::Entry::Vacant(entry) => {
                    let center = Point3::from(
                        Vector3::from(key).map(|x| (x as f32 + 0.5) * VOXEL) - self.phase,
                    );
                    let Some(tile) =
                        Tile::fit(center, group, self.scan, !self.mirror_device_pixels)
                    else {
                        continue;
                    };
                    entry.insert(tile)
                }
            };
            tile.last_scan = self.scan;
            if self.mirror_device_pixels {
                tile.insert(group, self.scan, false, false);
            }
            let start = pixels.len() as u32;
            pixels.extend(group.iter().map(|(_, p, _, _)| DeviceHeightObservation {
                position: [p.x, p.y, p.z, 0.0],
            }));
            tiles.push(DeviceHeightTile {
                slot: tile.device_slot.unwrap_or(u32::MAX),
                start,
                end: pixels.len() as u32,
                reset: u32::from(tile.device_slot.is_none()),
                center: [tile.center.x, tile.center.y, tile.center.z, 0.0],
                axes: core::array::from_fn(|i| {
                    let axis = tile.axes.column(i);
                    [axis.x, axis.y, axis.z, 0.0]
                }),
            });
            self.device_batch_keys.push(key);
        }
        // All staged tiles have the newest scan. Eviction can touch one only
        // when this scan alone contains more tiles than the map holds.
        let may_evict_staged = tiles.len() > MAX_TILES;
        self.evict();
        let mut keys = self.device_batch_keys.iter();
        tiles.retain_mut(|batch| {
            let key = keys.next().unwrap();
            if batch.reset == 0 && !may_evict_staged {
                return true;
            }
            let Some(tile) = self.tiles.get_mut(key) else {
                return false;
            };
            batch.slot = *tile.device_slot.get_or_insert_with(|| {
                self.free_device_slots.pop().unwrap_or_else(|| {
                    let slot = self.next_device_slot;
                    self.next_device_slot += 1;
                    assert!((slot as usize) < MAX_TILES);
                    slot
                })
            });
            true
        });
        self.scan
    }

    pub fn device_query(
        &self,
        point: &Point3<f32>,
        plane_normal: &Vector3<f32>,
    ) -> Option<(DeviceHeightQuery, &Matrix3<f32>)> {
        let tile = self.tiles.get(&Self::key(self.phase, point))?;
        if tile.axes.column(2).dot(plane_normal).abs() < 0.9 {
            return None;
        }
        let local = tile.axes.transpose() * (point - tile.center);
        Some((
            DeviceHeightQuery {
                x: local.x / PIXEL + SIDE as f32 * 0.5 - 0.5,
                y: local.y / PIXEL + SIDE as f32 * 0.5 - 0.5,
                z: local.z,
                slot: tile.device_slot?,
            },
            &tile.axes,
        ))
    }

    pub fn query(&self, point: &Point3<f32>, plane_normal: &Vector3<f32>) -> Option<HeightMatch> {
        let tile = self.tiles.get(&Self::key(self.phase, point))?;
        if tile.axes.column(2).dot(plane_normal).abs() < 0.9 {
            return None;
        }
        let (z, u, v, corners) = tile.sample(point)?;
        tile.geometry(z, u, v, corners)
    }

    /// Prepare registration intensities in the normalized 0..1 convention.
    /// Synchronization supplies raw-scale values, including projected images.
    /// Legacy input uses local brightness normalization on a coarse sphere.
    pub fn normalize_scan_intensity(&self, points: &[PointXYZIT]) -> Option<Vec<PointXYZIT>> {
        if self.intensity_scale <= 0.0 {
            return None;
        }
        if self.intensity_preprocessed {
            return Some(
                points
                    .iter()
                    .map(|&point| PointXYZIT {
                        intensity: point.intensity / 255.0,
                        ..point
                    })
                    .collect(),
            );
        }
        let (min, max) = points
            .iter()
            .map(|point| point.intensity)
            .filter(|value| value.is_finite() && *value > 0.0)
            .fold((f32::INFINITY, 0.0_f32), |(min, max), value| {
                (min.min(value), max.max(value))
            });
        if max - min < 1e-4 {
            // Some point layouts supply a constant placeholder for missing intensity.
            return Some(
                points
                    .iter()
                    .map(|&point| PointXYZIT {
                        intensity: f32::NAN,
                        ..point
                    })
                    .collect(),
            );
        }
        const COLS: usize = 90;
        const ROWS: usize = 45;
        let angular_bin = |p: &PointXYZIT| {
            let az = nalgebra::RealField::atan2(p.y, p.x) / core::f32::consts::TAU + 0.5;
            let radius = Vector3::new(p.x, p.y, 0.0).norm();
            let el = nalgebra::RealField::atan2(p.z, radius) / core::f32::consts::PI + 0.5;
            (
                ((az * COLS as f32) as usize) % COLS,
                ((el * ROWS as f32) as usize).min(ROWS - 1),
            )
        };
        let mut bins = vec![(0.0_f32, 0_u32); COLS * ROWS];
        let indices: Vec<_> = points.iter().map(angular_bin).collect();
        for (point, &(col, row)) in points.iter().zip(&indices) {
            let value = point.intensity * self.intensity_scale;
            if value.is_finite() && value > 0.0 {
                let bin = &mut bins[row * COLS + col];
                bin.0 += value;
                bin.1 += 1;
            }
        }
        let mut means = vec![0.0; bins.len()];
        for row in 0..ROWS {
            for col in 0..COLS {
                let mut sum = 0.0;
                let mut count = 0;
                for y in row.saturating_sub(1)..=(row + 1).min(ROWS - 1) {
                    for x in [((col + COLS - 1) % COLS), col, (col + 1) % COLS] {
                        let (s, n) = bins[y * COLS + x];
                        sum += s;
                        count += n;
                    }
                }
                means[row * COLS + col] = sum / (count + 1) as f32;
            }
        }
        Some(
            points
                .iter()
                .zip(indices)
                .map(|(&point, (col, row))| {
                    let value = point.intensity * self.intensity_scale;
                    let intensity = if value.is_finite() && value > 0.0 {
                        ((140.0 / 255.0) * value / (means[row * COLS + col] + 1.0 / 255.0)).min(1.0)
                    } else {
                        f32::NAN
                    };
                    PointXYZIT { intensity, ..point }
                })
                .collect(),
        )
    }

    /// Keep a bounded set of fine samples distributed across informative tiles.
    /// Geometry and intensity rank independently in the underconstrained subspace.
    pub fn sample_informed(
        &self,
        points: &[PointXYZIT],
        pose: &Isometry3<f32>,
        weak: &Matrix3<f32>,
    ) -> (Vec<PointXYZIT>, Vec<PointXYZIT>) {
        let mut geometry = Vec::new();
        let mut intensity = Vec::new();
        let mut seen = FxHashMap::default();
        for &point in points {
            let local = Point3::new(point.x, point.y, point.z);
            if !(local.coords.norm_squared() <= MAX_RANGE_SQUARED) {
                continue;
            }
            let world = pose * local;
            let key = Self::key(self.phase, &world);
            let Some(tile) = self.tiles.get(&key) else {
                continue;
            };
            let fine: Key = (world.coords / FINE_RESOLUTION)
                .map(|v| v.floor() as i32)
                .into();
            if seen.contains_key(&fine) {
                continue;
            }
            let Some((z, u, v, corners)) = tile.sample(&world) else {
                continue;
            };
            let Some(height) = tile.geometry(z, u, v, corners) else {
                continue;
            };
            seen.insert(fine, ());
            let normal = tile.axes.column(2);
            if self.informed {
                let tangent = height.gradient - normal;
                let score = (weak * tangent).norm();
                if score > 0.08 {
                    geometry.push((score, key, point));
                }
            }
            let ray = world - Point3::from(pose.translation.vector);
            if self.intensity_scale > 0.0
                && normal.dot(&ray).abs() > 0.035 * ray.norm()
                && let Some(photo) = tile.photometry(u, v, corners, point.intensity)
            {
                let score = (weak * photo.gradient).norm();
                if score > 0.15 && photo.residual.abs() < 0.30 {
                    intensity.push((score, key, point));
                }
            }
        }
        (Self::rank_samples(geometry), Self::rank_samples(intensity))
    }

    fn rank_samples(mut candidates: Vec<(f32, Key, PointXYZIT)>) -> Vec<PointXYZIT> {
        candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let mut per_tile = FxHashMap::default();
        candidates
            .into_iter()
            .filter_map(|(_, key, point)| {
                let count = per_tile.entry(key).or_insert(0);
                if *count == CONSTRAINTS_PER_TILE {
                    return None;
                }
                *count += 1;
                Some(point)
            })
            .take(FINE_BUDGET)
            .collect()
    }

    pub fn query_fine(&self, point: &Point3<f32>, intensity: Option<f32>) -> Option<HeightMatch> {
        let tile = self.tiles.get(&Self::key(self.phase, point))?;
        let (z, u, v, corners) = tile.sample(point)?;
        let height = tile.geometry(z, u, v, corners)?;
        if let Some(intensity) = intensity {
            tile.photometry(u, v, corners, intensity)
                .filter(|photo| photo.residual.abs() < 0.30)
        } else {
            Some(height)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intensity_constrains_translation_along_a_flat_tile() {
        let points: Vec<_> = (1..=24)
            .flat_map(|i| {
                (1..=24).map(move |j| {
                    let x = i as f32 * 0.02;
                    let y = j as f32 * 0.02;
                    PointXYZIT::from_p(Point3::new(x, y, 0.25), 0.2 + x, 0.0)
                })
            })
            .collect();
        let mut map = HeightGridMap::new(true, true, 2.5);
        let pose = Isometry3::identity();
        let point = Point3::new(0.35, 0.31, 0.25);
        map.update(&points, &pose, ExecutionMode::Sequential);
        assert!(map.query_fine(&point, Some(0.55)).is_none());
        map.update(&points, &pose, ExecutionMode::Sequential);
        let height = map.query_fine(&point, None).unwrap();
        let intensity = map.query_fine(&point, Some(0.55)).unwrap();
        assert!(height.gradient.x.abs() < 1e-4);
        assert!(intensity.gradient.x < -0.5);
        assert!(intensity.gradient.z.abs() < 1e-4);
        let photo = |p| map.query_fine(&p, Some(0.55)).unwrap().residual;
        let delta = 1e-4_f32 * Vector3::x();
        assert!(
            ((photo(point + delta) - photo(point - delta)) / 2e-4 - intensity.gradient.x).abs()
                < 1e-3
        );

        let (_, selected) = map.sample_informed(
            &points,
            &Isometry3::identity(),
            &(Vector3::x() * Vector3::x().transpose()),
        );
        assert!(!selected.is_empty() && selected.len() <= CONSTRAINTS_PER_TILE);
        let (_, selected) = map.sample_informed(
            &points,
            &Isometry3::identity(),
            &(Vector3::z() * Vector3::z().transpose()),
        );
        assert!(selected.is_empty());
    }

    #[test]
    fn constant_intensity_placeholders_are_not_used_as_texture() {
        let points = [PointXYZIT::from_p(Point3::new(1.0, 0.0, 0.0), 1.0, 0.0); 4];
        let map = HeightGridMap::new(false, false, 2.5);
        let scan = map.normalize_scan_intensity(&points).unwrap();
        assert!(scan.iter().all(|point| point.intensity.is_nan()));
        assert!(
            HeightGridMap::default()
                .normalize_scan_intensity(&points)
                .is_none()
        );
    }

    #[test]
    fn height_residual_requires_repeat_support_and_keeps_its_gradient_after_recentering() {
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
        let mut map = HeightGridMap::default();
        let pose = Isometry3::identity();
        let point = Point3::new(0.35, 0.31, 0.26);
        let normal = Vector3::z();
        map.update(&points, &pose, ExecutionMode::Sequential);
        assert_eq!(map.tile_count(), 1);
        assert!(map.query(&point, &normal).is_none());
        map.update(&points, &pose, ExecutionMode::Sequential);
        let matched = map.query(&point, &normal).unwrap();
        assert!(matched.gradient.x.abs() > 0.1);
        for axis in 0..3 {
            let mut delta = Vector3::zeros();
            delta[axis] = 1e-4;
            let forward = map.query(&(point + delta), &normal).unwrap().residual;
            let backward = map.query(&(point - delta), &normal).unwrap().residual;
            assert!(((forward - backward) / 2e-4 - matched.gradient[axis]).abs() < 1e-3);
        }
        assert!(map.query(&point, &Vector3::x()).is_none());

        let shift = Vector3::new(0.62, -1.11, 0.101);
        map.shift(shift);
        let shifted = map.query(&(point - shift), &normal).unwrap();
        assert!((shifted.residual - matched.residual).abs() < 1e-6);
        assert!((shifted.gradient - matched.gradient).norm() < 1e-5);
        map.clear();
        assert!(map.query(&(point - shift), &normal).is_none());
        assert_eq!(map.tile_count(), 0);
    }
}
