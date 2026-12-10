//! Intensity images in the voxels of the local map, for photometric
//! registration along the directions the plane geometry constrains least.
//!
//! The photometric model follows COIN-BIEVR. An image belongs to one voxel of
//! the local map and shares its slot, key, eviction and recentring. It keeps its
//! own running point sums, since the maturity-weighted voxel distribution
//! rejects points far from its first observation, which would leave sparsely
//! seen voxels without an image. From four points on, the sums give the plane
//! frame of the image, and later scans fill its pixels. The frame is refitted
//! and the image reprojected when the normal turns by more than the normal
//! tolerance. Pixels are means weighted by inverse range, updated once per scan
//! so the result does not depend on the order of the points. A single
//! observation makes a pixel valid.

use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use nalgebra::ComplexField;
use nalgebra::{Isometry3, Matrix2, Matrix3, Point3, SymmetricEigen, Vector2, Vector3};
use pelorus_core::PointXYZIT;

pub(crate) type Cell = [i32; 3];

/// Settings of the intensity images and the photometric rows.
#[derive(Clone, Copy, Debug)]
pub struct IntensitySettings {
    pub pixel_size: f64,
    pub normal_tolerance_deg: f64,
    /// Voxels that hold images at most. Beyond it, images go in the order the
    /// map evicts voxels.
    pub max_images: usize,
    pub downsample_resolution: f64,
    /// Voxels with photometric rows per scan.
    pub voxels: usize,
    pub min_incidence_deg: f64,
    /// Metres per raw intensity unit of the photometric residual.
    pub weight: f64,
    /// Huber threshold of the photometric residual in metres.
    pub huber: f64,
}

impl Default for IntensitySettings {
    fn default() -> Self {
        Self {
            pixel_size: 0.05,
            normal_tolerance_deg: 3.0,
            max_images: 8_000,
            downsample_resolution: 0.1,
            voxels: 100,
            min_incidence_deg: 15.0,
            weight: 0.0015,
            huber: 0.1,
        }
    }
}

const MIN_POINTS: usize = 4;

/// One scan point selected for a photometric row. Intensity is on the raw
/// 0..255 scale.
#[derive(Clone, Copy, Debug)]
pub struct IntensitySample {
    pub point: Point3<f64>,
    pub intensity: f64,
}

/// A residual and its derivative with respect to the world position of the point.
#[derive(Clone, Copy, Debug)]
pub struct PhotometricResidual {
    pub residual: f64,
    pub gradient: Vector3<f64>,
}

/// A map point on its way into an image.
#[derive(Clone, Copy)]
pub(crate) struct MapPoint {
    pub(crate) position: Point3<f64>,
    pub(crate) weight: f32,
    pub(crate) intensity: f32,
}

impl MapPoint {
    /// World point of a lidar point, weighted by inverse range as upstream.
    pub(crate) fn new(point: &PointXYZIT, pose: &Isometry3<f64>) -> Option<Self> {
        let local = Vector3::new(point.x as f64, point.y as f64, point.z as f64);
        let range = local.norm();
        if !range.is_finite() || range == 0.0 {
            return None;
        }
        Some(Self {
            position: pose * Point3::from(local),
            weight: (1.0 / range).min(0.5) as f32,
            intensity: if point.intensity.is_finite() && point.intensity >= 0.0 {
                point.intensity * 255.0
            } else {
                -1.0
            },
        })
    }
}

#[derive(Default)]
struct Image {
    width: usize,
    height: usize,
    /// Support of each pixel from all points.
    weights: Vec<f32>,
    /// Support of each pixel from the points that carry an intensity.
    intensity_weights: Vec<f32>,
    intensity: Vec<f32>,
    smoothed: Vec<f32>,
}

impl Image {
    fn new(width: usize, height: usize) -> Self {
        let n = width * height;
        Self {
            width,
            height,
            weights: vec![0.0; n],
            intensity_weights: vec![0.0; n],
            intensity: vec![0.0; n],
            smoothed: vec![0.0; n],
        }
    }
}

pub(crate) struct IntensityImage {
    cell: Cell,
    sum: Vector3<f64>,
    outer: Matrix3<f64>,
    count: usize,
    observed: bool,
    // Rows are the plane axes. The last row is the normal.
    rotation: Matrix3<f64>,
    // World point of the image origin, pixel (0, 0).
    origin: Vector3<f64>,
    // Frame of the current image while a refit replaces it.
    previous_rotation: Matrix3<f64>,
    previous_origin: Vector3<f64>,
    centroid: Vector3<f64>,
    image: Image,
    structure: Matrix2<f64>,
    last_scan: usize,
}

impl IntensityImage {
    pub(crate) fn new(cell: Cell) -> Self {
        Self {
            cell,
            sum: Vector3::zeros(),
            outer: Matrix3::zeros(),
            count: 0,
            observed: false,
            rotation: Matrix3::identity(),
            origin: Vector3::zeros(),
            previous_rotation: Matrix3::identity(),
            previous_origin: Vector3::zeros(),
            centroid: Vector3::zeros(),
            image: Image::default(),
            structure: Matrix2::zeros(),
            last_scan: 0,
        }
    }

    fn normal(&self) -> Vector3<f64> {
        self.rotation.row(2).transpose()
    }

    pub(crate) fn cell(&self) -> Cell {
        self.cell
    }

    pub(crate) fn is_observed(&self) -> bool {
        self.observed
    }

    pub(crate) fn centroid(&self) -> Vector3<f64> {
        self.centroid
    }

    /// Eviction rank as the local map ranks voxels: scans since the last
    /// update per point of support. The highest rank goes first.
    pub(crate) fn eviction_rank(&self, scan: usize) -> f64 {
        scan.saturating_sub(self.last_scan) as f64 / self.count.max(1) as f64
    }

    /// Move by `-metres` and the cell by `-cells`.
    pub(crate) fn shift(&mut self, cells: Cell, metres: Vector3<f64>) {
        for (axis, cell) in cells.iter().enumerate() {
            self.cell[axis] -= cell;
        }
        let n = self.count as f64;
        self.outer += -metres * self.sum.transpose() - self.sum * metres.transpose()
            + n * metres * metres.transpose();
        self.sum -= n * metres;
        self.origin -= metres;
        self.previous_origin -= metres;
        self.centroid -= metres;
    }

    /// Refit the plane frame from the point sums. True when it moved.
    fn refit(&mut self, settings: &IntensitySettings) -> bool {
        let n = self.count as f64;
        let mean = self.sum / n;
        let covariance = (self.outer - self.sum * mean.transpose()) / (n - 1.0);
        self.centroid = mean;
        let Some(mut normal) = smallest_eigenvector(&covariance) else {
            return false;
        };
        // Eigenvector signs are arbitrary. One sign makes every backend lay out
        // the same image.
        if normal[normal.iamax()] < 0.0 {
            normal = -normal;
        }
        // Compared as cosines, which every backend evaluates the same way.
        let update = !self.observed
            || self.normal().dot(&normal).abs().min(1.0)
                < settings.normal_tolerance_deg.to_radians().cos();
        if update {
            let x_axis = unit_orthogonal(&normal);
            let y_axis = normal.cross(&x_axis).normalize();
            self.previous_rotation = self.rotation;
            self.previous_origin = self.origin;
            self.rotation =
                Matrix3::from_rows(&[x_axis.transpose(), y_axis.transpose(), normal.transpose()]);
            // The plane frame origin is the mean. The image origin follows from
            // the image bounds.
            self.origin = mean;
        }
        self.observed = true;
        update
    }

    /// Photometric residual of a scan intensity at world `point`, unweighted.
    pub(crate) fn residual(
        &self,
        point: &Vector3<f64>,
        intensity: f64,
        settings: &IntensitySettings,
    ) -> Option<PhotometricResidual> {
        let inv = settings.pixel_size.recip();
        let camera = self.rotation * (point - self.origin);
        let image = &self.image;
        let (value, gx, gy) = sample_value_and_gradient(
            &image.smoothed,
            &image.weights,
            image.width,
            image.height,
            camera.x * inv,
            camera.y * inv,
        )?;
        let tangent_x = self.rotation.row(0).transpose();
        let tangent_y = self.rotation.row(1).transpose();
        Some(PhotometricResidual {
            residual: intensity - value,
            gradient: -(tangent_x * gx + tangent_y * gy) * inv,
        })
    }

    /// The photometric row in metres, robustly weighted. The square root of the
    /// Huber weight scales residual and gradient alike, so their product carries
    /// the full weight as in upstream's normal equations.
    pub(crate) fn weighted_row(
        &self,
        point: &Vector3<f64>,
        intensity: f64,
        settings: &IntensitySettings,
    ) -> Option<PhotometricResidual> {
        let row = self.residual(point, intensity, settings)?;
        let residual = row.residual * settings.weight;
        let weight = (settings.huber / residual.abs().max(settings.huber)).sqrt();
        Some(PhotometricResidual {
            residual: residual * weight,
            gradient: row.gradient * (settings.weight * weight),
        })
    }

    pub(crate) fn integrate(
        &mut self,
        points: &[MapPoint],
        settings: &IntensitySettings,
        resolution: f64,
        scan: usize,
        scratch: &mut ImageScratch,
    ) {
        self.last_scan = scan;
        for point in points {
            self.sum += point.position.coords;
            self.outer += point.position.coords * point.position.coords.transpose();
            self.count += 1;
        }
        if self.count < MIN_POINTS {
            return;
        }
        let normal_changed = self.refit(settings);
        if !self.observed {
            return;
        }
        let corner = Vector3::new(
            self.cell[0] as f64,
            self.cell[1] as f64,
            self.cell[2] as f64,
        ) * resolution;
        update_image(
            self,
            points,
            normal_changed,
            settings,
            corner,
            resolution,
            scratch,
        );
    }
}

/// Per-pixel buffers of one image update, reused from image to image. Between
/// updates every flag is false and every sum zero, and an update clears only
/// the pixels it used.
#[derive(Default)]
pub(crate) struct ImageScratch {
    changed: Vec<bool>,
    dilated: Vec<bool>,
    support: Vec<f32>,
    intensity_support: Vec<f32>,
    weighted: Vec<f32>,
    /// The pixels with `changed` set.
    touched: Vec<usize>,
    /// The pixels to smooth, with `dilated` set.
    smooth: Vec<usize>,
}

impl ImageScratch {
    /// Room for an image of `len` pixels.
    fn fit(&mut self, len: usize) {
        if self.changed.len() < len {
            self.changed.resize(len, false);
            self.dilated.resize(len, false);
            self.support.resize(len, 0.0);
            self.intensity_support.resize(len, 0.0);
            self.weighted.resize(len, 0.0);
        }
    }

    fn touch(&mut self, index: usize) {
        if !self.changed[index] {
            self.changed[index] = true;
            self.touched.push(index);
        }
    }

    fn clear(&mut self) {
        for &index in &self.touched {
            self.changed[index] = false;
            self.support[index] = 0.0;
            self.intensity_support[index] = 0.0;
            self.weighted[index] = 0.0;
        }
        for &index in &self.smooth {
            self.dilated[index] = false;
        }
        self.touched.clear();
        self.smooth.clear();
    }
}

/// Feed each image its points of one scan. Images are independent, so they
/// update in parallel with the sequential result.
pub(crate) fn integrate_images(
    work: &mut [(Box<IntensityImage>, &[MapPoint])],
    settings: &IntensitySettings,
    resolution: f64,
    scan: usize,
) {
    #[cfg(feature = "rayon")]
    {
        use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};
        work.par_iter_mut().with_min_len(16).for_each_init(
            ImageScratch::default,
            |scratch, (image, points)| {
                image.integrate(points, settings, resolution, scan, scratch);
            },
        );
    }
    #[cfg(not(feature = "rayon"))]
    {
        let mut scratch = ImageScratch::default();
        for (image, points) in work {
            image.integrate(points, settings, resolution, scan, &mut scratch);
        }
    }
}

/// Intensity images stored beside the slots of the single-resolution map.
pub(crate) struct IntensityImages {
    pub(crate) settings: IntensitySettings,
    resolution: f64,
    slots: Vec<Option<Box<IntensityImage>>>,
    count: usize,
}

impl IntensityImages {
    pub(crate) fn new(settings: IntensitySettings, resolution: f64, capacity: usize) -> Self {
        Self {
            settings,
            resolution,
            slots: (0..capacity).map(|_| None).collect(),
            count: 0,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.count
    }

    pub(crate) fn clear(&mut self) {
        self.slots.iter_mut().for_each(|slot| *slot = None);
        self.count = 0;
    }

    /// The map replaced the voxel in `index`.
    pub(crate) fn evicted(&mut self, index: usize) {
        if self.slots[index].take().is_some() {
            self.count -= 1;
        }
    }

    pub(crate) fn get(&self, index: usize) -> Option<&IntensityImage> {
        self.slots.get(index)?.as_deref()
    }

    /// Move every image by `-metres` and its cell by `-cells`.
    pub(crate) fn shift(&mut self, cells: Cell, metres: Vector3<f64>) {
        for image in self.slots.iter_mut().flatten() {
            image.shift(cells, metres);
        }
    }

    /// Add one scan, grouped by voxel as (slot, cell, points) in cell order.
    pub(crate) fn integrate_scan(&mut self, groups: &[(usize, Cell, &[MapPoint])], scan: usize) {
        let has_image =
            |slots: &[Option<Box<IntensityImage>>], index: usize| slots[index].is_some();
        let new: Vec<usize> = groups
            .iter()
            .enumerate()
            .filter(|(_, (index, _, _))| !has_image(&self.slots, *index))
            .map(|(g, _)| g)
            .collect();
        let mut touched: Vec<usize> = groups.iter().map(|(index, _, _)| *index).collect();
        touched.sort_unstable();
        let free = self.settings.max_images.saturating_sub(self.count);
        if new.len() > free {
            // The rank order breaks every tie, so the evicted set does not
            // depend on the order of the ranks.
            let mut ranks: Vec<(f64, Cell, usize)> =
                filter_map_ordered(&self.slots, |index, slot| {
                    let image = slot.as_ref()?;
                    touched
                        .binary_search(&index)
                        .is_err()
                        .then(|| (image.eviction_rank(scan), image.cell, index))
                });
            let drop = (new.len() - free).min(ranks.len());
            if drop > 0 && drop < ranks.len() {
                ranks.select_nth_unstable_by(drop, rank_order);
            }
            for &(_, _, index) in &ranks[..drop] {
                self.slots[index] = None;
                self.count -= 1;
            }
        }
        let mut available = self.settings.max_images.saturating_sub(self.count);
        let mut integrated = Vec::new();
        for &(index, cell, points) in groups {
            let slot = &mut self.slots[index];
            if slot.is_none() {
                if available == 0 {
                    continue;
                }
                available -= 1;
                *slot = Some(Box::new(IntensityImage::new(cell)));
                self.count += 1;
            }
            // Two cells can share a hash and so a slot. The first one keeps the image.
            if slot.as_ref().is_some_and(|image| image.cell == cell) {
                integrated.push((index, points));
            }
        }
        let mut work: Vec<(Box<IntensityImage>, &[MapPoint])> = integrated
            .iter()
            .map(|&(index, points)| (self.slots[index].take().expect("image exists"), points))
            .collect();
        integrate_images(&mut work, &self.settings, self.resolution, scan);
        for (&(index, _), (image, _)) in integrated.iter().zip(work) {
            self.slots[index] = Some(image);
        }
    }
}

/// Order of eviction: highest rank first, ties by voxel. Every backend uses it,
/// so all of them evict the same images.
pub(crate) fn rank_order<T>(a: &(f64, Cell, T), b: &(f64, Cell, T)) -> core::cmp::Ordering {
    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
}

/// How the intensities of a scan enter photometric registration, see
/// [`normalize_scan_intensity`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScanNormalization {
    /// Factor on the raw intensity before the brightness normalization.
    pub scale: f32,
    /// Synchronization normalized the brightness already, so the scan only
    /// changes from the raw scale to 0..1.
    pub preprocessed: bool,
}

impl ScanNormalization {
    /// The normalization of `scale`, none when the scale disables it.
    pub fn new(scale: f32, preprocessed: bool) -> Option<Self> {
        (scale > 0.0).then_some(Self {
            scale,
            preprocessed,
        })
    }
}

/// Columns of the coarse sphere of the brightness normalization.
pub const NORMALIZATION_COLUMNS: usize = 90;
/// Rows of the coarse sphere of the brightness normalization.
pub const NORMALIZATION_ROWS: usize = 45;

/// Cell of `point` on the coarse sphere of the brightness normalization. The
/// float operations are the ones the device kernels repeat, so every backend
/// bins a point alike.
fn normalization_bin(point: &PointXYZIT) -> u16 {
    const COLS: usize = NORMALIZATION_COLUMNS;
    const ROWS: usize = NORMALIZATION_ROWS;
    let az = libm::atan2f(point.y, point.x) / core::f32::consts::TAU + 0.5;
    let radius = libm::sqrtf(point.x * point.x + point.y * point.y);
    let el = libm::atan2f(point.z, radius) / core::f32::consts::PI + 0.5;
    let col = ((az * COLS as f32) as usize) % COLS;
    let row = ((el * ROWS as f32) as usize).min(ROWS - 1);
    (row * COLS + col) as u16
}

/// Buffers of `normalize_scan_intensity`, kept across scans so normalizing a
/// scan allocates nothing once they have grown.
#[derive(Default)]
pub struct NormalizedScan {
    points: Vec<PointXYZIT>,
    bins: Vec<u16>,
    sums: Vec<(f32, u32)>,
    means: Vec<f32>,
}

/// Prepare registration intensities in the normalized 0..1 convention.
/// Synchronization supplies raw-scale values, including projected images.
/// Without preprocessing, the brightness is normalized locally on a coarse
/// sphere. The result lives in `out` until the next call.
///
/// This is the reference of the device versions. Each bin sums its points in
/// scan order, and the devices keep that order.
pub fn normalize_scan_intensity<'a>(
    points: &[PointXYZIT],
    normalization: ScanNormalization,
    out: &'a mut NormalizedScan,
) -> &'a [PointXYZIT] {
    let ScanNormalization {
        scale,
        preprocessed,
    } = normalization;
    out.points.clear();
    if preprocessed {
        out.points.extend(points.iter().map(|&point| PointXYZIT {
            intensity: point.intensity / 255.0,
            ..point
        }));
        return &out.points;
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
        out.points.extend(points.iter().map(|&point| PointXYZIT {
            intensity: f32::NAN,
            ..point
        }));
        return &out.points;
    }
    const COLS: usize = NORMALIZATION_COLUMNS;
    const ROWS: usize = NORMALIZATION_ROWS;
    out.bins.clear();
    out.bins.extend(points.iter().map(normalization_bin));
    out.sums.clear();
    out.sums.resize(COLS * ROWS, (0.0, 0));
    for (point, &bin) in points.iter().zip(&out.bins) {
        let value = point.intensity * scale;
        if value.is_finite() && value > 0.0 {
            let sum = &mut out.sums[usize::from(bin)];
            sum.0 += value;
            sum.1 += 1;
        }
    }
    out.means.clear();
    out.means.resize(COLS * ROWS, 0.0);
    for row in 0..ROWS {
        for col in 0..COLS {
            let mut sum = 0.0;
            let mut count = 0;
            for y in row.saturating_sub(1)..=(row + 1).min(ROWS - 1) {
                for x in [((col + COLS - 1) % COLS), col, (col + 1) % COLS] {
                    let (s, n) = out.sums[y * COLS + x];
                    sum += s;
                    count += n;
                }
            }
            out.means[row * COLS + col] = sum / (count + 1) as f32;
        }
    }
    let means = &out.means;
    out.points
        .extend(points.iter().zip(&out.bins).map(|(&point, &bin)| {
            let value = point.intensity * scale;
            let intensity = if value.is_finite() && value > 0.0 {
                ((140.0 / 255.0) * value / (means[usize::from(bin)] + 1.0 / 255.0)).min(1.0)
            } else {
                f32::NAN
            };
            PointXYZIT { intensity, ..point }
        }));
    &out.points
}

/// What the selection needs to know about an observed image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageView {
    /// Rows are the plane axes. The last row is the normal.
    pub rotation: Matrix3<f64>,
    pub centroid: Vector3<f64>,
    /// Structure tensor of the smoothed intensity image.
    pub structure: Matrix2<f64>,
}

impl IntensityImage {
    pub(crate) fn view(&self) -> ImageView {
        ImageView {
            rotation: self.rotation,
            centroid: self.centroid,
            structure: self.structure,
        }
    }
}

/// The downsampled scan of one selection, grouped by the voxel it falls in.
pub struct IntensityCandidates {
    pose: Isometry3<f64>,
    // (voxel, world point, raw intensity), sorted by voxel.
    entries: Vec<(Cell, Vector3<f64>, f64)>,
    // Range of each voxel in `entries`.
    groups: Vec<(Cell, core::ops::Range<usize>)>,
}

impl IntensityCandidates {
    /// Downsample a scan for the selection. Points are in the lidar frame with
    /// intensities on 0..1, and `pose` maps them into the map, whose image
    /// voxels have edge `resolution`.
    pub fn new(
        settings: &IntensitySettings,
        resolution: f64,
        points: &[PointXYZIT],
        pose: &Isometry3<f64>,
    ) -> Self {
        // Voxel downsampling in the sensor frame keeps the point nearest the
        // center, the first one on ties.
        let step = settings.downsample_resolution;
        let scan = if settings.voxels > 0 { points } else { &[] };
        let measured: Vec<(usize, Cell, f64)> = filter_map_ordered(scan, |index, point| {
            let local = Vector3::new(point.x as f64, point.y as f64, point.z as f64);
            if !local.iter().all(|v| v.is_finite()) {
                return None;
            }
            let cell = local.map(|v| (v / step).floor());
            let distance = (local - (cell + Vector3::repeat(0.5)) * step).norm_squared();
            Some((index, cell.map(|v| v as i32).into(), distance))
        });
        let keys = sorted_voxel_keys(measured.iter().map(|(_, cell, _)| *cell));
        let mut down: Vec<usize> =
            keys.chunk_by(same_voxel)
                .map(|group| {
                    let nearest = group.iter().map(|&key| key_index(key)).fold(
                        key_index(group[0]),
                        |best, i| {
                            if measured[i].2 < measured[best].2 {
                                i
                            } else {
                                best
                            }
                        },
                    );
                    measured[nearest].0
                })
                .collect();
        down.sort_unstable();
        Self::from_downsampled(resolution, points, pose, &down)
    }

    /// Candidates from a downsampling done elsewhere, such as on a device.
    /// `down` holds the index of the point nearest the centre of each
    /// downsampling voxel, as [`new`](Self::new) chooses them. Any order with
    /// the indices of each image voxel ascending gives the same candidates.
    /// Ascending indices, or image voxel order, sort fastest.
    pub fn from_downsampled(
        resolution: f64,
        points: &[PointXYZIT],
        pose: &Isometry3<f64>,
        down: &[usize],
    ) -> Self {
        Self::build(resolution, points, pose, down, |_, point| point.intensity)
    }

    /// [`from_downsampled`](Self::from_downsampled) for a device that holds
    /// its own intensities of the scan, such as one that normalized them.
    /// `intensities` holds the intensity of each point of `down` on 0..1,
    /// which takes the place of the one in `points`.
    pub fn from_device(
        resolution: f64,
        points: &[PointXYZIT],
        pose: &Isometry3<f64>,
        down: &[usize],
        intensities: &[f32],
    ) -> Self {
        assert_eq!(down.len(), intensities.len());
        Self::build(resolution, points, pose, down, |k, _| intensities[k])
    }

    fn build(
        resolution: f64,
        points: &[PointXYZIT],
        pose: &Isometry3<f64>,
        down: &[usize],
        intensity_of: impl Fn(usize, &PointXYZIT) -> f32 + Sync + Send,
    ) -> Self {
        let inverse = resolution.recip();
        let mapped: Vec<(Cell, Vector3<f64>, f64)> = filter_map_ordered(down, |k, &index| {
            let point = &points[index];
            let local = Vector3::new(point.x as f64, point.y as f64, point.z as f64);
            let world = (pose * Point3::from(local)).coords;
            let value = intensity_of(k, point);
            let intensity = if value.is_finite() && value >= 0.0 {
                f64::from(value) * 255.0
            } else {
                -1.0
            };
            let cell = core::array::from_fn(|i| (world[i] * inverse).floor() as i32);
            Some((cell, world, intensity))
        });
        let keys = sorted_voxel_keys(mapped.iter().map(|entry| entry.0));
        let mut groups = Vec::new();
        let mut begin = 0;
        for group in keys.chunk_by(same_voxel) {
            groups.push((mapped[key_index(group[0])].0, begin..begin + group.len()));
            begin += group.len();
        }
        Self {
            pose: *pose,
            entries: keys.iter().map(|&key| mapped[key_index(key)]).collect(),
            groups,
        }
    }

    /// The voxels whose images the selection needs, in order.
    pub fn cells(&self) -> impl ExactSizeIterator<Item = [i32; 3]> + '_ {
        self.groups.iter().map(|(cell, _)| *cell)
    }

    /// Choose the points for photometric rows as COIN-BIEVR does: all usable
    /// points of the voxels whose intensity texture runs along the directions
    /// the plane normals constrain least. `views` holds the observed image of
    /// each voxel of [`cells`](Self::cells), in the same order.
    pub fn select(
        &self,
        settings: &IntensitySettings,
        views: &[Option<ImageView>],
    ) -> Vec<IntensitySample> {
        assert_eq!(views.len(), self.groups.len());
        // H = sum(n n^T) over the observed voxels this scan touches. Directions
        // that no normal supports are the ones the plane geometry cannot resolve.
        let mut normals = Matrix3::zeros();
        let mut candidates = Vec::new();
        for ((_, range), view) in self.groups.iter().zip(views) {
            let Some(view) = view else {
                continue;
            };
            let normal = view.rotation.row(2).transpose();
            normals += normal * normal.transpose();
            if self.entries[range.clone()].iter().any(|e| e.2 >= 0.0) {
                candidates.push((view, range.clone()));
            }
        }
        let eigen = SymmetricEigen::new(normals);
        let mut order = [0, 1, 2];
        order.sort_unstable_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
        // When the two smallest are of the same order the degeneracy spans a plane.
        let degenerate = if eigen.eigenvalues[order[1]] < 10.0 * eigen.eigenvalues[order[0]] {
            2
        } else {
            1
        };
        let sensor = self.pose.translation.vector;
        let min_cos = settings.min_incidence_deg.to_radians().sin();
        let mut scored: Vec<(f64, usize)> = Vec::new();
        for (u, (view, _)) in candidates.iter().enumerate() {
            // Surfaces seen edge on smear several pixels into one return.
            let to_voxel = (view.centroid - sensor).normalize();
            let normal = view.rotation.row(2).transpose();
            if min_cos > 0.0 && to_voxel.dot(&normal).abs() < min_cos {
                continue;
            }
            // a^T S a is the texture along the in-plane part of each degenerate
            // direction, scored separately and summed since eigenvector signs
            // are arbitrary.
            let score = order[..degenerate]
                .iter()
                .map(|&k| {
                    let local = view.rotation * eigen.eigenvectors.column(k);
                    let a = Vector2::new(local.x, local.y);
                    (a.transpose() * view.structure * a)[0]
                })
                .sum::<f64>();
            if score > 0.0 {
                scored.push((score, u));
            }
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        scored.truncate(settings.voxels);
        scored.sort_unstable_by_key(|entry| entry.1);
        let inverse = self.pose.inverse();
        scored
            .iter()
            .flat_map(|&(_, u)| self.entries[candidates[u].1.clone()].iter())
            .filter(|(_, _, intensity)| *intensity >= 0.0)
            .map(|&(_, world, intensity)| IntensitySample {
                point: inverse * Point3::from(world),
                intensity,
            })
            .collect()
    }
}

/// A scan grouped by the image-level voxel of edge `resolution` each point
/// falls in, in voxel order with the scan order kept inside each voxel. Every
/// map groups its scans like this. Returns the points and, per voxel, the
/// voxel with the range of its points.
pub(crate) fn group_scan(
    points: &[PointXYZIT],
    pose: &Isometry3<f64>,
    resolution: f32,
) -> (Vec<MapPoint>, Vec<(Cell, core::ops::Range<usize>)>) {
    let mapped: Vec<(Cell, MapPoint)> = filter_map_ordered(points, |_, p| {
        let point = MapPoint::new(p, pose)?;
        let world = point.position.cast::<f32>();
        world.coords.iter().all(|x| x.is_finite()).then(|| {
            let key: Cell = core::array::from_fn(|i| (world.coords[i] / resolution).floor() as i32);
            (key, point)
        })
    });
    let keys = sorted_voxel_keys(mapped.iter().map(|(cell, _)| *cell));
    let mut groups = Vec::new();
    let mut begin = 0;
    for group in keys.chunk_by(same_voxel) {
        groups.push((mapped[key_index(group[0])].0, begin..begin + group.len()));
        begin += group.len();
    }
    (
        keys.iter().map(|&key| mapped[key_index(key)].1).collect(),
        groups,
    )
}

/// `f` of each item with its index, the `Some` results in item order. Runs in
/// parallel with rayon.
pub(crate) fn filter_map_ordered<T: Sync, U: Send>(
    items: &[T],
    f: impl Fn(usize, &T) -> Option<U> + Sync + Send,
) -> Vec<U> {
    #[cfg(feature = "rayon")]
    {
        use rayon::iter::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};
        items
            .par_iter()
            .enumerate()
            .filter_map(|(index, item)| f(index, item))
            .collect()
    }
    #[cfg(not(feature = "rayon"))]
    {
        items
            .iter()
            .enumerate()
            .filter_map(|(index, item)| f(index, item))
            .collect()
    }
}

/// One key per voxel in `cells`, sorted by voxel and then by position in
/// `cells`, which [`key_index`] recovers. Sorting these compact keys is
/// faster than sorting the records they stand for.
fn sorted_voxel_keys(cells: impl Iterator<Item = Cell>) -> Vec<u128> {
    // Flipping the sign bit orders the voxel coordinates as unsigned numbers.
    let biased = |v: i32| u128::from(v as u32 ^ 0x8000_0000);
    let mut keys: Vec<u128> = cells
        .enumerate()
        .map(|(index, cell)| {
            biased(cell[0]) << 96
                | biased(cell[1]) << 64
                | biased(cell[2]) << 32
                | u128::from(u32::try_from(index).expect("fewer than 2^32 points"))
        })
        .collect();
    #[cfg(feature = "rayon")]
    rayon::slice::ParallelSliceMut::par_sort_unstable(&mut keys[..]);
    #[cfg(not(feature = "rayon"))]
    keys.sort_unstable();
    keys
}

fn key_index(key: u128) -> usize {
    key as u32 as usize
}

fn same_voxel(a: &u128, b: &u128) -> bool {
    a >> 32 == b >> 32
}

/// Host bookkeeping of a device image pool: which voxel each slot holds, when
/// it was last updated and how many points it saw. It applies the same rule as
/// the CPU images, so every backend keeps and evicts the same images.
pub struct ImagePool {
    max_images: usize,
    // (voxel, last scan, points) per slot.
    slots: Vec<Option<([i32; 3], usize, usize)>>,
    free: Vec<u32>,
}

/// One voxel of a scan for [`ImagePool::plan`].
#[derive(Clone, Copy, Debug)]
pub struct PoolGroup {
    pub cell: [i32; 3],
    /// The slot the voxel's image is in, if it has one.
    pub slot: Option<u32>,
    pub points: usize,
}

/// What a device does with a scan before it updates the images.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PoolPlan {
    /// Slots whose images go. Their voxels lose them.
    pub evicted: Vec<u32>,
    /// New images as (index into the groups, slot).
    pub assigned: Vec<(usize, u32)>,
}

impl ImagePool {
    pub fn new(max_images: usize) -> Self {
        Self {
            max_images,
            slots: vec![None; max_images],
            free: (0..max_images as u32).rev().collect(),
        }
    }

    pub fn len(&self) -> usize {
        self.max_images - self.free.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&mut self) {
        *self = Self::new(self.max_images);
    }

    /// The map evicted the voxel of `slot`.
    pub fn release(&mut self, slot: u32) {
        if self.slots[slot as usize].take().is_some() {
            self.free.push(slot);
        }
    }

    /// Plan one scan. `groups` are the voxels the scan updates, in voxel order.
    pub fn plan(&mut self, groups: &[PoolGroup], scan: usize) -> PoolPlan {
        let new = groups.iter().filter(|g| g.slot.is_none()).count();
        let mut plan = PoolPlan::default();
        if new > self.free.len() {
            let mut touched: Vec<u32> = groups.iter().filter_map(|g| g.slot).collect();
            touched.sort_unstable();
            let mut ranks: Vec<(f64, Cell, u32)> = self
                .slots
                .iter()
                .enumerate()
                .filter(|(slot, _)| touched.binary_search(&(*slot as u32)).is_err())
                .filter_map(|(slot, entry)| {
                    let (cell, last_scan, points) = (*entry)?;
                    let rank = scan.saturating_sub(last_scan) as f64 / points.max(1) as f64;
                    Some((rank, cell, slot as u32))
                })
                .collect();
            let drop = (new - self.free.len()).min(ranks.len());
            if drop > 0 && drop < ranks.len() {
                ranks.select_nth_unstable_by(drop, rank_order);
            }
            for &(_, _, slot) in &ranks[..drop] {
                self.release(slot);
                plan.evicted.push(slot);
            }
        }
        for (index, group) in groups.iter().enumerate() {
            let slot = match group.slot {
                Some(slot) => slot,
                None => {
                    let Some(slot) = self.free.pop() else {
                        continue;
                    };
                    plan.assigned.push((index, slot));
                    slot
                }
            };
            let entry = self.slots[slot as usize].get_or_insert((group.cell, scan, 0));
            entry.1 = scan;
            entry.2 += group.points;
        }
        plan
    }
}

/// Choose the points for photometric rows from images the map holds.
pub(crate) fn sample<'a>(
    settings: &IntensitySettings,
    resolution: f64,
    points: &[PointXYZIT],
    pose: &Isometry3<f64>,
    lookup: impl Fn(&Cell) -> Option<&'a IntensityImage>,
) -> Vec<IntensitySample> {
    if settings.voxels == 0 {
        return Vec::new();
    }
    let candidates = IntensityCandidates::new(settings, resolution, points, pose);
    let views: Vec<Option<ImageView>> = candidates
        .cells()
        .map(|cell| lookup(&cell).map(IntensityImage::view))
        .collect();
    candidates.select(settings, &views)
}

/// Eigenvector of the smallest eigenvalue of a symmetric matrix by cyclic Jacobi
/// rotations. The device backends run the same operations in the same order,
/// so all of them fit the same image frames.
pub(crate) fn smallest_eigenvector(matrix: &Matrix3<f64>) -> Option<Vector3<f64>> {
    let mut a = [[0.0f64; 3]; 3];
    for (r, row) in a.iter_mut().enumerate() {
        for (c, value) in row.iter_mut().enumerate() {
            *value = matrix[(r, c)];
            if !value.is_finite() {
                return None;
            }
        }
    }
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        let (mut p, mut q) = (0, 1);
        if a[0][2].abs() > a[p][q].abs() {
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > a[p][q].abs() {
            p = 1;
            q = 2;
        }
        if a[p][q].abs() < 1e-15 * (a[0][0].abs() + a[1][1].abs() + a[2][2].abs() + 1e-300) {
            break;
        }
        let tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let sign = if tau < 0.0 { -1.0 } else { 1.0 };
        let t = sign / (tau.abs() + (1.0 + tau * tau).sqrt());
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let (app, aqq, apq) = (a[p][p], a[q][q], a[p][q]);
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for k in 0..3 {
            if k != p && k != q {
                let (kp, kq) = (a[k][p], a[k][q]);
                a[k][p] = c * kp - s * kq;
                a[p][k] = a[k][p];
                a[k][q] = s * kp + c * kq;
                a[q][k] = a[k][q];
            }
            let (vp, vq) = (v[k][p], v[k][q]);
            v[k][p] = c * vp - s * vq;
            v[k][q] = s * vp + c * vq;
        }
    }
    let mut smallest = 0;
    for k in 1..3 {
        if a[k][k] < a[smallest][smallest] {
            smallest = k;
        }
    }
    let out = Vector3::new(v[0][smallest], v[1][smallest], v[2][smallest]);
    out.iter().all(|x| x.is_finite()).then_some(out)
}

/// Unit vector orthogonal to `v`, as Eigen's `unitOrthogonal`.
fn unit_orthogonal(v: &Vector3<f64>) -> Vector3<f64> {
    if !(v.x.abs() <= v.z.abs() * 1e-12 && v.y.abs() <= v.z.abs() * 1e-12) {
        let inv = (v.x * v.x + v.y * v.y).sqrt().recip();
        Vector3::new(-v.y * inv, v.x * inv, 0.0)
    } else {
        let inv = (v.y * v.y + v.z * v.z).sqrt().recip();
        Vector3::new(0.0, -v.z * inv, v.y * inv)
    }
}

const GAUSS: [[f32; 3]; 3] = {
    // Radius 1 and sigma 0.8, normalized at use.
    let edge = 0.457_833_6;
    let corner = 0.209_611_4;
    [
        [corner, edge, corner],
        [edge, 1.0, edge],
        [corner, edge, corner],
    ]
};

/// Masked bilinear sample with central-difference gradients in pixels.
fn sample_value_and_gradient(
    values: &[f32],
    weights: &[f32],
    width: usize,
    height: usize,
    x: f64,
    y: f64,
) -> Option<(f64, f64, f64)> {
    let x0 = x.floor() as isize;
    let y0 = y.floor() as isize;
    let (x1, y1) = (x0 + 1, y0 + 1);
    let (max_x, max_y) = (width as isize - 1, height as isize - 1);
    if x0 < 0 || y0 < 0 || x1 > max_x || y1 > max_y {
        return None;
    }
    let at = |xx: isize, yy: isize| (yy as usize) * width + xx as usize;
    let valid = |xx: isize, yy: isize| f64::from(u8::from(weights[at(xx, yy)] > 0.0));
    let value = |xx: isize, yy: isize| f64::from(values[at(xx, yy)]);
    let dx = x - x0 as f64;
    let dy = y - y0 as f64;
    let (dx1, dy1) = (1.0 - dx, 1.0 - dy);
    let (v00, v01, v10, v11) = (valid(x0, y0), valid(x1, y0), valid(x0, y1), valid(x1, y1));
    let w = [
        dx1 * dy1 * v00,
        dx * dy1 * v01,
        dx1 * dy * v10,
        dx * dy * v11,
    ];
    let ws = w.iter().sum::<f64>();
    if ws == 0.0 {
        return None;
    }
    let center =
        (w[0] * value(x0, y0) + w[1] * value(x1, y0) + w[2] * value(x0, y1) + w[3] * value(x1, y1))
            / ws;
    let mut gx = 0.0;
    let mut gy = 0.0;
    if x0 >= 1 && x1 < max_x {
        let (xm, xp) = (x0 - 1, x1 + 1);
        let wm = [
            dx1 * dy1 * valid(xm, y0),
            dx * dy1 * v00,
            dx1 * dy * valid(xm, y1),
            dx * dy * v10,
        ];
        let wp = [
            dx1 * dy1 * v01,
            dx * dy1 * valid(xp, y0),
            dx1 * dy * v11,
            dx * dy * valid(xp, y1),
        ];
        let (wms, wps) = (wm.iter().sum::<f64>(), wp.iter().sum::<f64>());
        if wms > 0.0 && wps > 0.0 {
            let vm = (wm[0] * value(xm, y0)
                + wm[1] * value(x0, y0)
                + wm[2] * value(xm, y1)
                + wm[3] * value(x0, y1))
                / wms;
            let vp = (wp[0] * value(x1, y0)
                + wp[1] * value(xp, y0)
                + wp[2] * value(x1, y1)
                + wp[3] * value(xp, y1))
                / wps;
            gx = 0.5 * (vp - vm);
        }
    }
    if y0 >= 1 && y1 < max_y {
        let (ym, yp) = (y0 - 1, y1 + 1);
        let wm = [
            dx1 * dy1 * valid(x0, ym),
            dx * dy1 * valid(x1, ym),
            dx1 * dy * v00,
            dx * dy * v01,
        ];
        let wp = [
            dx1 * dy1 * v10,
            dx * dy1 * v11,
            dx1 * dy * valid(x0, yp),
            dx * dy * valid(x1, yp),
        ];
        let (wms, wps) = (wm.iter().sum::<f64>(), wp.iter().sum::<f64>());
        if wms > 0.0 && wps > 0.0 {
            let vm = (wm[0] * value(x0, ym)
                + wm[1] * value(x1, ym)
                + wm[2] * value(x0, y0)
                + wm[3] * value(x1, y0))
                / wms;
            let vp = (wp[0] * value(x0, y1)
                + wp[1] * value(x1, y1)
                + wp[2] * value(x0, yp)
                + wp[3] * value(x1, yp))
                / wps;
            gy = 0.5 * (vp - vm);
        }
    }
    Some((center, gx, gy))
}

fn update_image(
    voxel: &mut IntensityImage,
    points: &[MapPoint],
    normal_changed: bool,
    settings: &IntensitySettings,
    corner: Vector3<f64>,
    resolution: f64,
    scratch: &mut ImageScratch,
) {
    let inv = settings.pixel_size.recip();
    if normal_changed {
        // Image bounds from the voxel corners projected into the plane.
        let plane_origin = voxel.origin;
        let (mut u_min, mut u_max, mut v_min, mut v_max) = (
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        );
        for dx in [0.0, 1.0] {
            for dy in [0.0, 1.0] {
                for dz in [0.0, 1.0] {
                    let offset = Vector3::new(dx, dy, dz) * resolution;
                    let uv = voxel.rotation * (corner + offset - plane_origin);
                    u_min = u_min.min(uv.x);
                    u_max = u_max.max(uv.x);
                    v_min = v_min.min(uv.y);
                    v_max = v_max.max(uv.y);
                }
            }
        }
        let width = ((u_max - u_min) * inv).ceil() as usize + 1;
        let height = ((v_max - v_min) * inv).ceil() as usize + 1;
        let old = core::mem::replace(&mut voxel.image, Image::new(width, height));
        let new_origin =
            plane_origin + voxel.rotation.transpose() * Vector3::new(u_min, v_min, 0.0);
        scratch.fit(width * height);
        // Reproject the old pixels, lifted onto the old plane, into the new frame.
        for i in 0..old.height {
            for j in 0..old.width {
                let index = i * old.width + j;
                if old.weights[index] == 0.0 {
                    continue;
                }
                let old_camera = Vector3::new(
                    j as f64 * settings.pixel_size,
                    i as f64 * settings.pixel_size,
                    0.0,
                );
                let world =
                    voxel.previous_rotation.transpose() * old_camera + voxel.previous_origin;
                let camera = voxel.rotation * (world - new_origin);
                let x = (camera.x * inv).round();
                let y = (camera.y * inv).round();
                if x < 0.0 || y < 0.0 || x >= width as f64 || y >= height as f64 {
                    continue;
                }
                let target = y as usize * width + x as usize;
                voxel.image.weights[target] = old.weights[index];
                voxel.image.intensity_weights[target] = old.intensity_weights[index];
                voxel.image.intensity[target] = old.intensity[index];
                scratch.touch(target);
            }
        }
        voxel.origin = new_origin;
    } else {
        scratch.fit(voxel.image.width * voxel.image.height);
    }
    let image = &mut voxel.image;
    let (width, height) = (image.width, image.height);
    // This scan's sums per pixel, then one update of each pixel mean.
    for point in points {
        let camera = voxel.rotation * (point.position.coords - voxel.origin);
        let x = (camera.x * inv).round();
        let y = (camera.y * inv).round();
        if x < 0.0 || y < 0.0 || x >= width as f64 || y >= height as f64 {
            continue;
        }
        let index = y as usize * width + x as usize;
        scratch.support[index] += point.weight;
        if point.intensity >= 0.0 {
            scratch.intensity_support[index] += point.weight;
            scratch.weighted[index] += point.weight * point.intensity;
        }
        scratch.touch(index);
    }
    for &index in &scratch.touched {
        let support = scratch.support[index];
        if support == 0.0 {
            continue;
        }
        image.weights[index] += support;
        let old = image.intensity_weights[index];
        let total = old + scratch.intensity_support[index];
        if total > 0.0 {
            image.intensity[index] =
                (image.intensity[index] * old + scratch.weighted[index]) / total;
            image.intensity_weights[index] = total;
        }
    }
    // Smooth the changed pixels and their observed neighbours.
    let ImageScratch {
        touched,
        dilated,
        smooth,
        ..
    } = &mut *scratch;
    if normal_changed {
        smooth.extend_from_slice(touched);
    } else {
        for &index in touched.iter() {
            let (i, j) = (index / width, index % width);
            for ii in i.saturating_sub(1)..=(i + 1).min(height - 1) {
                for jj in j.saturating_sub(1)..=(j + 1).min(width - 1) {
                    let neighbour = ii * width + jj;
                    if image.weights[neighbour] > 0.0 && !dilated[neighbour] {
                        dilated[neighbour] = true;
                        smooth.push(neighbour);
                    }
                }
            }
        }
    }
    for &index in smooth.iter() {
        let (i, j) = (index / width, index % width);
        let (mut sum, mut total) = (0.0f32, 0.0f32);
        for (ki, ii) in (i as isize - 1..=i as isize + 1).enumerate() {
            for (kj, jj) in (j as isize - 1..=j as isize + 1).enumerate() {
                if ii < 0 || jj < 0 || ii >= height as isize || jj >= width as isize {
                    continue;
                }
                let index = ii as usize * width + jj as usize;
                if image.weights[index] > 0.0 {
                    sum += image.intensity[index] * GAUSS[ki][kj];
                    total += GAUSS[ki][kj];
                }
            }
        }
        if total > 0.0 {
            image.smoothed[i * width + j] = sum / total;
        }
    }
    // Structure tensor of the smoothed image from central differences.
    let mut structure = Matrix2::zeros();
    for i in 1..height.saturating_sub(1) {
        for j in 1..width.saturating_sub(1) {
            let valid = |ii: usize, jj: usize| image.weights[ii * width + jj] > 0.0;
            if !(valid(i, j)
                && valid(i, j - 1)
                && valid(i, j + 1)
                && valid(i - 1, j)
                && valid(i + 1, j))
            {
                continue;
            }
            let value = |ii: usize, jj: usize| f64::from(image.smoothed[ii * width + jj]);
            let gx = value(i, j + 1) - value(i, j - 1);
            let gy = value(i + 1, j) - value(i - 1, j);
            structure += Matrix2::new(gx * gx, gx * gy, gx * gy, gy * gy);
        }
    }
    voxel.structure = structure;
    scratch.clear();
}
