#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(all(feature = "os-rng-seed", target_arch = "wasm32", target_os = "unknown"))]
compile_error!("the os-rng-seed feature is not available in the browser");

/// Seed of the neighbor sampling, so the same input gives the same map.
#[cfg(not(feature = "os-rng-seed"))]
const SAMPLING_SEED: u64 = 0x5045_4c4f_5255_5321;

extern crate alloc;

use alloc::{vec, vec::Vec};
use localmap::Livodish;

mod intensity;
pub mod localmap;
pub use intensity::{
    ImagePool, ImageView, IntensityCandidates, IntensitySample, IntensitySettings,
    NORMALIZATION_COLUMNS, NORMALIZATION_ROWS, NormalizedScan, PhotometricResidual, PoolGroup,
    PoolPlan, ScanNormalization, normalize_scan_intensity,
};
mod multiresolution;
pub use multiresolution::{DistributionLevel, MultiResolutionSnapshot};
use rand_distr::{Distribution, Normal};

// Float maths through libm without std. With std the inherent methods take precedence.
#[allow(unused_imports)]
use nalgebra::ComplexField;
use nalgebra::{Point3, Vector3};
use rand::{Rng, SeedableRng};

use nalgebra::{Cholesky, Matrix3};
use pelorus_core::adaptive_execution::ExecutionMode;
#[cfg(feature = "rayon")]
use rayon::slice::ParallelSliceMut;
use ros_pointcloud2::points::PointXYZ;

use serde::{Deserialize, Serialize};

/// Hash map with the fast Fx hash, for keys derived from voxel coordinates.
type FxHashMap<K, V> = hashbrown::HashMap<K, V, rustc_hash::FxBuildHasher>;
type FxHashSet<K> = hashbrown::HashSet<K, rustc_hash::FxBuildHasher>;

#[cfg(feature = "rayon")]
fn sort_unstable_by_key<T, K, F>(slice: &mut [T], f: F, mode: ExecutionMode)
where
    T: Send,
    K: Ord + Send,
    F: Fn(&T) -> K + Sync,
{
    match mode {
        ExecutionMode::Sequential => slice.sort_unstable_by_key(f),
        ExecutionMode::Rayon => slice.par_sort_unstable_by_key(f),
    }
}

#[cfg(not(feature = "rayon"))]
fn sort_unstable_by_key<T, K, F>(slice: &mut [T], f: F, _mode: ExecutionMode)
where
    K: Ord,
    F: Fn(&T) -> K,
{
    slice.sort_unstable_by_key(f);
}

pub struct IVoxHashMap {
    nearby_type: IVoxNearbyType,
    inverse_resolution: f32,
    resolution: f32,
    scan_number: usize,
    livodish: localmap::Livodish,
    /// Intensity images beside the voxel slots of the single-resolution map.
    intensity: Option<intensity::IntensityImages>,
    multiresolution: Option<alloc::boxed::Box<multiresolution::MultiResolutionMap>>,
    /// Normal of the scan plane of a planar lidar. Set, the map fits lines in
    /// that plane instead of planes.
    planar_up: Option<Vector3<f32>>,
    rng: rand_pcg::Pcg64Mcg,
}

/// The line through a distribution seen within a scan plane with normal `up`:
/// its normal within the plane, its direction, and the variance along and
/// across it. A planar lidar observes the walls it crosses as such lines.
pub(crate) fn planar_line(
    covariance: &Matrix3<f32>,
    up: &Vector3<f32>,
) -> Option<(Vector3<f32>, Vector3<f32>, f32, f32)> {
    // Two unit vectors spanning the scan plane.
    let helper = if up.x.abs() < 0.9 {
        Vector3::x()
    } else {
        Vector3::y()
    };
    let e1 = up.cross(&helper).try_normalize(1e-6)?;
    let e2 = up.cross(&e1);
    let a = e1.dot(&(covariance * e1));
    let b = e1.dot(&(covariance * e2));
    let c = e2.dot(&(covariance * e2));
    if !(a.is_finite() && b.is_finite() && c.is_finite()) {
        return None;
    }
    let half_gap = (0.25 * (a - c) * (a - c) + b * b).sqrt();
    let along = 0.5 * (a + c) + half_gap;
    let across = (0.5 * (a + c) - half_gap).max(0.0);
    // Eigenvector of the larger eigenvalue, from whichever row is better conditioned.
    let (u, v) = if (along - a).abs() > (along - c).abs() {
        (b, along - a)
    } else {
        (along - c, b)
    };
    let direction = (e1 * u + e2 * v).try_normalize(1e-12)?;
    let normal = up.cross(&direction);
    Some((normal, direction, along, across))
}

#[derive(Clone, Copy, Debug)]
pub struct VoxelDistribution {
    pub transform: Matrix3<f32>,
    pub point_count: u64,
    pub mean: Point3<f32>,
    pub covariance: Matrix3<f32>,
    pub last_updated_at_scan: usize,
}

impl Default for VoxelDistribution {
    fn default() -> Self {
        Self::new()
    }
}

impl VoxelDistribution {
    pub fn from_point(first_point: &Point3<f32>) -> Self {
        VoxelDistribution {
            point_count: 1,
            mean: *first_point,
            covariance: Matrix3::zeros(),
            transform: Matrix3::identity(),
            last_updated_at_scan: 0,
        }
    }

    pub fn new() -> Self {
        VoxelDistribution {
            point_count: 0,
            mean: Point3::origin(),
            covariance: Matrix3::zeros(),
            transform: Matrix3::identity(),
            last_updated_at_scan: 0,
        }
    }

    /// Creates a VoxelDistribution from a slice of 3D points.
    ///
    /// This function calculates the mean and covariance of the provided points
    /// to create a statistical representation of their distribution.
    ///
    /// # Arguments
    /// * `points` - A slice of `Point3<f32>` to be included in the distribution.
    ///
    /// # Returns
    /// A `VoxelDistribution` representing the provided points. Returns an empty
    /// distribution if the input slice is empty.
    pub fn from_points(points: &[(Point3<f32>, i32)], current_scan_number: usize) -> Self {
        let point_count = points.len();

        if point_count == 0 {
            return Self::new();
        }

        let sum_of_points: Vector3<f32> = points.iter().map(|p| p.0.coords).sum();
        let mean = Point3::from(sum_of_points / point_count as f32);

        let mut covariance = Matrix3::<f32>::zeros();
        for (point, _) in points {
            let diff = point - mean;
            covariance += diff * diff.transpose();
        }

        covariance /= point_count as f32;

        VoxelDistribution {
            point_count: point_count as u64,
            mean,
            covariance,
            transform: Matrix3::identity(),
            last_updated_at_scan: current_scan_number,
        }
    }

    pub fn pool(&mut self, other: Self) {
        let n1 = self.point_count as f32;
        let n2 = other.point_count as f32;

        if n2 == 0.0 {
            return;
        }
        if n1 == 0.0 {
            self.mean = other.mean;
            self.covariance = other.covariance;
            self.point_count = other.point_count;
            return;
        }

        let total_points = n1 + n2;

        let new_mean_vec = (n1 * self.mean.coords + n2 * other.mean.coords) / total_points;
        let new_mean = Point3::from(new_mean_vec);

        let mean_diff = self.mean - other.mean;
        let outer_product_mean_diff = mean_diff * mean_diff.transpose();

        let new_covariance = (n1 * self.covariance
            + n2 * other.covariance
            + outer_product_mean_diff * (n1 * n2 / total_points))
            / total_points;

        self.mean = new_mean;
        self.covariance = new_covariance;

        self.point_count = total_points as u64;
    }

    /// Fuses another distribution into this one using a weighted update.
    /// The weight is determined by the Mahalanobis distance between the two,
    /// ensuring that dissimilar distributions have less influence.
    pub fn update(
        &mut self,
        other: &Self,
        sensitivity: f32,
        _min_dist: f32,
        current_scan_number: usize,
    ) {
        if other.point_count == 0 {
            return;
        }

        self.last_updated_at_scan = current_scan_number;

        if self.point_count == 0 {
            self.point_count = other.point_count;
            self.mean = other.mean;
            self.covariance = other.covariance;
            self.transform = other.transform;
            return;
        }

        let mean_diff = self.mean - other.mean;

        let regularization_factor = 1e-6;
        let regularized_cov = self.covariance + Matrix3::identity() * regularization_factor;

        let mahalanobis_sq = if let Some(chol) = Cholesky::new(regularized_cov) {
            chol.solve(&mean_diff).dot(&mean_diff)
        } else {
            mean_diff.norm_squared()
        };

        let maturity_decay = (self.point_count as f32).ln().max(1.0);
        let effective_sensitivity = sensitivity / maturity_decay;

        // A large distance results in a weight close to 0.
        let alpha = (-mahalanobis_sq / (2.0 * effective_sensitivity)).exp();

        if alpha < 1e-5 {
            return;
        }

        let new_mean = Point3::from((1.0 - alpha) * self.mean.coords + alpha * other.mean.coords);

        let outer_product_mean_diff = mean_diff * mean_diff.transpose();
        let new_covariance = (1.0 - alpha) * self.covariance
            + alpha * other.covariance
            + alpha * (1.0 - alpha) * outer_product_mean_diff;

        self.mean = new_mean;
        self.covariance = new_covariance;
        self.point_count += other.point_count; // Aggregate point counts

        if let Some(chol) = Cholesky::new(self.covariance) {
            self.transform = chol.l();
        }
    }

    pub fn update_from_point(
        &mut self,
        new_point: &Point3<f32>,
        sensitivity: f32,
        min_dist: f32,
        current_scan_number: usize,
    ) {
        self.last_updated_at_scan = current_scan_number;

        if self.point_count < 2 {
            if self.point_count == 1 {
                let new_point_dist_to_mean_sq = (self.mean - new_point).norm_squared();
                if new_point_dist_to_mean_sq > min_dist * min_dist {
                    return;
                }
            }

            self.point_count += 1;
            let n = self.point_count as f32;
            let old_mean = self.mean;
            let diff_from_old_mean = *new_point - old_mean;
            self.mean = old_mean + diff_from_old_mean / n;

            if self.point_count > 1 {
                let diff_from_new_mean = *new_point - self.mean;
                let scatter_matrix_update = diff_from_old_mean * diff_from_new_mean.transpose();
                self.covariance = ((n - 2.0) / (n - 1.0)) * self.covariance
                    + (1.0 / (n - 1.0)) * scatter_matrix_update;
            }
            self.transform = match Cholesky::new(self.covariance) {
                Some(chol) => chol.l(),
                None => {
                    let eigen = nalgebra::SymmetricEigen::new(self.covariance);
                    Matrix3::from_diagonal(&eigen.eigenvalues.map(|e| e.max(0.0).sqrt()))
                }
            };
            return;
        }

        let maturity_decay = (self.point_count as f32 - 1.0).ln().max(1.0);
        let effective_sensitivity = sensitivity / maturity_decay;

        let diff_from_old_mean = new_point - self.mean;

        let regularization_factor = 1e-6;
        let regularized_cov = self.covariance + Matrix3::identity() * regularization_factor;

        let distance_sq = if let Some(chol) = Cholesky::new(regularized_cov) {
            self.transform = chol.l();
            chol.solve(&diff_from_old_mean).dot(&diff_from_old_mean)
        } else {
            let eigen = nalgebra::SymmetricEigen::new(self.covariance);
            self.transform = Matrix3::from_diagonal(&eigen.eigenvalues.map(|e| e.max(0.0).sqrt()));
            diff_from_old_mean.norm_squared()
        };

        let alpha = (-distance_sq / (2.0 * effective_sensitivity)).exp();

        let new_mean = ((1.0 - alpha) * self.mean.coords + alpha * new_point.coords).into();

        let new_cov_sample = (1.0 - alpha) * diff_from_old_mean;
        self.covariance =
            (1.0 - alpha) * self.covariance + alpha * (new_cov_sample * new_cov_sample.transpose());
        self.mean = new_mean;

        self.point_count += 1;
    }
}

#[derive(Debug, Default, Clone, Copy, Serialize, Deserialize)]
pub enum IVoxNearbyType {
    Center,
    Nearby6,

    #[default]
    Nearby18,

    Nearby26,
}

impl Default for IVoxHashMap {
    fn default() -> Self {
        Self::new(0.2, 100_000, IVoxNearbyType::default(), 3.0)
    }
}

#[derive(Debug)]
pub struct EncompassingVoxelIter {
    /// The coordinate of the minimum corner of the encompassing voxel block (the origin).
    origin: (i32, i32, i32),
    /// The scaling factor, determining the side length of the voxel cube.
    factor: i32,
    /// The current position in the iteration, from 0 to factor^3 - 1.
    current_index: i32,
    /// The total number of voxels to iterate over (factor^3).
    max_index: i32,
}

/// Implementation of the Iterator trait for `EncompassingVoxelIter`.
impl Iterator for EncompassingVoxelIter {
    type Item = (i32, i32, i32);

    /// Advances the iterator and returns the next voxel coordinate.
    fn next(&mut self) -> Option<Self::Item> {
        if self.current_index >= self.max_index {
            return None;
        }

        let i = self.current_index;
        let f = self.factor;

        let dz = i / (f * f);
        let remainder = i % (f * f);
        let dy = remainder / f;
        let dx = remainder % f;

        let (ox, oy, oz) = self.origin;
        let next_voxel = (ox + dx, oy + dy, oz + dz);
        self.current_index += 1;

        Some(next_voxel)
    }
}

/// Creates an iterator that yields all the smaller voxels that constitute
/// a larger voxel defined by a scaling `factor`.
///
/// # Arguments
/// * `grid_key` - The coordinate of any small voxel within the desired larger block.
/// * `factor` - The scaling factor (e.g., 2 for a 2x2x2 block).
///
/// # Returns
/// An `EncompassingVoxelIter` that iterates over the `factor`^3 voxels.
pub fn encompassing_voxel_iter(grid_key: (i32, i32, i32), factor: i32) -> EncompassingVoxelIter {
    assert!(factor > 0, "Factor must be positive.");

    let (gx, gy, gz) = grid_key;

    let ox = gx.div_euclid(factor) * factor;
    let oy = gy.div_euclid(factor) * factor;
    let oz = gz.div_euclid(factor) * factor;

    EncompassingVoxelIter {
        origin: (ox, oy, oz),
        factor,
        current_index: 0,
        max_index: factor.pow(3),
    }
}

fn hash(point: &Point3<f32>, voxel_size: f32) -> i32 {
    const PRIME_1: u32 = 73_856_093;
    const PRIME_2: u32 = 471_943;
    const PRIME_3: u32 = 83_492_791;

    let xyz = point * (1.0 / voxel_size);

    let x = xyz.x.floor() as i32;
    let y = xyz.y.floor() as i32;
    let z = xyz.z.floor() as i32;

    let h = (x as u32)
        .wrapping_mul(PRIME_1)
        .wrapping_add((y as u32).wrapping_mul(PRIME_2))
        .wrapping_add((z as u32).wrapping_mul(PRIME_3));

    h as i32
}

impl IVoxHashMap {
    /// Snapshot all pyramid levels without re-hashing distribution means or
    /// populating the CPU correspondence cache.
    pub fn multiresolution_snapshot(&self) -> Option<MultiResolutionSnapshot<'_>> {
        self.multiresolution.as_ref().map(|map| map.snapshot())
    }

    /// Snapshot source for the experimental single-resolution WebGPU search.
    /// `None` means the map uses an unsupported representation or neighborhood.
    pub fn single_resolution_snapshot(
        &self,
    ) -> Option<(f32, impl Iterator<Item = (i32, &VoxelDistribution)>)> {
        if self.multiresolution.is_some() || !matches!(self.nearby_type, IVoxNearbyType::Nearby26) {
            return None;
        }
        Some((self.resolution, self.livodish.keyed_distributions()))
    }

    pub fn new(resolution: f32, capacity: usize, nbtype: IVoxNearbyType, sensitivity: f32) -> Self {
        Self {
            nearby_type: nbtype,
            inverse_resolution: 1.0 / resolution,
            resolution,
            scan_number: 0,
            livodish: Livodish::new(capacity, sensitivity, resolution / 4.0),
            intensity: None,
            multiresolution: None,
            planar_up: None,
            #[cfg(not(feature = "os-rng-seed"))]
            rng: rand_pcg::Pcg64Mcg::seed_from_u64(SAMPLING_SEED),
            #[cfg(feature = "os-rng-seed")]
            rng: rand::make_rng(),
        }
    }

    /// Enable the experimental CPU hierarchy. Call before inserting map points.
    pub fn enable_multiresolution(&mut self, capacity: usize, sensitivity: f32) {
        assert!(
            self.is_empty(),
            "enable multiresolution before inserting points"
        );
        let mut map =
            multiresolution::MultiResolutionMap::new(self.resolution, capacity, sensitivity);
        map.set_planar(self.planar_up);
        self.multiresolution = Some(alloc::boxed::Box::new(map));
        // Release the unused fixed-map storage: capacity is a total cell budget.
        self.livodish = Livodish::new(0, sensitivity, self.resolution / 4.0);
    }

    /// Keep COIN-BIEVR height and intensity images in the voxels. Call before
    /// inserting map points. Not available with the multiresolution map.
    /// Keep intensity images in the voxels for photometric registration. Call
    /// before inserting map points. With the multiresolution map the images
    /// live at the level of the map resolution.
    pub fn enable_intensity(&mut self, settings: IntensitySettings) {
        assert!(self.is_empty(), "enable intensity before inserting points");
        match &mut self.multiresolution {
            Some(map) => map.enable_intensity(settings),
            None => {
                self.intensity = Some(intensity::IntensityImages::new(
                    settings,
                    f64::from(self.resolution),
                    self.livodish.capacity(),
                ))
            }
        }
    }

    /// Voxels that hold intensity images.
    pub fn intensity_image_count(&self) -> usize {
        match &self.multiresolution {
            Some(map) => map.intensity_image_count(),
            None => self
                .intensity
                .as_ref()
                .map_or(0, intensity::IntensityImages::len),
        }
    }

    /// Drop every intensity image and keep the settings. The images rebuild
    /// from the scans integrated afterwards.
    pub fn clear_intensity_images(&mut self) {
        match &mut self.multiresolution {
            Some(map) => map.clear_intensity_images(),
            None => {
                if let Some(images) = &mut self.intensity {
                    images.clear();
                }
            }
        }
    }

    /// The settings of the intensity images, when the map keeps them.
    pub fn intensity_settings(&self) -> Option<&IntensitySettings> {
        match &self.multiresolution {
            Some(map) => map.intensity_settings(),
            None => self.intensity.as_ref().map(|images| &images.settings),
        }
    }

    /// Edge of the voxels intensity images live in.
    pub fn image_resolution(&self) -> f64 {
        match &self.multiresolution {
            Some(map) => map.image_resolution(),
            None => f64::from(self.resolution),
        }
    }

    fn image_cell(&self, point: &Vector3<f64>) -> intensity::Cell {
        let inverse = self.image_resolution().recip();
        core::array::from_fn(|i| (point[i] * inverse).floor() as i32)
    }

    fn observed_image(&self, cell: &intensity::Cell) -> Option<&intensity::IntensityImage> {
        if let Some(map) = &self.multiresolution {
            return map.intensity_image(cell);
        }
        let index = self
            .livodish
            .index_of(&Self::hash_grid(&(cell[0], cell[1], cell[2])))?;
        self.intensity
            .as_ref()?
            .get(index)
            .filter(|image| image.is_observed() && image.cell() == *cell)
    }

    /// Whether the map holds a voxel at the level intensity images live at.
    pub fn holds_image_voxel(&self, cell: [i32; 3]) -> bool {
        match &self.multiresolution {
            Some(map) => map.holds_image_cell(&cell),
            None => self
                .livodish
                .index_of(&Self::hash_grid(&(cell[0], cell[1], cell[2])))
                .is_some(),
        }
    }

    /// What the selection sees of the image of a voxel at the image level.
    pub fn intensity_view(&self, cell: [i32; 3]) -> Option<ImageView> {
        self.observed_image(&cell)
            .map(intensity::IntensityImage::view)
    }

    /// The image of the voxel holding `point`, or of the neighbour whose
    /// centroid lies closest when that voxel has none.
    fn image_near(&self, point: &Vector3<f64>) -> Option<&intensity::IntensityImage> {
        let cell = self.image_cell(point);
        if let Some(image) = self.observed_image(&cell) {
            return Some(image);
        }
        let mut best: Option<(f64, &intensity::IntensityImage)> = None;
        for offset in [
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
        ] {
            let neighbour: intensity::Cell = core::array::from_fn(|i| cell[i] + offset[i]);
            let Some(image) = self.observed_image(&neighbour) else {
                continue;
            };
            let distance = (point - image.centroid()).norm_squared();
            if best.is_none_or(|(d, _)| distance <= d) {
                best = Some((distance, image));
            }
        }
        best.map(|(_, image)| image)
    }

    /// The robustly weighted photometric row of a sample at world `point`.
    pub fn photometric_row(
        &self,
        point: &Vector3<f64>,
        sample: &IntensitySample,
    ) -> Option<PhotometricResidual> {
        let settings = self.intensity_settings()?;
        self.image_near(point)?
            .weighted_row(point, sample.intensity, settings)
    }

    /// The unweighted photometric residual of a raw intensity at world `point`.
    pub fn photometric_residual(
        &self,
        point: &Vector3<f64>,
        intensity: f64,
    ) -> Option<PhotometricResidual> {
        let settings = self.intensity_settings()?;
        self.image_near(point)?.residual(point, intensity, settings)
    }

    /// Points for photometric rows along the directions the plane geometry
    /// constrains least. Points are in the lidar frame and `pose` maps them
    /// into the map.
    pub fn sample_intensity(
        &self,
        points: &[pelorus_core::PointXYZIT],
        pose: &nalgebra::Isometry3<f64>,
    ) -> Vec<IntensitySample> {
        let Some(settings) = self.intensity_settings() else {
            return Vec::new();
        };
        intensity::sample(settings, self.image_resolution(), points, pose, |cell| {
            self.observed_image(cell)
        })
    }

    /// Feed the intensity images of existing voxels with a scan. Call after the
    /// scan updated the distributions. Points in voxels the map does not hold
    /// are skipped.
    pub fn integrate_intensity(
        &mut self,
        points: &[pelorus_core::PointXYZIT],
        transform: &nalgebra::Isometry3<pelorus_core::Real>,
    ) {
        let scan = self.scan_number;
        if let Some(map) = &mut self.multiresolution {
            map.integrate_intensity(points, transform, scan);
            return;
        }
        if self.intensity.is_none() {
            return;
        }
        let transform_f64: nalgebra::Isometry3<f64> = transform.cast();
        let mut keyed: Vec<(intensity::Cell, intensity::MapPoint)> = points
            .iter()
            .filter_map(|p| {
                let point = intensity::MapPoint::new(p, &transform_f64)?;
                Some((self.image_cell(&point.position.coords), point))
            })
            .collect();
        // Stable, so the points of a cell keep their scan order.
        keyed.sort_by_key(|(cell, _)| *cell);
        let points: Vec<intensity::MapPoint> = keyed.iter().map(|(_, point)| *point).collect();
        let mut groups = Vec::new();
        let mut begin = 0;
        for group in keyed.chunk_by(|a, b| a.0 == b.0) {
            let cell = group[0].0;
            let end = begin + group.len();
            if let Some(index) = self
                .livodish
                .index_of(&Self::hash_grid(&(cell[0], cell[1], cell[2])))
            {
                groups.push((index, cell, &points[begin..end]));
            }
            begin = end;
        }
        if let Some(images) = &mut self.intensity {
            images.integrate_scan(&groups, scan);
        }
    }

    /// Fit lines within the scan plane with normal `up`, for a planar lidar.
    /// The fitted planes stand perpendicular to the scan plane through these
    /// lines, so they constrain only the motion within the scan plane.
    pub fn set_planar(&mut self, up: Vector3<f32>) {
        self.planar_up = up.try_normalize(1e-6);
        if let Some(map) = &mut self.multiresolution {
            map.set_planar(self.planar_up);
        }
    }

    /// The step the map moves by exactly: one cell of its coarsest level.
    pub fn origin_cell(&self) -> f32 {
        match &self.multiresolution {
            Some(map) => map.coarsest_resolution(),
            None => self.resolution,
        }
    }

    /// Moves the map by `cells` of [`origin_cell`](Self::origin_cell), so its
    /// coordinates follow a computation frame that moved by as much.
    pub fn shift_origin(&mut self, cells: [i32; 3]) {
        let cell = self.origin_cell();
        let offset = nalgebra::Vector3::from(cells.map(|c| c as f32 * cell));
        match &mut self.multiresolution {
            Some(map) => map.shift(cells, offset),
            None => {
                self.livodish
                    .shift(Self::hash_grid(&(cells[0], cells[1], cells[2])), offset);
                if let Some(images) = &mut self.intensity {
                    let metres =
                        nalgebra::Vector3::from(cells.map(f64::from)) * f64::from(self.resolution);
                    images.shift(cells, metres);
                }
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        if let Some(map) = &self.multiresolution {
            return map.is_empty();
        }
        self.livodish.is_empty()
    }

    pub fn add(
        &mut self,
        points: &[pelorus_core::PointXYZIT],
        transform: &nalgebra::Isometry3<pelorus_core::Real>,
        scan_id: usize,
    ) {
        #[cfg(feature = "rayon")]
        let execution_mode = ExecutionMode::Rayon;
        #[cfg(not(feature = "rayon"))]
        let execution_mode = ExecutionMode::Sequential;
        let _ = self.add_with_execution_mode(points, transform, scan_id, execution_mode);
    }

    pub fn add_with_execution_mode(
        &mut self,
        points: &[pelorus_core::PointXYZIT],
        transform: &nalgebra::Isometry3<pelorus_core::Real>,
        scan_id: usize,
        execution_mode: ExecutionMode,
    ) -> Option<pelorus_core::Real> {
        self.scan_number = scan_id;
        if let Some(map) = &mut self.multiresolution {
            map.add(points, transform, scan_id);
            return None;
        }

        let current_scan_number = self.scan_number;

        let mut keyed_points = points
            .iter()
            .map(|p| {
                let transform_f32: nalgebra::Isometry3<f32> = transform.cast();
                let global_p = transform_f32.transform_point(&Point3::new(p.x, p.y, p.z));
                (global_p, hash(&global_p, self.resolution))
            })
            .collect::<Vec<_>>();

        let sort_started = pelorus_core::Instant::now();
        sort_unstable_by_key(&mut keyed_points, |(_, key)| *key, execution_mode);
        let mut adaptive_nanos = sort_started.elapsed().as_nanos() as pelorus_core::Real;

        // TODO chunk by seems extremely fast on M3 Pro
        // #[cfg(feature = "parallel")]
        // {
        // if keyed_points.len() > PAR_SORT_BOUNDARY {

        // use rayon::{iter::ParallelIterator, slice::ParallelSlice};
        // keyed_points
        //     .par_chunk_by(|a, b| a.0 == b.0)
        //     .map(|group_slice| {
        //         let dist = VoxelDistribution::from_points(group_slice, current_scan_number);
        //         let grid = self.pos2grid(&PointXYZ {
        //             x: dist.mean.x,
        //             y: dist.mean.y,
        //             z: dist.mean.z,
        //         });
        //         let voxel_key = Self::hash_grid(&grid);
        //         (dist, voxel_key)
        //     })
        //     .collect::<Vec<_>>()
        //     .into_iter()
        //     .for_each(|(dist, voxel_key)| {
        //         self.livodish.add(dist, voxel_key, self.scan_number);
        //     });
        // } else {
        //     keyed_points
        //         .chunk_by(|a, b| a.0 == b.0)
        //         .map(|group_slice| find_medoid_in_slice(group_slice))
        //         .collect()
        // }
        // }
        // #[cfg(not(feature = "parallel"))]
        // {
        keyed_points
            .chunk_by(|a, b| a.1 == b.1)
            .for_each(|group_slice| {
                let dist = VoxelDistribution::from_points(group_slice, current_scan_number);
                let grid = self.pos2grid(&PointXYZ {
                    x: dist.mean.x,
                    y: dist.mean.y,
                    z: dist.mean.z,
                });
                let voxel_key = Self::hash_grid(&grid);
                let added = self
                    .livodish
                    .add(dist, voxel_key, self.scan_number, execution_mode);
                if let Some((index, true)) = added
                    && let Some(images) = &mut self.intensity
                {
                    images.evicted(index);
                }
            });
        // }

        // Re-arranges the map to be ready for new inserts.
        let build_started = pelorus_core::Instant::now();
        self.livodish.build(self.scan_number, execution_mode);
        adaptive_nanos += build_started.elapsed().as_nanos() as pelorus_core::Real;
        Some(adaptive_nanos / points.len().max(1) as pelorus_core::Real)
    }

    #[inline(always)]
    pub fn sample_from_distribution<R: Rng + ?Sized>(
        distribution: VoxelDistribution,
        num_samples: usize,
        rng: &mut R,
        result: &mut [nalgebra::Point3<f32>],
    ) {
        let standard_normal = Normal::new(0.0, 1.0).unwrap();
        let mut samples_iter = standard_normal.sample_iter(rng);

        for res in result.iter_mut().take(num_samples) {
            let rand_vec = Vector3::new(
                samples_iter.next().unwrap(),
                samples_iter.next().unwrap(),
                samples_iter.next().unwrap(),
            );
            *res = distribution.mean + distribution.transform * rand_vec;
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn k_nearest_neighbor_query(
        &self,
        query: &PointXYZ,
        k: usize,
        max_range: f32,
        result: &mut [PointXYZ],
        out_size: &mut usize,
    ) -> bool {
        let sq_max_range = max_range * max_range;

        if k == 0 || result.is_empty() {
            *out_size = 0;
            return false;
        }

        let mut rng = self.rng.clone();
        let query_p = nalgebra::Point3::new(query.x, query.y, query.z);

        const MAX_NEIGHBORS: usize = 27;
        let mut cached_neighbors: [Option<VoxelDistribution>; MAX_NEIGHBORS] =
            [None; MAX_NEIGHBORS];
        let mut num_cached = 0;
        let mut total_density = 0u64;

        let mut cache_and_sum_density = |grids: &[(i32, i32, i32)]| {
            for g in grids {
                let k = Self::hash_grid(g);

                if let Some(dist) = self.livodish.find(&k)
                    && dist.point_count > 0
                    && num_cached < MAX_NEIGHBORS
                {
                    cached_neighbors[num_cached] = Some(dist);
                    total_density += dist.point_count;
                    num_cached += 1;
                }
            }
        };

        let grid = self.pos2grid(query);
        match self.nearby_type {
            IVoxNearbyType::Center => cache_and_sum_density(&[grid]),
            IVoxNearbyType::Nearby6 => cache_and_sum_density(&Self::nearby_6(grid)),
            IVoxNearbyType::Nearby18 => cache_and_sum_density(&Self::nearby_18(grid)),
            IVoxNearbyType::Nearby26 => cache_and_sum_density(&Self::nearby_26(grid)),
        };

        if total_density == 0 {
            *out_size = 0;
            return false;
        }

        let mut current_found_count = 0;

        let mut sampled_out = [Point3::default(); MAX_NEIGHBORS];
        for cached in &cached_neighbors[..num_cached] {
            if current_found_count >= k {
                break;
            }

            if let Some(dist) = *cached {
                let relative_density = dist.point_count as f64 / total_density as f64;
                let mut sample_count = (relative_density * k as f64).round() as usize;

                let samples_needed = k - current_found_count;
                sample_count = sample_count.min(samples_needed);

                if sample_count == 0 {
                    continue;
                }

                Self::sample_from_distribution(dist, sample_count, &mut rng, &mut sampled_out);

                for i in 0..sample_count {
                    let p = unsafe { sampled_out.get_unchecked(i) };
                    if (query_p - p).norm_squared() < sq_max_range {
                        result[current_found_count] = PointXYZ::new(p.x, p.y, p.z);
                        current_found_count += 1;

                        if current_found_count >= k {
                            break;
                        }
                    }
                }
            }
        }

        *out_size = current_found_count;
        *out_size > 0
    }

    fn symmetric_eigen_3x3(a: &Matrix3<f32>) -> Vector3<f32> {
        let trace_a = a.trace();

        let c2 = (a[(0, 0)] * a[(1, 1)] + a[(0, 0)] * a[(2, 2)] + a[(1, 1)] * a[(2, 2)])
            - (a[(0, 1)] * a[(0, 1)] + a[(0, 2)] * a[(0, 2)] + a[(1, 2)] * a[(1, 2)]);

        let det_a = a.determinant();

        let p = -trace_a;
        let q = c2;
        let r = -det_a;

        let a_cub = (3.0 * q - p * p) / 3.0;
        let b_cub = (2.0 * p * p * p - 9.0 * p * q + 27.0 * r) / 27.0;

        let angle = if a_cub.abs() < 1e-6 {
            0.0
        } else {
            let acos_arg = (-b_cub / 2.0) / (-a_cub * a_cub * a_cub / 27.0).sqrt();
            // Clamp the argument to acos to handle floating point inaccuracies
            acos_arg.clamp(-1.0, 1.0).acos()
        };

        use pelorus_core::math::cosf;
        let two_sqrt_neg_a_div_3 = 2.0 * (-a_cub / 3.0).sqrt();
        let p_div_3 = p / 3.0;

        // Root 1
        let e1 = two_sqrt_neg_a_div_3 * cosf(angle / 3.0) - p_div_3;
        // Root 2
        let e2 = two_sqrt_neg_a_div_3 * cosf((angle + 2.0 * core::f32::consts::PI) / 3.0) - p_div_3;
        // Root 3
        let e3 = two_sqrt_neg_a_div_3 * cosf((angle + 4.0 * core::f32::consts::PI) / 3.0) - p_div_3;

        Vector3::new(e1, e2, e3)
    }

    pub fn plane_fit_from_distributions(&self, query: &PointXYZ) -> Option<[f32; 4]> {
        if let Some(map) = &self.multiresolution {
            let matched = map.query(&Point3::new(query.x, query.y, query.z))?;
            log::trace!("Multi-resolution correspondence at level {}", matched.level);
            return Some(matched.plane);
        }
        let mut merged_dist = VoxelDistribution::new();

        let grid = self.pos2grid(query);
        let neighbor_grids = match self.nearby_type {
            IVoxNearbyType::Center => [
                (grid.0, grid.1, grid.2),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
            ],
            IVoxNearbyType::Nearby6 => {
                let n6 = Self::nearby_6(grid);
                let mut res = [(0, 0, 0); 27];
                res[..7].copy_from_slice(&n6);
                res
            }
            IVoxNearbyType::Nearby18 => {
                let n18 = Self::nearby_18(grid);
                let mut res = [(0, 0, 0); 27];
                res[..19].copy_from_slice(&n18);
                res
            }
            IVoxNearbyType::Nearby26 => Self::nearby_26(grid),
        };

        let n_cells = match self.nearby_type {
            IVoxNearbyType::Center => 1,
            IVoxNearbyType::Nearby6 => 7,
            IVoxNearbyType::Nearby18 => 19,
            IVoxNearbyType::Nearby26 => 27,
        };

        for g in neighbor_grids[..n_cells].iter() {
            let k = Self::hash_grid(g);
            if let Some(dist) = self.livodish.find(&k) {
                merged_dist.pool(dist);
            }
        }

        if merged_dist.point_count < 3 {
            return None;
        }

        if let Some(up) = &self.planar_up {
            let (normal, _, along, across) = planar_line(&merged_dist.covariance, up)?;
            // The same limits as the multiresolution map's line fit.
            let max_thickness = 0.15 * self.resolution;
            if along < 1e-4 || across > max_thickness * max_thickness || across > 0.1 * along {
                return None;
            }
            let d = -normal.dot(&merged_dist.mean.coords);
            return Some([normal.x, normal.y, normal.z, d]);
        }

        let eigenvalues = Self::symmetric_eigen_3x3(&merged_dist.covariance);
        let mut eigenvalues_vec = [eigenvalues.x, eigenvalues.y, eigenvalues.z];
        eigenvalues_vec.sort_unstable_by(|a, b| a.total_cmp(b));

        if eigenvalues_vec[0].is_nan() || eigenvalues_vec[2].is_nan() {
            return None;
        }

        let lambda_0 = eigenvalues_vec[0];
        let lambda_2 = eigenvalues_vec[2];

        if lambda_2 < 1e-9 {
            return None;
        }

        let sphericity = lambda_0 / lambda_2;

        if sphericity > 0.5 {
            return None;
        }

        let min_eigenvalue = lambda_0;

        let mut m = merged_dist.covariance;
        m[(0, 0)] -= min_eigenvalue;
        m[(1, 1)] -= min_eigenvalue;
        m[(2, 2)] -= min_eigenvalue;

        let row0 = m.row(0).transpose();
        let row1 = m.row(1).transpose();
        let row2 = m.row(2).transpose();

        let v1 = row0.cross(&row1);
        let v2 = row1.cross(&row2);
        let v3 = row2.cross(&row0);

        let mag1_sq = v1.norm_squared();
        let mag2_sq = v2.norm_squared();
        let mag3_sq = v3.norm_squared();

        let normal_vec = if mag1_sq > mag2_sq && mag1_sq > mag3_sq {
            v1
        } else if mag2_sq > mag3_sq {
            v2
        } else {
            v3
        };

        let normal = normal_vec.try_normalize(1e-12)?;

        let d = -normal.dot(&merged_dist.mean.coords);

        Some([normal.x, normal.y, normal.z, d])
    }

    #[inline(always)]
    fn nearby_6(grid_key: (i32, i32, i32)) -> [(i32, i32, i32); 7] {
        let (gx, gy, gz) = grid_key;
        [
            (gx, gy, gz),
            (gx - 1, gy, gz),
            (gx + 1, gy, gz),
            (gx, gy + 1, gz),
            (gx, gy - 1, gz),
            (gx, gy, gz - 1),
            (gx, gy, gz + 1),
        ]
    }

    #[inline(always)]
    fn nearby_18(grid_key: (i32, i32, i32)) -> [(i32, i32, i32); 19] {
        let (gx, gy, gz) = grid_key;
        [
            (gx, gy, gz),
            (gx - 1, gy, gz),
            (gx + 1, gy, gz),
            (gx, gy + 1, gz),
            (gx, gy - 1, gz),
            (gx, gy, gz - 1),
            (gx, gy, gz + 1),
            (gx + 1, gy + 1, gz),
            (gx - 1, gy + 1, gz),
            (gx + 1, gy - 1, gz),
            (gx - 1, gy - 1, gz),
            (gx + 1, gy, gz + 1),
            (gx - 1, gy, gz + 1),
            (gx + 1, gy, gz - 1),
            (gx - 1, gy, gz - 1),
            (gx, gy + 1, gz + 1),
            (gx, gy - 1, gz + 1),
            (gx, gy + 1, gz - 1),
            (gx, gy - 1, gz - 1),
        ]
    }

    #[inline(always)]
    fn nearby_26(grid_key: (i32, i32, i32)) -> [(i32, i32, i32); 27] {
        let (gx, gy, gz) = grid_key;
        [
            (gx, gy, gz),
            (gx - 1, gy, gz),
            (gx + 1, gy, gz),
            (gx, gy + 1, gz),
            (gx, gy - 1, gz),
            (gx, gy, gz - 1),
            (gx, gy, gz + 1),
            (gx + 1, gy + 1, gz),
            (gx - 1, gy + 1, gz),
            (gx + 1, gy - 1, gz),
            (gx - 1, gy - 1, gz),
            (gx + 1, gy, gz + 1),
            (gx - 1, gy, gz + 1),
            (gx + 1, gy, gz - 1),
            (gx - 1, gy, gz - 1),
            (gx, gy + 1, gz + 1),
            (gx, gy - 1, gz + 1),
            (gx, gy + 1, gz - 1),
            (gx, gy - 1, gz - 1),
            (gx + 1, gy + 1, gz + 1),
            (gx - 1, gy + 1, gz + 1),
            (gx + 1, gy - 1, gz + 1),
            (gx + 1, gy + 1, gz - 1),
            (gx - 1, gy - 1, gz + 1),
            (gx - 1, gy + 1, gz - 1),
            (gx + 1, gy - 1, gz - 1),
            (gx - 1, gy - 1, gz - 1),
        ]
    }

    #[inline(always)]
    pub fn pos2grid(&self, pos: &PointXYZ) -> (i32, i32, i32) {
        let gx = (pos.x * self.inverse_resolution).floor() as i32;
        let gy = (pos.y * self.inverse_resolution).floor() as i32;
        let gz = (pos.z * self.inverse_resolution).floor() as i32;
        (gx, gy, gz)
    }

    #[inline(always)]
    pub fn hash_grid(grid_key: &(i32, i32, i32)) -> i32 {
        const PRIME_1: u32 = 73_856_093;
        const PRIME_2: u32 = 471_943;
        const PRIME_3: u32 = 83_492_791;

        let h = (grid_key.0 as u32)
            .wrapping_mul(PRIME_1)
            .wrapping_add((grid_key.1 as u32).wrapping_mul(PRIME_2))
            .wrapping_add((grid_key.2 as u32).wrapping_mul(PRIME_3));

        h as i32 // Reinterpret bit pattern (matches GPU)
    }

    #[inline(always)]
    pub fn hash(point: &nalgebra::Point3<f32>, voxel_size: f32) -> i32 {
        const PRIME_1: u32 = 73_856_093;
        const PRIME_2: u32 = 471_943;
        const PRIME_3: u32 = 83_492_791;

        let xyz = point * (1.0 / voxel_size);

        let x = xyz.x.floor() as i32;
        let y = xyz.y.floor() as i32;
        let z = xyz.z.floor() as i32;

        let h = (x as u32)
            .wrapping_mul(PRIME_1)
            .wrapping_add((y as u32).wrapping_mul(PRIME_2))
            .wrapping_add((z as u32).wrapping_mul(PRIME_3));

        h as i32
    }

    pub fn clear(&mut self) {
        if let Some(map) = &mut self.multiresolution {
            map.clear();
            return;
        }
        self.livodish.clear();
        if let Some(images) = &mut self.intensity {
            images.clear();
        }
    }

    /// Mostly for testing purposes, is not efficient
    #[must_use]
    pub fn get_entire_map(&self) -> Vec<nalgebra::Point3<f32>> {
        if let Some(map) = &self.multiresolution {
            return map
                .distributions_with_levels()
                .into_iter()
                .map(|(d, _)| d.mean)
                .collect();
        }
        self.livodish.get_map()
    }

    #[must_use]
    pub fn get_distributions(&self) -> Vec<VoxelDistribution> {
        if let Some(map) = &self.multiresolution {
            return map.distributions();
        }
        self.livodish.get_distributions()
    }

    #[must_use]
    pub fn get_distributions_with_lru_scores(&self) -> Vec<localmap::VoxelDistributionLru> {
        if let Some(map) = &self.multiresolution {
            return map
                .distributions()
                .into_iter()
                .map(|distribution| localmap::VoxelDistributionLru {
                    lru_score: 1.0
                        / (1.0
                            + self
                                .scan_number
                                .saturating_sub(distribution.last_updated_at_scan)
                                as f32),
                    distribution,
                })
                .collect();
        }
        self.livodish.get_distributions_with_lru_scores()
    }

    /// All distributions tagged with the multiresolution level they live at
    /// (0 = finest, 3 = coarsest) and a relevance score in `[0, 1]`. The
    /// score ranks each cell by recency *within its level*
    /// (see [`rank_scores_by_recency`]) rather than a raw age-based decay:
    /// a lidar scan does not revisit every voxel every tick, so a raw
    /// `1/(1+age)` decay would make almost the entire map read as
    /// "irrelevant" within one or two scans. Ranking spreads scores evenly
    /// across `[0, 1]` regardless of scan cadence, matching how
    /// [`Self::get_distributions_with_lru_scores`]'s rank-based score
    /// behaves for the flat map. Unlike [`Self::get_distributions`], this
    /// does not collapse the pyramid to a single layer. The flat (non
    /// multiresolution) map reports level 0 for everything.
    #[must_use]
    pub fn get_distributions_with_levels(&self) -> Vec<(localmap::VoxelDistributionLru, u8)> {
        if let Some(map) = &self.multiresolution {
            let per_level = map.distributions_with_levels();
            let mut result = Vec::with_capacity(per_level.len());
            for level in 0..4u8 {
                let group: Vec<VoxelDistribution> = per_level
                    .iter()
                    .filter(|(_, l)| *l == level)
                    .map(|(d, _)| *d)
                    .collect();
                let ages: Vec<u64> = group
                    .iter()
                    .map(|d| self.scan_number.saturating_sub(d.last_updated_at_scan) as u64)
                    .collect();
                let scores = rank_scores_by_recency(&ages);
                result.extend(group.into_iter().zip(scores).map(|(distribution, score)| {
                    (
                        localmap::VoxelDistributionLru {
                            distribution,
                            lru_score: score,
                        },
                        level,
                    )
                }));
            }
            return result;
        }
        self.livodish
            .get_distributions_with_lru_scores()
            .into_iter()
            .map(|d| (d, 0u8))
            .collect()
    }
}

/// Ranks `ages` (smaller = more recent) into relevance scores in `[0, 1]`:
/// the most recent entry scores 1.0, the oldest scores toward 0.0, evenly
/// spread across the population regardless of the ages' absolute scale.
/// Mirrors `Livodish::get_distributions_with_lru_scores`'s `rank/capacity`
/// score, which is why the flat map's relevance coloring doesn't suffer the
/// same "decays to irrelevant within one scan" problem a raw age ratio would.
#[must_use]
pub fn rank_scores_by_recency(ages: &[u64]) -> Vec<f32> {
    let n = ages.len();
    if n <= 1 {
        return vec![1.0; n];
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| ages[i]);
    let mut scores = vec![0.0f32; n];
    let denom = (n - 1) as f32;
    for (rank, idx) in order.into_iter().enumerate() {
        scores[idx] = 1.0 - (rank as f32 / denom);
    }
    scores
}

#[cfg(test)]
mod origin_tests {
    use super::*;

    /// A tilted plane far from the world origin, sampled densely.
    fn plane_patch() -> Vec<pelorus_core::PointXYZIT> {
        (-20..=20)
            .flat_map(|x| {
                (-20..=20).map(move |y| {
                    let (x, y) = (x as f32 * 0.05, y as f32 * 0.05);
                    pelorus_core::PointXYZIT {
                        x,
                        y,
                        z: 0.1 * x - 0.05 * y,
                        intensity: 0.0,
                        timestamp: 0.0,
                    }
                })
            })
            .collect()
    }

    fn fit_before_and_after_shift(mut map: IVoxHashMap) {
        let at = nalgebra::Isometry3::translation(130.0, -70.0, 3.0);
        map.add(&plane_patch(), &at, 0);
        let query = PointXYZ::new(130.1, -70.05, 3.012);
        let before = map.plane_fit_from_distributions(&query).unwrap();

        let cells = [32, -16, 1];
        map.shift_origin(cells);
        let cell = map.origin_cell();
        let shifted = PointXYZ::new(
            query.x - cells[0] as f32 * cell,
            query.y - cells[1] as f32 * cell,
            query.z - cells[2] as f32 * cell,
        );
        let after = map.plane_fit_from_distributions(&shifted).unwrap();

        // Same normal, and the plane passes through the shifted query alike.
        for axis in 0..3 {
            assert!(
                (before[axis] - after[axis]).abs() < 1e-4,
                "{before:?} {after:?}"
            );
        }
        let distance = |plane: [f32; 4], p: &PointXYZ| {
            plane[0] * p.x + plane[1] * p.y + plane[2] * p.z + plane[3]
        };
        assert!((distance(before, &query) - distance(after, &shifted)).abs() < 1e-3);
    }

    #[test]
    fn multiresolution_map_fits_the_same_plane_after_moving() {
        let mut map = IVoxHashMap::new(0.5, 4096, IVoxNearbyType::Nearby26, 0.01);
        map.enable_multiresolution(4096, 0.01);
        fit_before_and_after_shift(map);
    }

    #[test]
    fn single_resolution_map_fits_the_same_plane_after_moving() {
        fit_before_and_after_shift(IVoxHashMap::new(0.5, 4096, IVoxNearbyType::Nearby26, 0.01));
    }
}

#[cfg(test)]
mod intensity_tests {
    use super::*;
    use nalgebra::Isometry3;
    use pelorus_core::PointXYZIT;

    /// A floor patch with intensity stripes along x.
    fn floor(offset: f32) -> Vec<PointXYZIT> {
        let mut points = Vec::new();
        for i in 0..80 {
            for j in 0..80 {
                let x = -1.0 + i as f32 * 0.025 + offset;
                let y = -1.0 + j as f32 * 0.025;
                let intensity = 0.5 + 0.4 * (x * 12.0).sin();
                points.push(PointXYZIT {
                    x,
                    y,
                    z: -0.75,
                    intensity,
                    timestamp: 0.0,
                });
            }
        }
        points
    }

    fn maps() -> [IVoxHashMap; 2] {
        let mut single = IVoxHashMap::new(0.5, 4096, IVoxNearbyType::Nearby26, 10.0);
        single.enable_intensity(IntensitySettings::default());
        let mut multi = IVoxHashMap::new(0.5, 4096 * 4, IVoxNearbyType::Nearby26, 10.0);
        multi.enable_multiresolution(4096 * 4, 10.0);
        multi.enable_intensity(IntensitySettings::default());
        let mut maps = [single, multi];
        for map in &mut maps {
            for k in 0..3 {
                let scan = floor(0.004 * k as f32);
                map.add(&scan, &Isometry3::identity(), k);
                map.integrate_intensity(&scan, &Isometry3::identity());
            }
        }
        maps
    }

    #[test]
    fn photometric_gradient_matches_finite_differences() {
        for map in maps() {
            let point = Vector3::new(0.33, 0.21, -0.75);
            let row = map.photometric_residual(&point, 140.0).unwrap();
            let step = 1e-4;
            for axis in 0..3 {
                let mut shifted = point;
                shifted[axis] += step;
                let moved = map.photometric_residual(&shifted, 140.0).unwrap();
                let numeric = (moved.residual - row.residual) / step;
                // The image gradient is a central difference over neighbouring
                // pixels, as upstream, not the exact slope of the bilinear patch.
                assert!(
                    (numeric - row.gradient[axis]).abs() < 0.15 * row.gradient.norm().max(1.0),
                    "axis {axis}: {numeric} vs {}",
                    row.gradient[axis]
                );
            }
            // The stripes run along x, so intensity constrains x only.
            assert!(row.gradient.x.abs() > 10.0 * row.gradient.y.abs());
        }
    }

    #[test]
    fn recentring_keeps_residuals() {
        for mut map in maps() {
            let point = Vector3::new(0.41, -0.37, -0.75);
            let before = map.photometric_residual(&point, 100.0).unwrap();
            let cells = [1, -2, 0];
            let metres = Vector3::from(cells.map(f64::from)) * f64::from(map.origin_cell());
            map.shift_origin(cells);
            let after = map.photometric_residual(&(point - metres), 100.0).unwrap();
            assert!((before.residual - after.residual).abs() < 1e-4);
            assert!((before.gradient - after.gradient).norm() < 1e-4);
        }
    }

    #[test]
    fn images_grow_only_from_integrated_scans() {
        let mut map = IVoxHashMap::new(0.5, 4096, IVoxNearbyType::Nearby26, 10.0);
        map.enable_intensity(IntensitySettings::default());
        for scan in 0..3 {
            map.add(&floor(0.0), &Isometry3::identity(), scan);
        }
        assert_eq!(map.intensity_image_count(), 0);
        map.integrate_intensity(&floor(0.0), &Isometry3::identity());
        assert!(map.intensity_image_count() > 0);
    }

    #[test]
    fn sampling_follows_texture_along_the_weak_directions() {
        for map in maps() {
            // A floor leaves x and y unconstrained, and the stripes texture x.
            let samples = map.sample_intensity(&floor(0.002), &Isometry3::identity());
            assert!(samples.len() > 100);
            assert!(samples.iter().all(|s| s.intensity >= 0.0));
        }
    }

    /// A 10 x 10 patch of a wall inside the voxel at `origin`.
    fn patch(origin: [f32; 3]) -> Vec<PointXYZIT> {
        (0..100)
            .map(|k| PointXYZIT {
                x: origin[0] + 0.25,
                y: origin[1] + 0.05 + (k % 10) as f32 * 0.04,
                z: origin[2] + 0.05 + (k / 10) as f32 * 0.04,
                intensity: 0.2 + 0.6 * ((k % 10) as f32 / 9.0),
                timestamp: 0.0,
            })
            .collect()
    }

    #[test]
    fn the_image_limit_drops_the_least_relevant_image() {
        let settings = IntensitySettings {
            max_images: 1,
            ..Default::default()
        };
        let mut map = IVoxHashMap::new(0.5, 16384, IVoxNearbyType::Nearby26, 10.0);
        map.enable_intensity(settings);
        let (old, fresh) = (patch([2.0, 0.0, 0.0]), patch([2.0, 1.0, 0.0]));
        map.add(&old, &Isometry3::identity(), 0);
        map.integrate_intensity(&old, &Isometry3::identity());
        map.add(&fresh, &Isometry3::identity(), 5);
        map.integrate_intensity(&fresh, &Isometry3::identity());
        assert_eq!(map.intensity_image_count(), 1);
        assert!(
            map.photometric_residual(&Vector3::new(2.25, 1.2, 0.2), 100.0)
                .is_some()
        );
        assert!(
            map.photometric_residual(&Vector3::new(2.25, 0.2, 0.2), 100.0)
                .is_none()
        );
    }
}
