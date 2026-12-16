//! Intensity images of a device map, for the backends that hold the map on
//! their device. Each one matches the CPU images in pelorus_localmap.
use crate::ActiveBackend;
use nalgebra::Isometry3;
use pelorus_core::{LioConfig, PointXYZIT};
use pelorus_localmap::{IntensitySample, PhotometricResidual, ScanNormalization};

/// One per map, so the images sit behind a box and the backends of the
/// portable build do not size each other.
pub enum DeviceIntensity {
    #[cfg(feature = "cuda")]
    Cuda(Box<pelorus_cuda::CudaIntensity>),
    #[cfg(feature = "rocm")]
    Rocm(Box<pelorus_rocm::RocmIntensity>),
    #[cfg(feature = "vulkan")]
    Vulkan(Box<pelorus_vulkan::VulkanIntensity>),
    #[cfg(feature = "metal")]
    Metal(Box<pelorus_metal::MetalIntensity>),
}

impl DeviceIntensity {
    /// Images for the device map of `backend`, after the map was initialized.
    pub fn new(backend: &ActiveBackend, config: &LioConfig) -> Option<Self> {
        if !config.intensity.enabled() || !config.map_multiresolution || config.lidar_planar {
            return None;
        }
        let settings = crate::pipeline::intensity_settings(config);
        match backend {
            #[cfg(feature = "cuda")]
            ActiveBackend::Cuda(stream) => Some(Self::Cuda(Box::new(
                pelorus_cuda::CudaIntensity::new(stream, settings, config.map_resolution),
            ))),
            #[cfg(feature = "rocm")]
            ActiveBackend::Rocm(stream) => Some(Self::Rocm(Box::new(
                pelorus_rocm::RocmIntensity::new(stream, settings, config.map_resolution),
            ))),
            #[cfg(feature = "vulkan")]
            ActiveBackend::Vulkan(stream) => Some(Self::Vulkan(Box::new(
                pelorus_vulkan::VulkanIntensity::new(stream, settings, config.map_resolution),
            ))),
            #[cfg(feature = "metal")]
            ActiveBackend::Metal(stream) => Some(Self::Metal(Box::new(
                pelorus_metal::MetalIntensity::new(stream, settings, config.map_resolution),
            ))),
            _ => None,
        }
    }

    pub fn image_count(&self) -> usize {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(images) => images.image_count(),
            #[cfg(feature = "rocm")]
            Self::Rocm(images) => images.image_count(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(images) => images.image_count(),
            #[cfg(feature = "metal")]
            Self::Metal(images) => images.image_count(),
        }
    }

    /// Put the full scan of a registration on the device, before `sample`
    /// and `integrate` read it. With `normalization`, the device brings the
    /// intensities of its copy onto the 0..1 scale as
    /// `pelorus_localmap::normalize_scan_intensity` does, and `points` keeps
    /// the raw ones.
    pub fn load_scan(
        &mut self,
        backend: &ActiveBackend,
        points: &[PointXYZIT],
        normalization: Option<ScanNormalization>,
    ) {
        match (self, backend) {
            #[cfg(feature = "cuda")]
            (Self::Cuda(images), ActiveBackend::Cuda(stream)) => {
                images.load_scan(stream, points, normalization)
            }
            #[cfg(feature = "rocm")]
            (Self::Rocm(images), ActiveBackend::Rocm(stream)) => {
                images.load_scan(stream, points, normalization)
            }
            #[cfg(feature = "vulkan")]
            (Self::Vulkan(images), ActiveBackend::Vulkan(stream)) => {
                images.load_scan(stream, points, normalization)
            }
            #[cfg(feature = "metal")]
            (Self::Metal(images), ActiveBackend::Metal(stream)) => {
                images.load_scan(stream, points, normalization)
            }
            #[allow(unreachable_patterns)]
            _ => panic!("intensity images and map backend differ"),
        }
    }

    /// Update the images with a full scan after the map took the scan.
    pub fn integrate(
        &mut self,
        backend: &ActiveBackend,
        points: &[PointXYZIT],
        pose: &Isometry3<f64>,
        scan: usize,
    ) {
        match (self, backend) {
            #[cfg(feature = "cuda")]
            (Self::Cuda(images), ActiveBackend::Cuda(stream)) => {
                images.integrate(stream, points, pose, scan)
            }
            #[cfg(feature = "rocm")]
            (Self::Rocm(images), ActiveBackend::Rocm(stream)) => {
                images.integrate(stream, points, pose, scan)
            }
            #[cfg(feature = "vulkan")]
            (Self::Vulkan(images), ActiveBackend::Vulkan(stream)) => {
                images.integrate(stream, points, pose, scan)
            }
            #[cfg(feature = "metal")]
            (Self::Metal(images), ActiveBackend::Metal(stream)) => {
                images.integrate(stream, points, pose, scan)
            }
            #[allow(unreachable_patterns)]
            _ => panic!("intensity images and map backend differ"),
        }
    }

    /// Points for photometric rows, as `IVoxHashMap::sample_intensity`.
    pub fn sample(
        &mut self,
        backend: &ActiveBackend,
        points: &[PointXYZIT],
        pose: &Isometry3<f64>,
    ) -> Vec<IntensitySample> {
        match (self, backend) {
            #[cfg(feature = "cuda")]
            (Self::Cuda(images), ActiveBackend::Cuda(stream)) => {
                images.sample(stream, points, pose)
            }
            #[cfg(feature = "rocm")]
            (Self::Rocm(images), ActiveBackend::Rocm(stream)) => {
                images.sample(stream, points, pose)
            }
            #[cfg(feature = "vulkan")]
            (Self::Vulkan(images), ActiveBackend::Vulkan(stream)) => {
                images.sample(stream, points, pose)
            }
            #[cfg(feature = "metal")]
            (Self::Metal(images), ActiveBackend::Metal(stream)) => {
                images.sample(stream, points, pose)
            }
            #[allow(unreachable_patterns)]
            _ => panic!("intensity images and map backend differ"),
        }
    }

    /// The weighted photometric row of each sample, as `IVoxHashMap::photometric_row`.
    pub fn rows(
        &mut self,
        backend: &ActiveBackend,
        samples: &[IntensitySample],
        pose: &Isometry3<f64>,
    ) -> Vec<Option<PhotometricResidual>> {
        match (self, backend) {
            #[cfg(feature = "cuda")]
            (Self::Cuda(images), ActiveBackend::Cuda(stream)) => images.rows(stream, samples, pose),
            #[cfg(feature = "rocm")]
            (Self::Rocm(images), ActiveBackend::Rocm(stream)) => images.rows(stream, samples, pose),
            #[cfg(feature = "vulkan")]
            (Self::Vulkan(images), ActiveBackend::Vulkan(stream)) => {
                images.rows(stream, samples, pose)
            }
            #[cfg(feature = "metal")]
            (Self::Metal(images), ActiveBackend::Metal(stream)) => {
                images.rows(stream, samples, pose)
            }
            #[allow(unreachable_patterns)]
            _ => panic!("intensity images and map backend differ"),
        }
    }
}
