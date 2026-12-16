//! Brightness normalization of the raw scan intensity on the device. See
//! photometric.cu of pelorus_gpu_kernels.
use crate::{Stream, ffi};
use pelorus_core::PointXYZIT;

/// Normalizes the intensity image of `points` on the device and writes one
/// intensity per point to `intensities`, -1 for points without a pixel.
/// `params` is the word block of `pelorus_sync::photometric::device_params`
/// for `points.len()` points. Returns false when the block does not fit.
pub fn photometric_normalize_cuda(
    stream: &Stream,
    points: &[PointXYZIT],
    params: &[u32],
    intensities: &mut [f32],
) -> bool {
    const {
        assert!(size_of::<ffi::Point>() == size_of::<PointXYZIT>());
    };
    assert_eq!(points.len(), intensities.len(), "one intensity per point");
    unsafe {
        ffi::cuda_photometric_normalize(
            stream.stream.raw,
            points.as_ptr() as *const ffi::Point,
            points.len() as u32,
            params.as_ptr(),
            params.len() as u32,
            intensities.as_mut_ptr(),
        )
    }
}
