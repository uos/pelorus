#ifndef PELORUS_CUDA_PHOTOMETRIC_H
#define PELORUS_CUDA_PHOTOMETRIC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Brightness normalization of a raw scan on the device. `params` is the word
// block of pelorus_sync::photometric::device_params. Writes one normalized
// intensity per point to `intensities_out`, -1 for points without a pixel.
// Returns false when the block does not describe `n_points` points.
bool photometric_normalize(void *stream, const Point *points, uint32_t n_points,
                           const uint32_t *params, uint32_t params_len,
                           float *intensities_out);

#ifdef __cplusplus
}
#endif

#endif // PELORUS_CUDA_PHOTOMETRIC_H
