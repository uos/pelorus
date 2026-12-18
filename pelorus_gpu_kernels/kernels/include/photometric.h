#ifndef PELORUS_GPU_PHOTOMETRIC_H
#define PELORUS_GPU_PHOTOMETRIC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
// The C API is the only part of the library visible outside it, see build.rs.
#pragma GCC visibility push(default)

// Brightness normalization of a raw scan on the device. `params` is the word
// block of pelorus_sync::photometric::device_params. Writes one normalized
// intensity per point to `intensities_out`, -1 for points without a pixel.
// Returns false when the block does not describe `n_points` points.
bool PELORUS_GPU_FN(photometric_normalize)(void *stream, const Point *points, uint32_t n_points,
                                           const uint32_t *params, uint32_t params_len,
                                           float *intensities_out);

#pragma GCC visibility pop
#ifdef __cplusplus
}
#endif

#endif // PELORUS_GPU_PHOTOMETRIC_H
