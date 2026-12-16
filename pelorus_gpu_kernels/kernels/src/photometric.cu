// Brightness normalization of the raw scan intensity image, the device
// version of pelorus_sync/src/photometric.rs, and the one of the full scan for
// photometric registration, the device version of normalize_scan_intensity in
// pelorus_localmap/src/intensity.rs. Every float operation follows the CPU
// reference in order and rounding, except the cell sums of the scan
// normalization, which add in any order. build.rs compiles this file without
// fused multiply-add, and the arc tangent is the libm (musl) algorithm, so the
// image normalization matches the CPU bit for bit.
#include <algorithm>
#include <core/cuda_wait.cuh>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>

#include <core/gpu_compat.cuh>

// sqrtf and float division round correctly by default on both backends, with
// nvcc's -prec-sqrt and -prec-div and with hipcc's
// -fhip-fp32-correctly-rounded-divide-sqrt. HIP defines __fsqrt_rn as an
// approximate square root, so the kernels use sqrtf.

#include <core/gpu_backend.cuh>
#include <pelorus_gpu.h>
#include <localmap.cuh>

#define PM_CHECK(call)                                                         \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, PELORUS_GPU_NAME " error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(_e));                                   \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

namespace rm = rmagine;

namespace {

constexpr uint32_t THREADS = 256;

// Word indices of the parameter block header.
constexpr uint32_t P_ORGANIZED = 0;
constexpr uint32_t P_WIDTH = 1;
constexpr uint32_t P_HEIGHT = 2;
constexpr uint32_t P_FOV_UP = 3;
constexpr uint32_t P_FOV_DOWN = 4;
constexpr uint32_t P_FOV_RANGE = 5;
constexpr uint32_t P_WIDTH_F = 6;
constexpr uint32_t P_HEIGHT_F = 7;
constexpr uint32_t P_SCALE = 8;
constexpr uint32_t P_RX = 9;
constexpr uint32_t P_RY = 10;
constexpr uint32_t P_HP_LEN = 11;
constexpr uint32_t P_LP_LEN = 12;
constexpr uint32_t P_MASK_COUNT = 13;
constexpr uint32_t P_N = 14;
constexpr uint32_t P_OFF_START = 15;
constexpr uint32_t P_HP_START = 16;
constexpr uint32_t P_LP_START = 17;
constexpr uint32_t P_MASK_START = 18;
constexpr uint32_t P_HEADER = 20;

__device__ __forceinline__ float pf(const uint32_t *p, uint32_t i) {
    return __uint_as_float(p[i]);
}

// musl atanf.
__device__ float pm_atanf(float x) {
    const float atanhi[4] = {__uint_as_float(0x3eed6338u), __uint_as_float(0x3f490fdau),
                             __uint_as_float(0x3f7b985eu), __uint_as_float(0x3fc90fdau)};
    const float atanlo[4] = {__uint_as_float(0x31ac3769u), __uint_as_float(0x33222168u),
                             __uint_as_float(0x33140fb4u), __uint_as_float(0x33a22168u)};
    const float at0 = __uint_as_float(0x3eaaaaa9u);
    const float at1 = __uint_as_float(0xbe4cca98u);
    const float at2 = __uint_as_float(0x3e11f50du);
    const float at3 = __uint_as_float(0xbdda1247u);
    const float at4 = __uint_as_float(0x3d7cac25u);

    uint32_t ix = __float_as_uint(x);
    const bool sign = (ix >> 31) != 0;
    ix &= 0x7fffffffu;
    if (ix >= 0x4c800000u) {
        if (ix > 0x7f800000u) {
            return x;
        }
        return sign ? -atanhi[3] : atanhi[3];
    }
    int id;
    if (ix < 0x3ee00000u) {
        if (ix < 0x39800000u) {
            return x;
        }
        id = -1;
    } else {
        x = fabsf(x);
        if (ix < 0x3f980000u) {
            if (ix < 0x3f300000u) {
                x = __fdiv_rn(2.0f * x - 1.0f, 2.0f + x);
                id = 0;
            } else {
                x = __fdiv_rn(x - 1.0f, x + 1.0f);
                id = 1;
            }
        } else if (ix < 0x401c0000u) {
            x = __fdiv_rn(x - 1.5f, 1.0f + 1.5f * x);
            id = 2;
        } else {
            x = __fdiv_rn(-1.0f, x);
            id = 3;
        }
    }
    const float z = x * x;
    const float w = z * z;
    const float s1 = z * (at0 + w * (at2 + w * at4));
    const float s2 = w * (at1 + w * at3);
    if (id < 0) {
        return x - x * (s1 + s2);
    }
    const float r = atanhi[id] - ((x * (s1 + s2) - atanlo[id]) - x);
    return sign ? -r : r;
}

// musl atan2f.
__device__ float pm_atan2f(float y, float x) {
    const float pi = __uint_as_float(0x40490fdbu);
    const float pi_lo = __uint_as_float(0xb3bbbd2eu);
    const float pi_2 = __uint_as_float(0x3fc90fdbu);
    const float pi_4 = __uint_as_float(0x3f490fdbu);
    const float pi3_4 = __uint_as_float(0x4016cbe4u);

    if (isnan(x) || isnan(y)) {
        return x + y;
    }
    uint32_t ix = __float_as_uint(x);
    uint32_t iy = __float_as_uint(y);
    if (ix == 0x3f800000u) {
        return pm_atanf(y);
    }
    const uint32_t m = ((iy >> 31) & 1u) | ((ix >> 30) & 2u);
    ix &= 0x7fffffffu;
    iy &= 0x7fffffffu;
    if (iy == 0) {
        switch (m) {
        case 0:
        case 1:
            return y;
        case 2:
            return pi;
        default:
            return -pi;
        }
    }
    if (ix == 0) {
        return (m & 1u) ? -pi_2 : pi_2;
    }
    if (ix == 0x7f800000u) {
        if (iy == 0x7f800000u) {
            switch (m) {
            case 0:
                return pi_4;
            case 1:
                return -pi_4;
            case 2:
                return pi3_4;
            default:
                return -pi3_4;
            }
        }
        switch (m) {
        case 0:
            return 0.0f;
        case 1:
            return -0.0f;
        case 2:
            return pi;
        default:
            return -pi;
        }
    }
    if (ix + (26u << 23) < iy || iy == 0x7f800000u) {
        return (m & 1u) ? -pi_2 : pi_2;
    }
    float z;
    if ((m & 2u) && iy + (26u << 23) < ix) {
        z = 0.0f;
    } else {
        z = pm_atanf(fabsf(__fdiv_rn(y, x)));
    }
    switch (m) {
    case 0:
        return z;
    case 1:
        return -z;
    case 2:
        return pi - (z - pi_lo);
    default:
        return (z - pi_lo) - pi;
    }
}

// Interior indices take the first branch, so the running sums rarely pay
// for the modulo.
__device__ __forceinline__ uint32_t pm_reflect(int index, uint32_t size, bool repeat_edge) {
    if (index >= 0 && index < int(size)) {
        return uint32_t(index);
    }
    if (size == 1) {
        return 0;
    }
    const int period = repeat_edge ? int(2 * size) : int(2 * size - 2);
    int i = index % period;
    if (i < 0) {
        i += period;
    }
    if (i < int(size)) {
        return uint32_t(i);
    }
    return repeat_edge ? uint32_t(int(2 * size) - i - 1) : uint32_t(int(2 * size) - i - 2);
}

// Rust's saturating float to unsigned conversion, capped at u32.
__device__ __forceinline__ uint32_t pm_to_index(float v) {
    if (!(v > 0.0f)) {
        return 0;
    }
    if (v >= 4294967296.0f) {
        return 0xffffffffu;
    }
    return uint32_t(v);
}

__device__ bool pm_masked(const uint32_t *p, uint32_t col, uint32_t row) {
    const uint32_t count = p[P_MASK_COUNT];
    const uint32_t *masks = p + p[P_MASK_START];
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t *m = masks + 4 * i;
        if (col >= m[0] && col < m[1] && row >= m[2] && row < m[3]) {
            return true;
        }
    }
    return false;
}

__global__ void k_clear(const uint32_t *p, int *winner, float *image, uint32_t pixels) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixels) {
        return;
    }
    winner[i] = -1;
    image[i] = 0.0f;
}

__global__ void k_project(const uint32_t *p, const Point *points, int *pixel_of, int *winner,
                          uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const uint32_t width = p[P_WIDTH];
    const uint32_t height = p[P_HEIGHT];
    int pixel = -1;
    if (p[P_ORGANIZED]) {
        const uint32_t row = i / width;
        const uint32_t col = (i % width + p[p[P_OFF_START] + row]) % width;
        pixel = int(row * width + col);
    } else {
        const Point pt = points[i];
        const float horizontal = sqrtf(pt.x * pt.x + pt.y * pt.y);
        const float elevation =
            pm_atan2f(pt.z, horizontal) * __uint_as_float(0x42652ee1u);
        const float azimuth = pm_atan2f(pt.y, pt.x);
        const float fov_up = pf(p, P_FOV_UP);
        const uint32_t row = pm_to_index(
            __fdiv_rn(fov_up - elevation, pf(p, P_FOV_RANGE)) * pf(p, P_HEIGHT_F));
        const uint32_t col =
            pm_to_index(__fdiv_rn(azimuth + __uint_as_float(0x40490fdbu),
                                  __uint_as_float(0x40c90fdbu)) *
                        pf(p, P_WIDTH_F)) %
            width;
        if (isfinite(elevation) && isfinite(azimuth) && elevation <= fov_up &&
            elevation >= pf(p, P_FOV_DOWN) && row < height) {
            pixel = int(row * width + col);
        }
    }
    pixel_of[i] = pixel;
    if (pixel >= 0) {
        atomicMax(&winner[pixel], int(i));
    }
}

// The last point of a pixel in scan order writes it, as on the CPU.
__global__ void k_scatter(const uint32_t *p, const Point *points, const int *pixel_of,
                          const int *winner, float *image, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int pixel = pixel_of[i];
    if (pixel < 0 || winner[pixel] != int(i)) {
        return;
    }
    const uint32_t width = p[P_WIDTH];
    if (!p[P_ORGANIZED] && pm_masked(p, uint32_t(pixel) % width, uint32_t(pixel) / width)) {
        return;
    }
    const float value = points[i].i * 255.0f * pf(p, P_SCALE);
    image[pixel] = isfinite(value) ? fmaxf(value, 0.0f) : 0.0f;
}

__global__ void k_fir_vertical(const uint32_t *p, const float *image, float *high,
                               uint32_t pixels) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixels) {
        return;
    }
    const uint32_t width = p[P_WIDTH];
    const uint32_t height = p[P_HEIGHT];
    const uint32_t x = i % width;
    const int y = int(i / width);
    const uint32_t len = p[P_HP_LEN];
    const float *kernel = reinterpret_cast<const float *>(p + p[P_HP_START]);
    const int radius = int(len / 2);
    float value = 0.0f;
    for (uint32_t k = 0; k < len; ++k) {
        const uint32_t v = pm_reflect(y + int(k) - radius, height, false);
        value += kernel[k] * image[v * width + x];
    }
    high[i] = value;
}

__global__ void k_fir_horizontal(const uint32_t *p, const float *high, float *image,
                                 uint32_t pixels) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixels) {
        return;
    }
    const uint32_t width = p[P_WIDTH];
    const int x = int(i % width);
    const uint32_t row = i - uint32_t(x);
    const uint32_t len = p[P_LP_LEN];
    const float *kernel = reinterpret_cast<const float *>(p + p[P_LP_START]);
    const int radius = int(len / 2);
    float line = 0.0f;
    for (uint32_t k = 0; k < len; ++k) {
        const uint32_t u = pm_reflect(x + int(k) - radius, width, false);
        line += kernel[k] * high[row + u];
    }
    image[i] = fmaxf(image[i] - line, 0.0f);
}

__device__ __forceinline__ float pm_valid(float v) { return v > 0.0f ? 1.0f : 0.0f; }

// Rows up to this width go through shared memory.
constexpr uint32_t SHARED_ROW = 8192;

// Running box sums along each row in CPU order. One block per row loads the
// row to shared memory, then one thread runs the sum and another the count.
__global__ void k_box_rows(const uint32_t *p, const float *image, float *sum_out,
                           float *count_out) {
    extern __shared__ float shared_row[];
    const uint32_t y = blockIdx.x;
    const uint32_t width = p[P_WIDTH];
    const float *row = image + size_t(y) * width;
    if (width <= SHARED_ROW) {
        for (uint32_t x = threadIdx.x; x < width; x += blockDim.x) {
            shared_row[x] = row[x];
        }
        __syncthreads();
        row = shared_row;
    }
    if (threadIdx.x > 1) {
        return;
    }
    const bool counting = threadIdx.x == 1;
    float *out = (counting ? count_out : sum_out) + size_t(y) * width;
    const int rx = int(p[P_RX]);
    float sum = -0.0f;
    for (int x = -rx; x <= rx; ++x) {
        const float v = row[pm_reflect(x, width, true)];
        sum = sum + (counting ? pm_valid(v) : v);
    }
    for (uint32_t x = 0; x < width; ++x) {
        out[x] = sum;
        const float a = row[pm_reflect(int(x) + rx + 1, width, true)];
        const float b = row[pm_reflect(int(x) - rx, width, true)];
        sum += counting ? pm_valid(a) - pm_valid(b) : a - b;
    }
}

// Running box sums along each column and the normalization, one thread per
// column in CPU order.
__global__ void k_box_columns(const uint32_t *p, const float *sums, const float *counts,
                              float *image) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t width = p[P_WIDTH];
    const uint32_t height = p[P_HEIGHT];
    if (x >= width) {
        return;
    }
    const int ry = int(p[P_RY]);
    const bool organized = p[P_ORGANIZED] != 0;
    float sum = -0.0f;
    float count = -0.0f;
    for (int y = -ry; y <= ry; ++y) {
        const uint32_t v = pm_reflect(y, height, true);
        sum = sum + sums[size_t(v) * width + x];
        count = count + counts[size_t(v) * width + x];
    }
    for (uint32_t y = 0; y < height; ++y) {
        const size_t i = size_t(y) * width + x;
        float value = __fdiv_rn(140.0f * image[i], __fdiv_rn(sum, count + 1.0f) + 1.0f);
        if (value < 0.0f) {
            value = 0.0f;
        }
        if (value > 255.0f) {
            value = 255.0f;
        }
        value = __fdiv_rn(value, 255.0f);
        if (organized && pm_masked(p, x, y)) {
            value = -1.0f;
        }
        image[i] = value;
        const uint32_t a = pm_reflect(int(y) + ry + 1, height, true);
        const uint32_t b = pm_reflect(int(y) - ry, height, true);
        sum += sums[size_t(a) * width + x] - sums[size_t(b) * width + x];
        count += counts[size_t(a) * width + x] - counts[size_t(b) * width + x];
    }
}

__global__ void k_gather(const int *pixel_of, const float *image, float *out, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int pixel = pixel_of[i];
    out[i] = pixel < 0 ? -1.0f : image[pixel];
}

struct Scratch {
    Point *points = nullptr;
    int *pixel_of = nullptr;
    float *out = nullptr;
    Point *host_points = nullptr;
    float *host_out = nullptr;
    size_t point_capacity = 0;
    int *winner = nullptr;
    float *image = nullptr;
    float *high = nullptr;
    float *sums = nullptr;
    float *counts = nullptr;
    size_t pixel_capacity = 0;
    uint32_t *params = nullptr;
    size_t params_capacity = 0;
};

Scratch g_pm;
std::mutex g_pm_mutex;

template <typename T> void pm_free(T *&ptr) {
    if (ptr != nullptr) {
        (void)cudaFree(ptr);
        ptr = nullptr;
    }
}

template <typename T> void pm_free_host(T *&ptr) {
    if (ptr != nullptr) {
        (void)cudaFreeHost(ptr);
        ptr = nullptr;
    }
}

template <typename T> void pm_alloc(T *&ptr, size_t n) {
    PM_CHECK(cudaMalloc(reinterpret_cast<void **>(&ptr), n * sizeof(T)));
}

template <typename T> void pm_alloc_host(T *&ptr, size_t n) {
    PM_CHECK(cudaMallocHost(reinterpret_cast<void **>(&ptr), n * sizeof(T)));
}

void ensure(size_t points, size_t pixels, size_t params) {
    if (points > g_pm.point_capacity) {
        const size_t cap = std::max<size_t>(points + points / 2, 1024);
        pm_free(g_pm.points);
        pm_free(g_pm.pixel_of);
        pm_free(g_pm.out);
        pm_free_host(g_pm.host_points);
        pm_free_host(g_pm.host_out);
        pm_alloc(g_pm.points, cap);
        pm_alloc(g_pm.pixel_of, cap);
        pm_alloc(g_pm.out, cap);
        pm_alloc_host(g_pm.host_points, cap);
        pm_alloc_host(g_pm.host_out, cap);
        g_pm.point_capacity = cap;
    }
    if (pixels > g_pm.pixel_capacity) {
        pm_free(g_pm.winner);
        pm_free(g_pm.image);
        pm_free(g_pm.high);
        pm_free(g_pm.sums);
        pm_free(g_pm.counts);
        pm_alloc(g_pm.winner, pixels);
        pm_alloc(g_pm.image, pixels);
        pm_alloc(g_pm.high, pixels);
        pm_alloc(g_pm.sums, pixels);
        pm_alloc(g_pm.counts, pixels);
        g_pm.pixel_capacity = pixels;
    }
    if (params > g_pm.params_capacity) {
        pm_free(g_pm.params);
        pm_alloc(g_pm.params, params);
        g_pm.params_capacity = params;
    }
}

uint32_t blocks(size_t n) { return uint32_t((n + THREADS - 1) / THREADS); }

bool normalize_impl(void *stream, const Point *points, uint32_t n, const uint32_t *params,
                    uint32_t params_len, float *out) {
    if (params_len < P_HEADER || params[P_N] != n) {
        return false;
    }
    const uint32_t width = params[P_WIDTH];
    const uint32_t height = params[P_HEIGHT];
    const size_t pixels = size_t(width) * height;
    if (n == 0) {
        return true;
    }
    rm::CudaStream *stream_ = reinterpret_cast<rm::CudaStream *>(stream);
    stream_->context().get()->use();
    cudaStream_t s = stream_->handle();

    std::lock_guard<std::mutex> lock(g_pm_mutex);
    ensure(n, pixels, params_len);
    std::memcpy(g_pm.host_points, points, size_t(n) * sizeof(Point));
    PM_CHECK(cudaMemcpyAsync(g_pm.points, g_pm.host_points, size_t(n) * sizeof(Point),
                             cudaMemcpyHostToDevice, s));
    PM_CHECK(cudaMemcpyAsync(g_pm.params, params, size_t(params_len) * sizeof(uint32_t),
                             cudaMemcpyHostToDevice, s));

    const uint32_t *p = g_pm.params;
    k_clear<<<blocks(pixels), THREADS, 0, s>>>(p, g_pm.winner, g_pm.image, uint32_t(pixels));
    k_project<<<blocks(n), THREADS, 0, s>>>(p, g_pm.points, g_pm.pixel_of, g_pm.winner, n);
    k_scatter<<<blocks(n), THREADS, 0, s>>>(p, g_pm.points, g_pm.pixel_of, g_pm.winner,
                                            g_pm.image, n);
    if (params[P_HP_LEN] > 0 && params[P_LP_LEN] > 0) {
        k_fir_vertical<<<blocks(pixels), THREADS, 0, s>>>(p, g_pm.image, g_pm.high,
                                                          uint32_t(pixels));
        k_fir_horizontal<<<blocks(pixels), THREADS, 0, s>>>(p, g_pm.high, g_pm.image,
                                                            uint32_t(pixels));
    }
    k_box_rows<<<height, 64, (width <= SHARED_ROW ? width : 0) * sizeof(float), s>>>(p, g_pm.image, g_pm.sums, g_pm.counts);
    k_box_columns<<<blocks(width), THREADS, 0, s>>>(p, g_pm.sums, g_pm.counts, g_pm.image);
    k_gather<<<blocks(n), THREADS, 0, s>>>(g_pm.pixel_of, g_pm.image, g_pm.out, n);
    PM_CHECK(cudaGetLastError());
    PM_CHECK(cudaMemcpyAsync(g_pm.host_out, g_pm.out, size_t(n) * sizeof(float),
                             cudaMemcpyDeviceToHost, s));
    PM_CHECK(pelorus_wait_stream(s));
    std::memcpy(out, g_pm.host_out, size_t(n) * sizeof(float));
    return true;
}

// ---------------------------------------------------------------------------
// Brightness normalization of the full scan for photometric registration. Each
// point falls into a cell of a coarse sphere, and every cell sums the scaled
// intensities of its points with atomic adds. The order of those additions
// varies, so the sums and with them the intensities match the CPU within the
// rounding of a float sum, while every other operation follows the CPU in
// order and rounding.

constexpr uint32_t SN_COLS = 90;
constexpr uint32_t SN_ROWS = 45;
constexpr uint32_t SN_CELLS = SN_COLS * SN_ROWS;

constexpr uint32_t SN_PREPROCESSED = 2;

// The cell of normalization_bin in pelorus_localmap/src/intensity.rs.
__device__ uint32_t sn_cell(const Point &p) {
    const float tau = __uint_as_float(0x40c90fdbu);
    const float pi = __uint_as_float(0x40490fdbu);
    const float az = __fdiv_rn(pm_atan2f(p.y, p.x), tau) + 0.5f;
    const float radius = sqrtf(p.x * p.x + p.y * p.y);
    const float el = __fdiv_rn(pm_atan2f(p.z, radius), pi) + 0.5f;
    const uint32_t col = pm_to_index(az * float(SN_COLS)) % SN_COLS;
    const uint32_t row = min(pm_to_index(el * float(SN_ROWS)), SN_ROWS - 1);
    return row * SN_COLS + col;
}

__device__ __forceinline__ bool sn_usable(float value) {
    return isfinite(value) && value > 0.0f;
}

__global__ void k_sn_preprocessed(Point *points, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        points[i].i = __fdiv_rn(points[i].i, 255.0f);
    }
}

// Clear the bounds of the raw intensities and the sums of the cells.
__global__ void k_sn_clear(uint32_t *bounds, float *sums, uint32_t *counts) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        bounds[0] = 0x7f800000u;
        bounds[1] = 0u;
    }
    if (i < SN_CELLS) {
        sums[i] = 0.0f;
        counts[i] = 0;
    }
}

// The cell of each point, the sum and count of each cell, and the bounds of
// the usable raw intensities. Positive floats order like their bits.
__global__ void k_sn_cells(const Point *points, uint32_t n, float scale, uint16_t *cells,
                           float *sums, uint32_t *counts, uint32_t *bounds) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t low = 0x7f800000u;
    uint32_t high = 0u;
    if (i < n) {
        const Point p = points[i];
        const uint32_t cell = sn_cell(p);
        cells[i] = uint16_t(cell);
        const float value = p.i * scale;
        if (sn_usable(value)) {
            atomicAdd(&sums[cell], value);
            atomicAdd(&counts[cell], 1u);
        }
        if (sn_usable(p.i)) {
            low = high = __float_as_uint(p.i);
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        low = min(low, pelorus_shfl_xor(low, offset));
        high = max(high, pelorus_shfl_xor(high, offset));
    }
    if ((threadIdx.x & 31) == 0) {
        if (low != 0x7f800000u) {
            atomicMin(&bounds[0], low);
        }
        if (high != 0u) {
            atomicMax(&bounds[1], high);
        }
    }
}

// The mean of each cell over its neighbourhood, in the CPU order.
__global__ void k_sn_means(const float *sums, const uint32_t *counts, float *means) {
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= SN_CELLS) {
        return;
    }
    const uint32_t row = cell / SN_COLS;
    const uint32_t col = cell % SN_COLS;
    const uint32_t first = row > 0 ? row - 1 : 0;
    const uint32_t last = row + 1 < SN_ROWS ? row + 1 : SN_ROWS - 1;
    const uint32_t xs[3] = {(col + SN_COLS - 1) % SN_COLS, col, (col + 1) % SN_COLS};
    float sum = 0.0f;
    uint32_t count = 0;
    for (uint32_t y = first; y <= last; ++y) {
        for (uint32_t x : xs) {
            const uint32_t c = y * SN_COLS + x;
            sum += sums[c];
            count += counts[c];
        }
    }
    means[cell] = __fdiv_rn(sum, __uint2float_rn(count + 1));
}

__global__ void k_sn_apply(Point *points, uint32_t n, float scale, const uint16_t *cells,
                           const float *means, const uint32_t *bounds) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float nan = __uint_as_float(0x7fc00000u);
    // Some point layouts supply a constant placeholder for missing intensity.
    if (__uint_as_float(bounds[1]) - __uint_as_float(bounds[0]) < 1e-4f) {
        points[i].i = nan;
        return;
    }
    const float value = points[i].i * scale;
    float intensity = nan;
    if (sn_usable(value)) {
        intensity = fminf(__fdiv_rn(__fdiv_rn(140.0f, 255.0f) * value,
                                    means[cells[i]] + __fdiv_rn(1.0f, 255.0f)),
                          1.0f);
    }
    points[i].i = intensity;
}

struct ScanScratch {
    uint16_t *cells = nullptr;
    size_t capacity = 0;
    uint32_t *bounds = nullptr;
    uint32_t *counts = nullptr;
    float *sums = nullptr;
    float *means = nullptr;
};

ScanScratch g_sn;
std::mutex g_sn_mutex;

void scan_normalize(cudaStream_t s, Point *points, uint32_t n, ScanNormalization normalization) {
    if (n == 0) {
        return;
    }
    if (normalization.mode == SN_PREPROCESSED) {
        k_sn_preprocessed<<<blocks(n), THREADS, 0, s>>>(points, n);
        PM_CHECK(cudaGetLastError());
        return;
    }
    std::lock_guard<std::mutex> lock(g_sn_mutex);
    if (g_sn.bounds == nullptr) {
        pm_alloc(g_sn.bounds, 2);
        pm_alloc(g_sn.counts, SN_CELLS);
        pm_alloc(g_sn.sums, SN_CELLS);
        pm_alloc(g_sn.means, SN_CELLS);
    }
    if (n > g_sn.capacity) {
        const size_t cap = std::max<size_t>(n + n / 2, 1024);
        pm_free(g_sn.cells);
        pm_alloc(g_sn.cells, cap);
        g_sn.capacity = cap;
    }
    const float scale = normalization.scale;
    k_sn_clear<<<blocks(SN_CELLS), THREADS, 0, s>>>(g_sn.bounds, g_sn.sums, g_sn.counts);
    k_sn_cells<<<blocks(n), THREADS, 0, s>>>(points, n, scale, g_sn.cells, g_sn.sums,
                                             g_sn.counts, g_sn.bounds);
    k_sn_means<<<blocks(SN_CELLS), THREADS, 0, s>>>(g_sn.sums, g_sn.counts, g_sn.means);
    k_sn_apply<<<blocks(n), THREADS, 0, s>>>(points, n, scale, g_sn.cells, g_sn.means,
                                             g_sn.bounds);
    PM_CHECK(cudaGetLastError());
}

} // namespace

extern "C" bool PELORUS_GPU_FN(photometric_normalize)(void *stream, const Point *points, uint32_t n_points,
                                      const uint32_t *params, uint32_t params_len,
                                      float *intensities_out) {
    try {
        return normalize_impl(stream, points, n_points, params, params_len, intensities_out);
    } catch (const std::exception &e) {
        std::cerr << "Caught exception: " << e.what() << std::endl;
        std::exit(1);
    } catch (...) {
        std::cerr << "Caught unknown exception." << std::endl;
        std::exit(1);
    }
}

void scan_normalize_impl(cudaStream_t stream, Point *points, uint32_t n,
                         ScanNormalization normalization) {
    scan_normalize(stream, points, n, normalization);
}
