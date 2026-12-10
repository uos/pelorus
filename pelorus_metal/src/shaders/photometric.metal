// Brightness normalization of the raw scan intensity image, the device
// version of pelorus_sync/src/photometric.rs, and the one of the full scan for
// photometric registration, the device version of normalize_scan_intensity in
// pelorus_localmap/src/intensity.rs, in the sn_* kernels. The host compiles
// this file on its own in the safe math mode.
//
// The projection, the scan line filters and the normalization of a pixel
// match the CPU bit for bit. Their float operations follow the CPU reference
// in order, the pragma keeps the compiler from contracting them into fused
// multiply-add, division and square root use integer arithmetic for correct
// rounding, and the arc tangent is the libm (musl) algorithm. The box sums
// add in a different order, see pm_box_rows, so normalized intensities differ
// from the CPU by a few units in the last place. The cell sums of the scan
// add in any order as well.
#include <metal_stdlib>
#include <metal_atomic>
using namespace metal;
#pragma METAL fp contract(off)

struct PmPoint {
    float x, y, z, i, t;
};

// Word indices of the parameter block header, see
// pelorus_sync::photometric::device_params.
constant uint P_ORGANIZED = 0;
constant uint P_WIDTH = 1;
constant uint P_HEIGHT = 2;
constant uint P_FOV_UP = 3;
constant uint P_FOV_DOWN = 4;
constant uint P_FOV_RANGE = 5;
constant uint P_WIDTH_F = 6;
constant uint P_HEIGHT_F = 7;
constant uint P_SCALE = 8;
constant uint P_RX = 9;
constant uint P_RY = 10;
constant uint P_HP_LEN = 11;
constant uint P_LP_LEN = 12;
constant uint P_MASK_COUNT = 13;
constant uint P_OFF_START = 15;
constant uint P_HP_START = 16;
constant uint P_LP_START = 17;
constant uint P_MASK_START = 18;

inline float pm_bits(uint u) { return as_type<float>(u); }

inline float pf(device const uint *p, uint i) { return as_type<float>(p[i]); }

inline float pm_nan() { return as_type<float>(0x7fc00000u); }

inline bool pm_is_nan(float v) { return (as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u; }

inline bool pm_is_finite(float v) {
    return (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u;
}

inline int pm_msb(uint v) { return 31 - int(clz(v)); }

// Correctly rounded a / b, round to nearest even.
float pm_div(float a, float b) {
    uint ua = as_type<uint>(a);
    uint ub = as_type<uint>(b);
    uint sign = (ua ^ ub) & 0x80000000u;
    uint ea = (ua >> 23) & 0xffu;
    uint eb = (ub >> 23) & 0xffu;
    uint ma = ua & 0x7fffffu;
    uint mb = ub & 0x7fffffu;
    if (ea == 255u) {
        if (ma != 0u || eb == 255u) {
            return pm_nan();
        }
        return pm_bits(sign | 0x7f800000u);
    }
    if (eb == 255u) {
        if (mb != 0u) {
            return pm_nan();
        }
        return pm_bits(sign);
    }
    bool a_zero = ea == 0u && ma == 0u;
    bool b_zero = eb == 0u && mb == 0u;
    if (a_zero) {
        return b_zero ? pm_nan() : pm_bits(sign);
    }
    if (b_zero) {
        return pm_bits(sign | 0x7f800000u);
    }
    int exp_a = int(ea);
    int exp_b = int(eb);
    if (ea == 0u) {
        int shift = 23 - pm_msb(ma);
        ma <<= uint(shift);
        exp_a = 1 - shift;
    } else {
        ma |= 0x800000u;
    }
    if (eb == 0u) {
        int shift = 23 - pm_msb(mb);
        mb <<= uint(shift);
        exp_b = 1 - shift;
    } else {
        mb |= 0x800000u;
    }
    int e = exp_a - exp_b + 127;
    if (ma < mb) {
        ma <<= 1u;
        e -= 1;
    }
    // 26 quotient bits: 24 of the significand, a guard bit and one more. The
    // hardware quotient estimates them and the exact 64-bit remainder
    // corrects the estimate.
    ulong numerator = ulong(ma) << 25;
    uint q = uint(float(ma) / float(mb) * 33554432.0f);
    long rem = long(numerator) - long(ulong(q) * ulong(mb));
    while (rem < 0) {
        q -= 1u;
        rem += long(mb);
    }
    while (rem >= long(mb)) {
        q += 1u;
        rem -= long(mb);
    }
    bool sticky = rem != 0;
    if (e <= 0) {
        int s = 1 - e;
        if (s >= 32) {
            sticky = sticky || q != 0u;
            q = 0u;
        } else {
            sticky = sticky || (q & ((1u << uint(s)) - 1u)) != 0u;
            q >>= uint(s);
        }
        e = 0;
    }
    uint mant = q >> 2u;
    bool guard = ((q >> 1u) & 1u) != 0u;
    bool rest = (q & 1u) != 0u || sticky;
    if (guard && (rest || (mant & 1u) != 0u)) {
        mant += 1u;
    }
    uint bits;
    if (e == 0) {
        bits = mant;
    } else {
        if (e >= 255) {
            return pm_bits(sign | 0x7f800000u);
        }
        bits = (uint(e - 1) << 23) + mant;
        if (bits >= 0x7f800000u) {
            bits = 0x7f800000u;
        }
    }
    return pm_bits(sign | bits);
}

// Correctly rounded square root, bit by bit as FreeBSD's e_sqrtf.c.
float pm_sqrt(float x) {
    int ix = as_type<int>(x);
    if ((ix & 0x7f800000) == 0x7f800000) {
        return ix == 0x7f800000 ? x : pm_nan();
    }
    if (ix <= 0) {
        if ((ix & 0x7fffffff) == 0) {
            return x;
        }
        return pm_nan();
    }
    int m = ix >> 23;
    if (m == 0) {
        int i = 0;
        while ((ix & 0x00800000) == 0) {
            ix <<= 1;
            i += 1;
        }
        m -= i - 1;
    }
    m -= 127;
    ix = (ix & 0x007fffff) | 0x00800000;
    if ((m & 1) != 0) {
        ix += ix;
    }
    m >>= 1;
    ix += ix;
    int q = 0;
    int s = 0;
    int r = 0x01000000;
    while (r != 0) {
        int t = s + r;
        if (t <= ix) {
            s = t + r;
            ix -= t;
            q += r;
        }
        ix += ix;
        r >>= 1;
    }
    if (ix != 0) {
        q += q & 1;
    }
    ix = (q >> 1) + 0x3f000000;
    ix += m << 23;
    return as_type<float>(ix);
}

// The tables of musl atanf, as bits. In the constant address space they stay
// out of the per-thread stack, which indexing a local array would need.
constant uint PM_ATANHI[4] = {0x3eed6338u, 0x3f490fdau, 0x3f7b985eu, 0x3fc90fdau};
constant uint PM_ATANLO[4] = {0x31ac3769u, 0x33222168u, 0x33140fb4u, 0x33a22168u};

// musl atanf.
float pm_atanf(float x) {
    const float at0 = pm_bits(0x3eaaaaa9u);
    const float at1 = pm_bits(0xbe4cca98u);
    const float at2 = pm_bits(0x3e11f50du);
    const float at3 = pm_bits(0xbdda1247u);
    const float at4 = pm_bits(0x3d7cac25u);

    uint ix = as_type<uint>(x);
    bool negative = (ix >> 31) != 0u;
    ix &= 0x7fffffffu;
    if (ix >= 0x4c800000u) {
        if (ix > 0x7f800000u) {
            return x;
        }
        return negative ? -pm_bits(PM_ATANHI[3]) : pm_bits(PM_ATANHI[3]);
    }
    int id;
    if (ix < 0x3ee00000u) {
        if (ix < 0x39800000u) {
            return x;
        }
        id = -1;
    } else {
        x = fabs(x);
        if (ix < 0x3f980000u) {
            if (ix < 0x3f300000u) {
                x = pm_div(2.0f * x - 1.0f, 2.0f + x);
                id = 0;
            } else {
                x = pm_div(x - 1.0f, x + 1.0f);
                id = 1;
            }
        } else if (ix < 0x401c0000u) {
            x = pm_div(x - 1.5f, 1.0f + 1.5f * x);
            id = 2;
        } else {
            x = pm_div(-1.0f, x);
            id = 3;
        }
    }
    float z = x * x;
    float w = z * z;
    float s1 = z * (at0 + w * (at2 + w * at4));
    float s2 = w * (at1 + w * at3);
    if (id < 0) {
        return x - x * (s1 + s2);
    }
    float r = pm_bits(PM_ATANHI[id]) - ((x * (s1 + s2) - pm_bits(PM_ATANLO[id])) - x);
    return negative ? -r : r;
}

// musl atan2f.
float pm_atan2f(float y, float x) {
    const float pi = pm_bits(0x40490fdbu);
    const float pi_lo = pm_bits(0xb3bbbd2eu);
    const float pi_2 = pm_bits(0x3fc90fdbu);
    const float pi_4 = pm_bits(0x3f490fdbu);
    const float pi3_4 = pm_bits(0x4016cbe4u);

    if (pm_is_nan(x) || pm_is_nan(y)) {
        return pm_nan();
    }
    uint ix = as_type<uint>(x);
    uint iy = as_type<uint>(y);
    if (ix == 0x3f800000u) {
        return pm_atanf(y);
    }
    uint m = ((iy >> 31) & 1u) | ((ix >> 30) & 2u);
    ix &= 0x7fffffffu;
    iy &= 0x7fffffffu;
    if (iy == 0u) {
        if (m < 2u) {
            return y;
        }
        return m == 2u ? pi : -pi;
    }
    if (ix == 0u) {
        return (m & 1u) != 0u ? -pi_2 : pi_2;
    }
    if (ix == 0x7f800000u) {
        if (iy == 0x7f800000u) {
            if (m == 0u) return pi_4;
            if (m == 1u) return -pi_4;
            if (m == 2u) return pi3_4;
            return -pi3_4;
        }
        if (m == 0u) return 0.0f;
        if (m == 1u) return -0.0f;
        if (m == 2u) return pi;
        return -pi;
    }
    if (ix + (26u << 23) < iy || iy == 0x7f800000u) {
        return (m & 1u) != 0u ? -pi_2 : pi_2;
    }
    float z;
    if ((m & 2u) != 0u && iy + (26u << 23) < ix) {
        z = 0.0f;
    } else {
        z = pm_atanf(fabs(pm_div(y, x)));
    }
    if (m == 0u) return z;
    if (m == 1u) return -z;
    if (m == 2u) return pi - (z - pi_lo);
    return (z - pi_lo) - pi;
}

uint pm_reflect(int index, uint size, bool repeat_edge) {
    if (size == 1u) {
        return 0u;
    }
    int period = repeat_edge ? int(2u * size) : int(2u * size - 2u);
    int i = index >= 0 ? index % period : period - 1 - (-index - 1) % period;
    if (i < int(size)) {
        return uint(i);
    }
    return repeat_edge ? uint(int(2u * size) - i - 1) : uint(int(2u * size) - i - 2);
}

// Rust's saturating float to unsigned conversion, capped at u32.
uint pm_to_index(float v) {
    if (!(v > 0.0f)) {
        return 0u;
    }
    if (v >= 4294967296.0f) {
        return 0xffffffffu;
    }
    return uint(v);
}

bool pm_masked(device const uint *p, uint col, uint row) {
    uint count = p[P_MASK_COUNT];
    uint start = p[P_MASK_START];
    for (uint i = 0u; i < count; ++i) {
        uint m = start + 4u * i;
        if (col >= p[m] && col < p[m + 1u] && row >= p[m + 2u] && row < p[m + 3u]) {
            return true;
        }
    }
    return false;
}

inline float pm_valid(float v) { return v > 0.0f ? 1.0f : 0.0f; }

kernel void pm_clear(device atomic_int *winner [[buffer(2)]],
                     device float *image [[buffer(3)]],
                     constant uint &n [[buffer(9)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    atomic_store_explicit(&winner[i], -1, memory_order_relaxed);
    image[i] = 0.0f;
}

kernel void pm_project(device const PmPoint *points [[buffer(0)]],
                       device int *pixel_of [[buffer(1)]],
                       device atomic_int *winner [[buffer(2)]],
                       device const uint *p [[buffer(8)]],
                       constant uint &n [[buffer(9)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    uint width = p[P_WIDTH];
    uint height = p[P_HEIGHT];
    int pixel = -1;
    if (p[P_ORGANIZED] != 0u) {
        uint row = i / width;
        uint col = (i % width + p[p[P_OFF_START] + row]) % width;
        pixel = int(row * width + col);
    } else {
        PmPoint pt = points[i];
        float r2 = pt.x * pt.x + pt.y * pt.y;
        float horizontal = pm_sqrt(r2);
        float elevation = pm_atan2f(pt.z, horizontal) * pm_bits(0x42652ee1u);
        float azimuth = pm_atan2f(pt.y, pt.x);
        float fov_up = pf(p, P_FOV_UP);
        float row_f = pm_div(fov_up - elevation, pf(p, P_FOV_RANGE)) * pf(p, P_HEIGHT_F);
        float col_f =
            pm_div(azimuth + pm_bits(0x40490fdbu), pm_bits(0x40c90fdbu)) * pf(p, P_WIDTH_F);
        uint row = pm_to_index(row_f);
        uint col = pm_to_index(col_f) % width;
        if (pm_is_finite(elevation) && pm_is_finite(azimuth) && elevation <= fov_up &&
            elevation >= pf(p, P_FOV_DOWN) && row < height) {
            pixel = int(row * width + col);
        }
    }
    pixel_of[i] = pixel;
    if (pixel >= 0) {
        atomic_fetch_max_explicit(&winner[pixel], int(i), memory_order_relaxed);
    }
}

// The last point of a pixel in scan order writes it, as on the CPU.
kernel void pm_scatter(device const PmPoint *points [[buffer(0)]],
                       device const int *pixel_of [[buffer(1)]],
                       device atomic_int *winner [[buffer(2)]],
                       device float *image [[buffer(3)]],
                       device const uint *p [[buffer(8)]],
                       constant uint &n [[buffer(9)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    int pixel = pixel_of[i];
    if (pixel < 0 || atomic_load_explicit(&winner[pixel], memory_order_relaxed) != int(i)) {
        return;
    }
    uint width = p[P_WIDTH];
    if (p[P_ORGANIZED] == 0u && pm_masked(p, uint(pixel) % width, uint(pixel) / width)) {
        return;
    }
    float value = points[i].i * 255.0f * pf(p, P_SCALE);
    image[pixel] = pm_is_finite(value) ? (value > 0.0f ? value : 0.0f) : 0.0f;
}

kernel void pm_fir_vertical(device const float *image [[buffer(3)]],
                            device float *high [[buffer(4)]],
                            device const uint *p [[buffer(8)]],
                            constant uint &n [[buffer(9)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    uint width = p[P_WIDTH];
    uint height = p[P_HEIGHT];
    uint x = i % width;
    int y = int(i / width);
    uint len = p[P_HP_LEN];
    uint start = p[P_HP_START];
    int radius = int(len / 2u);
    float value = 0.0f;
    for (uint k = 0u; k < len; ++k) {
        uint v = pm_reflect(y + int(k) - radius, height, false);
        value += pf(p, start + k) * image[v * width + x];
    }
    high[i] = value;
}

kernel void pm_fir_horizontal(device float *image [[buffer(3)]],
                              device const float *high [[buffer(4)]],
                              device const uint *p [[buffer(8)]],
                              constant uint &n [[buffer(9)]],
                              uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    uint width = p[P_WIDTH];
    int x = int(i % width);
    uint row = i - uint(x);
    uint len = p[P_LP_LEN];
    uint start = p[P_LP_START];
    int radius = int(len / 2u);
    float line = 0.0f;
    for (uint k = 0u; k < len; ++k) {
        uint u = pm_reflect(x + int(k) - radius, width, false);
        line += pf(p, start + k) * high[row + u];
    }
    float value = image[i] - line;
    image[i] = value > 0.0f ? value : 0.0f;
}

// Box sums along the row of each pixel. The CPU runs a sliding sum along the
// row, which is a chain of dependent additions as long as the row. Apple GPUs
// run such chains far slower than the CPU, so every pixel sums its window on
// its own, which rounds differently by a few units in the last place.
kernel void pm_box_rows(device const float *image [[buffer(3)]],
                        device float *sums [[buffer(5)]],
                        device float *counts [[buffer(6)]],
                        device const uint *p [[buffer(8)]],
                        constant uint &n [[buffer(9)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    uint width = p[P_WIDTH];
    int x = int(i % width);
    uint row = i - uint(x);
    int rx = int(p[P_RX]);
    float sum = 0.0f;
    float count = 0.0f;
    for (int dx = -rx; dx <= rx; ++dx) {
        float v = image[row + pm_reflect(x + dx, width, true)];
        sum += v;
        count += pm_valid(v);
    }
    sums[i] = sum;
    counts[i] = count;
}

// Box sums along the column of each pixel and the normalization.
kernel void pm_box_columns(device float *image [[buffer(3)]],
                           device const float *sums [[buffer(5)]],
                           device const float *counts [[buffer(6)]],
                           device const uint *p [[buffer(8)]],
                           constant uint &n [[buffer(9)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    uint width = p[P_WIDTH];
    uint height = p[P_HEIGHT];
    uint x = i % width;
    int y = int(i / width);
    int ry = int(p[P_RY]);
    float sum = 0.0f;
    float count = 0.0f;
    for (int dy = -ry; dy <= ry; ++dy) {
        uint v = pm_reflect(y + dy, height, true) * width + x;
        sum += sums[v];
        count += counts[v];
    }
    float value = pm_div(140.0f * image[i], pm_div(sum, count + 1.0f) + 1.0f);
    if (value < 0.0f) {
        value = 0.0f;
    }
    if (value > 255.0f) {
        value = 255.0f;
    }
    value = pm_div(value, 255.0f);
    if (p[P_ORGANIZED] != 0u && pm_masked(p, x, uint(y))) {
        value = -1.0f;
    }
    image[i] = value;
}

kernel void pm_gather(device const int *pixel_of [[buffer(1)]],
                      device const float *image [[buffer(3)]],
                      device float *out [[buffer(7)]],
                      constant uint &n [[buffer(9)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    int pixel = pixel_of[i];
    out[i] = pixel < 0 ? -1.0f : image[pixel];
}

// ---------------------------------------------------------------------------
// Brightness normalization of the full scan for photometric registration. Each
// point falls into a cell of a coarse sphere, and every cell sums the scaled
// intensities of its points with atomic additions. The order of those
// additions varies, so the sums and with them the intensities match the CPU
// within the rounding of a float sum, while every other operation follows the
// CPU in order and rounding.

constant uint SN_COLS = 90u;
constant uint SN_ROWS = 45u;
constant uint SN_CELL_COUNT = SN_COLS * SN_ROWS;
constant uint SN_NO_LOW = 0x7f800000u;

// Must match `NormalizeParams` in intensity.rs.
struct SnParams {
    uint n;
    float scale;
};

// The cell of normalization_bin in pelorus_localmap/src/intensity.rs.
uint sn_cell(PmPoint p) {
    const float tau = pm_bits(0x40c90fdbu);
    const float pi = pm_bits(0x40490fdbu);
    float az = pm_div(pm_atan2f(p.y, p.x), tau) + 0.5f;
    float r2 = p.x * p.x + p.y * p.y;
    float el = pm_div(pm_atan2f(p.z, pm_sqrt(r2)), pi) + 0.5f;
    uint col = pm_to_index(az * float(SN_COLS)) % SN_COLS;
    uint row = min(pm_to_index(el * float(SN_ROWS)), SN_ROWS - 1u);
    return row * SN_COLS + col;
}

inline bool sn_usable(float value) { return pm_is_finite(value) && value > 0.0f; }

kernel void sn_preprocessed(device PmPoint *scan [[buffer(0)]],
                            constant SnParams &params [[buffer(7)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= params.n) return;
    scan[i].i = pm_div(scan[i].i, 255.0f);
}

// The sums and counts of the cells and the bounds of the raw intensities.
kernel void sn_clear(device atomic_uint *counts [[buffer(4)]],
                     device atomic_float *sums [[buffer(6)]],
                     device atomic_uint *bounds [[buffer(8)]],
                     uint i [[thread_position_in_grid]]) {
    if (i == 0u) {
        atomic_store_explicit(&bounds[0], SN_NO_LOW, memory_order_relaxed);
        atomic_store_explicit(&bounds[1], 0u, memory_order_relaxed);
    }
    if (i < SN_CELL_COUNT) {
        atomic_store_explicit(&counts[i], 0u, memory_order_relaxed);
        atomic_store_explicit(&sums[i], 0.0f, memory_order_relaxed);
    }
}

// The cell of each point, the sum and count of each cell, and the bounds of
// the usable raw intensities. Positive floats order like their bits.
kernel void sn_cells(device const PmPoint *scan [[buffer(0)]],
                     device uint *cells [[buffer(1)]],
                     device atomic_uint *counts [[buffer(4)]],
                     device atomic_float *sums [[buffer(6)]],
                     constant SnParams &params [[buffer(7)]],
                     device atomic_uint *bounds [[buffer(8)]],
                     uint i [[thread_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    if (i >= params.n) return;
    PmPoint p = scan[i];
    uint cell = sn_cell(p);
    cells[i] = cell;
    float value = p.i * params.scale;
    if (sn_usable(value)) {
        atomic_fetch_add_explicit(&sums[cell], value, memory_order_relaxed);
        atomic_fetch_add_explicit(&counts[cell], 1u, memory_order_relaxed);
    }
    bool usable = sn_usable(p.i);
    uint low = simd_min(usable ? as_type<uint>(p.i) : SN_NO_LOW);
    uint high = simd_max(usable ? as_type<uint>(p.i) : 0u);
    if (lane == simd_broadcast_first(lane)) {
        if (low != SN_NO_LOW) {
            atomic_fetch_min_explicit(&bounds[0], low, memory_order_relaxed);
        }
        if (high != 0u) {
            atomic_fetch_max_explicit(&bounds[1], high, memory_order_relaxed);
        }
    }
}

// The mean of each cell over its neighbourhood, in the CPU order.
kernel void sn_means(device const uint *counts [[buffer(4)]],
                     device const float *sums [[buffer(6)]],
                     device float *means [[buffer(9)]],
                     uint cell [[thread_position_in_grid]]) {
    if (cell >= SN_CELL_COUNT) return;
    uint row = cell / SN_COLS;
    uint col = cell % SN_COLS;
    uint first = row > 0u ? row - 1u : 0u;
    uint last = min(row + 1u, SN_ROWS - 1u);
    uint xs[3] = {(col + SN_COLS - 1u) % SN_COLS, col, (col + 1u) % SN_COLS};
    float sum = 0.0f;
    uint count = 0u;
    for (uint y = first; y <= last; ++y) {
        for (uint k = 0u; k < 3u; ++k) {
            uint c = y * SN_COLS + xs[k];
            sum = sum + sums[c];
            count += counts[c];
        }
    }
    means[cell] = pm_div(sum, float(count + 1u));
}

kernel void sn_apply(device PmPoint *scan [[buffer(0)]],
                     device const uint *cells [[buffer(1)]],
                     constant SnParams &params [[buffer(7)]],
                     device const uint *bounds [[buffer(8)]],
                     device const float *means [[buffer(9)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= params.n) return;
    // Some point layouts supply a constant placeholder for missing intensity.
    float spread = pm_bits(bounds[1]) - pm_bits(bounds[0]);
    if (spread < pm_bits(0x38d1b717u)) {
        scan[i].i = pm_nan();
        return;
    }
    float value = scan[i].i * params.scale;
    float intensity = pm_nan();
    if (sn_usable(value)) {
        float numerator = pm_div(140.0f, 255.0f) * value;
        float denominator = means[cells[i]] + pm_div(1.0f, 255.0f);
        float ratio = pm_div(numerator, denominator);
        // f32::min, which takes 1 for NaN.
        intensity = ratio <= 1.0f ? ratio : 1.0f;
    }
    scan[i].i = intensity;
}
