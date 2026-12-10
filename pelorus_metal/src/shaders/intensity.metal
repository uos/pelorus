// Intensity images of the image-level cells of the multiresolution map,
// following the CPU reference in pelorus_localmap/src/intensity.rs operation by
// operation. Metal has no 64-bit floats, so every image works in coordinates
// local to the centre of its voxel, where magnitudes stay below a voxel
// diagonal, and the running point sums are float-float pairs with error-free
// transformations. Poses and scan points enter as float-float pairs too, so
// the device transforms and groups the scan as the host does in double
// precision. The host prepends the common and multiresolution sources and
// defines IM_SIDE, the largest image side.
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

#define IM_PIXELS (IM_SIDE * IM_SIDE)
// Threads of the threadgroups that sum the points and update the pixels of
// one image.
#define IM_SUM_TG 32
#define IM_TG 64
// The pixel flags of an image live in threadgroup memory when they fit.
#define IM_LOCAL_FLAGS (IM_PIXELS * 4 <= 16384)
#define IM_PER_THREAD ((IM_PIXELS + IM_TG - 1) / IM_TG)
// Points whose pixels the threadgroup of an image holds at once.
#define IM_CHUNK 256
#define IM_NONE 0xffffffffu
// Bits of the pixel flags beside the source pixel of a reprojection.
#define IM_CHANGED (1u << 30)
#define IM_DILATED (1u << 29)
#define IM_SOURCE (IM_DILATED - 1u)

// Must match `HEADER_BYTES` and `Header` in pelorus_metal/src/intensity.rs.
struct IMHeader {
    // Point sums relative to the voxel centre as float-float pairs.
    float sum[3];
    float sum_lo[3];
    // Upper triangle xx, xy, xz, yy, yz, zz.
    float outer[6];
    float outer_lo[6];
    // Rows are the plane axes. The last row is the normal.
    float rotation[9];
    // Image origin, pixel (0, 0), relative to the voxel centre.
    float origin[3];
    float previous_rotation[9];
    float previous_origin[3];
    float centroid[3];
    float centroid_lo[3];
    // xx, xy, yy of the structure tensor as float-float pairs.
    float structure[3];
    float structure_lo[3];
    uint count;
    uint observed;
    uint width;
    uint height;
};
static_assert(sizeof(IMHeader) == 232, "IMHeader layout");

// Must match `Params` in pelorus_metal/src/intensity.rs.
struct IMParams {
    uint n;
    // Slots of the hash table of the image-level cells.
    uint cell_cap;
    uint max_images;
    // Slots of the image hash table.
    uint image_cap;
    float pixel_size;
    float resolution;
    float cos_tolerance;
    // Slots of the downsampling table.
    uint down_cap;
    // Image voxel edge, its inverse and the downsampling voxel edge of the
    // selection as float-float pairs.
    float2 resolution_ff;
    float2 inverse_ff;
    float2 step_ff;
    float2 _pad2;
};

// Must match `Pose` in pelorus_metal/src/intensity.rs. Rotation rows and
// translation of a pose in double precision, split into float pairs.
struct IMPose {
    float r_hi[9];
    float r_lo[9];
    float t_hi[3];
    float t_lo[3];
};

// Must match `Group` in pelorus_metal/src/intensity.rs.
struct IMGroup {
    int key[3];
    uint begin;
    // Whether the map holds the cell, and the slot of its image or -1.
    int found;
    int slot;
    uint _pad[2];
};

// Must match `Work` in pelorus_metal/src/intensity.rs.
struct IMWork {
    int slot;
    uint begin;
    uint end;
    uint _pad;
};

// Must match the scan points, `PointXYZIT`.
struct IMPoint {
    float x, y, z, intensity, timestamp;
};

// ── Float-float arithmetic ───────────────────────────────────────────────────

// a + b = s + e exactly.
inline float2 im_two_sum(float a, float b) {
    float s = a + b;
    float bb = s - a;
    float e = (a - (s - bb)) + (b - bb);
    return float2(s, e);
}

// a * b = p + e exactly.
inline float2 im_two_prod(float a, float b) {
    float p = a * b;
    return float2(p, fma(a, b, -p));
}

// (hi, lo) += b + c, with c a small correction.
inline void im_accumulate(thread float& hi, thread float& lo, float b, float c) {
    float2 s = im_two_sum(hi, b);
    float t = s.y + (lo + c);
    float2 r = im_two_sum(s.x, t);
    hi = r.x;
    lo = r.y;
}

inline void im_accumulate_product(thread float& hi, thread float& lo, float a, float b) {
    float2 p = im_two_prod(a, b);
    im_accumulate(hi, lo, p.x, p.y);
}

// ── Lookups ──────────────────────────────────────────────────────────────────

inline int im_find_image(device const int4* slot_keys, device const uint* image_table, uint cap,
                         thread const int* key) {
    uint slot = mr_slot(key, cap);
    for (uint probe = 0; probe < cap; probe++) {
        uint entry = image_table[slot];
        if (entry == 0u) return -1;
        int4 k = slot_keys[entry - 1u];
        if (k.w != 0 && k.x == key[0] && k.y == key[1] && k.z == key[2]) return int(entry - 1u);
        slot = (slot + 1u) & (cap - 1u);
    }
    return -1;
}

// Round half away from zero, as f32::round.
inline float im_round(float x) {
    float a = fabs(x);
    float f = floor(a);
    float r = (a - f >= 0.5f) ? f + 1.0f : f;
    return x < 0.0f ? -r : r;
}

// ── Pool bookkeeping ─────────────────────────────────────────────────────────

// Images whose cell the map evicted go.
kernel void im_freed(
    device const MRCell*   cells      [[buffer(0)]],
    device const uint*     cell_table [[buffer(1)]],
    device int4*           slot_keys  [[buffer(2)]],
    device int*            freed      [[buffer(18)]],
    constant IMParams&     p          [[buffer(17)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.max_images) return;
    freed[i] = 0;
    int4 k = slot_keys[i];
    int key[3] = {k.x, k.y, k.z};
    if (k.w != 0 && mr_find_cell(cells, cell_table, p.cell_cap, key) < 0) {
        slot_keys[i].w = 0;
        freed[i] = 1;
    }
}

inline void im_reset(device IMHeader& h) {
    for (int k = 0; k < 3; k++) {
        h.sum[k] = 0; h.sum_lo[k] = 0; h.origin[k] = 0; h.previous_origin[k] = 0;
        h.centroid[k] = 0; h.centroid_lo[k] = 0; h.structure[k] = 0; h.structure_lo[k] = 0;
    }
    for (int k = 0; k < 6; k++) { h.outer[k] = 0; h.outer_lo[k] = 0; }
    for (int k = 0; k < 9; k++) {
        float identity = (k % 4 == 0) ? 1.0f : 0.0f;
        h.rotation[k] = identity;
        h.previous_rotation[k] = identity;
    }
    h.count = 0; h.observed = 0; h.width = 0; h.height = 0;
}

// Evict (op 0) or assign (op 1) image slots. Five ints per update: slot, op,
// key. One thread per pixel of each update, the first one sets the key.
kernel void im_slots(
    device int4*           slot_keys         [[buffer(2)]],
    device IMHeader*       headers           [[buffer(3)]],
    device float*          weights           [[buffer(4)]],
    device float*          intensity_weights [[buffer(5)]],
    device float*          intensity         [[buffer(6)]],
    device float*          smoothed          [[buffer(7)]],
    device const int*      updates           [[buffer(13)]],
    constant IMParams&     p                 [[buffer(17)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    uint i = gid / IM_PIXELS, k = gid % IM_PIXELS;
    int slot = updates[5 * i], op = updates[5 * i + 1];
    if (op == 0) {
        if (k == 0) slot_keys[slot].w = 0;
        return;
    }
    if (k == 0) {
        slot_keys[slot] = int4(updates[5 * i + 2], updates[5 * i + 3], updates[5 * i + 4], 1);
        im_reset(headers[slot]);
    }
    uint at = uint(slot) * IM_PIXELS + k;
    weights[at] = 0;
    intensity_weights[at] = 0;
    intensity[at] = 0;
    smoothed[at] = 0;
}

kernel void im_table_clear(
    device uint*        image_table [[buffer(8)]],
    constant IMParams&  p           [[buffer(17)]],
    uint i [[thread_position_in_grid]])
{
    if (i < p.image_cap) image_table[i] = 0u;
}

kernel void im_table_insert(
    device const int4*   slot_keys   [[buffer(2)]],
    device atomic_uint*  image_table [[buffer(8)]],
    constant IMParams&   p           [[buffer(17)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.max_images || slot_keys[i].w == 0) return;
    int key[3] = {slot_keys[i].x, slot_keys[i].y, slot_keys[i].z};
    uint slot = mr_slot(key, p.image_cap);
    for (;;) {
        uint expected = 0u;
        if (atomic_compare_exchange_weak_explicit(&image_table[slot], &expected, i + 1u,
                                                  memory_order_relaxed, memory_order_relaxed))
            return;
        // A weak exchange may fail spuriously and leave the slot empty.
        if (expected != 0u) slot = (slot + 1u) & (p.image_cap - 1u);
    }
}

// Float-float pairs as (hi, lo) with |lo| at most half an ulp of hi.
inline float2 df_quick(float a, float b) {
    float s = a + b;
    return float2(s, b - (s - a));
}

inline float2 df_add(float2 a, float2 b) {
    float2 s = im_two_sum(a.x, b.x);
    float2 t = im_two_sum(a.y, b.y);
    s.y += t.x;
    s = df_quick(s.x, s.y);
    s.y += t.y;
    return df_quick(s.x, s.y);
}

inline float2 df_mul(float2 a, float2 b) {
    float2 p = im_two_prod(a.x, b.x);
    p.y += a.x * b.y + a.y * b.x;
    return df_quick(p.x, p.y);
}

inline float2 df_div(float2 a, float2 b) {
    float q1 = a.x / b.x;
    float2 r = df_add(a, -df_mul(float2(q1, 0.0f), b));
    float q2 = r.x / b.x;
    r = df_add(r, -df_mul(float2(q2, 0.0f), b));
    float q3 = r.x / b.x;
    return df_add(df_quick(q1, q2), float2(q3, 0.0f));
}

inline float2 df_sqrt(float2 a) {
    if (!(a.x > 0.0f)) return float2(sqrt(a.x), 0.0f);
    float x = sqrt(a.x);
    float2 d = df_add(a, -im_two_prod(x, x));
    return df_quick(x, d.x / (2.0f * x));
}

// Floor of a pair, exact while hi is below 2^24.
inline float df_floor(float2 a) {
    float f = floor(a.x);
    return f == a.x ? f + floor(a.y) : f;
}

// Lexicographic order of normalized pairs.
inline bool df_less(float2 a, float2 b) {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

// Row `r` of `pose * p` for a point given as pairs.
inline float2 im_pose_row(constant IMPose& q, int r, thread const float2* p) {
    float2 acc = float2(q.t_hi[r], q.t_lo[r]);
    for (int c = 0; c < 3; c++)
        acc = df_add(acc, df_mul(float2(q.r_hi[3 * r + c], q.r_lo[3 * r + c]), p[c]));
    return acc;
}

// Cells of a scan sort as 63-bit keys of 21 bits per axis, split into the
// high and low word. Invalid points carry IM_NONE as high word and sort last.
inline uint2 im_pack(int3 key) {
    uint3 k = uint3(clamp(key, int3(-(1 << 20)), int3((1 << 20) - 1)) + int3(1 << 20));
    return uint2((k.x << 10) | (k.y >> 11), (k.y << 21) | k.z);
}

inline int3 im_unpack(uint2 packed) {
    uint x = packed.x >> 10;
    uint y = ((packed.x & 0x3ffu) << 11) | (packed.y >> 21);
    uint z = packed.y & 0x1fffffu;
    return int3(uint3(x, y, z)) - int3(1 << 20);
}

// ── Scan grouping ────────────────────────────────────────────────────────────

// Each scan point as `group_scan` takes it: the world point, its inverse range
// weight and raw intensity, the image-level cell of the single precision
// world point, and the point relative to the cell centre as a pair. Eight
// floats per record: high parts, low parts, weight, intensity. The host
// zeroes the counters of `im_scan_groups`.
kernel void im_scan_keys(
    device const IMPoint*  scan        [[buffer(20)]],
    device float*          unsorted    [[buffer(21)]],
    device uint*           key_lo      [[buffer(22)]],
    device uint*           key_hi      [[buffer(23)]],
    device uint*           sort_keys   [[buffer(24)]],
    device uint*           sort_values [[buffer(25)]],
    constant IMParams&     p           [[buffer(17)]],
    constant IMPose&       pose        [[buffer(19)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n) return;
    sort_values[i] = i;
    key_hi[i] = IM_NONE;
    key_lo[i] = 0u;
    sort_keys[i] = 0u;
    IMPoint s = scan[i];
    float2 local[3] = {float2(s.x, 0.0f), float2(s.y, 0.0f), float2(s.z, 0.0f)};
    float2 squared = df_add(df_add(im_two_prod(s.x, s.x), im_two_prod(s.y, s.y)),
                            im_two_prod(s.z, s.z));
    float2 range = df_sqrt(squared);
    if (isnan(range.x) || isinf(range.x) || range.x == 0.0f) return;
    float2 world[3];
    float rounded[3];
    int3 key;
    for (int r = 0; r < 3; r++) {
        world[r] = im_pose_row(pose, r, local);
        rounded[r] = world[r].x + world[r].y;
        if (isnan(rounded[r]) || isinf(rounded[r])) return;
        key[r] = int(floor(rounded[r] / p.resolution));
    }
    float2 inverse = df_div(float2(1.0f, 0.0f), range);
    float weight = df_less(float2(0.5f, 0.0f), inverse) ? 0.5f : inverse.x + inverse.y;
    float intensity = (isfinite(s.intensity) && s.intensity >= 0.0f) ? s.intensity * 255.0f : -1.0f;
    device float* o = unsorted + 8 * i;
    for (int r = 0; r < 3; r++) {
        float2 centre = df_mul(float2(float(key[r]) + 0.5f, 0.0f), p.resolution_ff);
        float2 d = df_add(world[r], -centre);
        o[r] = d.x;
        o[3 + r] = d.y;
    }
    o[6] = weight;
    o[7] = intensity;
    uint2 packed = im_pack(key);
    key_hi[i] = packed.x;
    key_lo[i] = packed.y;
    sort_keys[i] = packed.y;
}

// The high words in the order of the first sort, for the second.
kernel void im_sort_high(
    device const uint*  key_hi      [[buffer(23)]],
    device uint*        sort_keys   [[buffer(24)]],
    device const uint*  sort_values [[buffer(25)]],
    constant IMParams&  p           [[buffer(17)]],
    uint i [[thread_position_in_grid]])
{
    if (i < p.n) sort_keys[i] = key_hi[sort_values[i]];
}

inline uint2 im_key_of(device const uint* key_hi, device const uint* key_lo, uint v) {
    return uint2(key_hi[v], key_lo[v]);
}

// The records in cell order, and the first record of each cell. The groups
// come in any order, the host orders them by their first record.
kernel void im_scan_groups(
    device float*          records     [[buffer(9)]],
    device IMGroup*        groups      [[buffer(12)]],
    device atomic_uint*    counters    [[buffer(15)]],
    device const float*    unsorted    [[buffer(21)]],
    device const uint*     key_lo      [[buffer(22)]],
    device const uint*     key_hi      [[buffer(23)]],
    device const uint*     sort_values [[buffer(25)]],
    constant IMParams&     p           [[buffer(17)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n) return;
    uint v = sort_values[i];
    uint2 key = im_key_of(key_hi, key_lo, v);
    if (key.x == IM_NONE) return;
    for (int f = 0; f < 8; f++) records[8 * i + f] = unsorted[8 * v + f];
    if (i + 1 == p.n || key_hi[sort_values[i + 1]] == IM_NONE)
        atomic_store_explicit(&counters[1], i + 1, memory_order_relaxed);
    if (i > 0 && all(im_key_of(key_hi, key_lo, sort_values[i - 1]) == key)) return;
    uint g = atomic_fetch_add_explicit(&counters[0], 1u, memory_order_relaxed);
    int3 cell = im_unpack(key);
    groups[g].key[0] = cell.x;
    groups[g].key[1] = cell.y;
    groups[g].key[2] = cell.z;
    groups[g].begin = i;
}

// Whether the map holds the cell of each group, and its image slot.
kernel void im_groups(
    device const MRCell*  cells       [[buffer(0)]],
    device const uint*    cell_table  [[buffer(1)]],
    device const int4*    slot_keys   [[buffer(2)]],
    device const uint*    image_table [[buffer(8)]],
    device IMGroup*       groups      [[buffer(12)]],
    device const uint*    counters    [[buffer(15)]],
    constant IMParams&    p           [[buffer(17)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= counters[0]) return;
    int key[3] = {groups[i].key[0], groups[i].key[1], groups[i].key[2]};
    groups[i].found = mr_find_cell(cells, cell_table, p.cell_cap, key) >= 0 ? 1 : 0;
    groups[i].slot = im_find_image(slot_keys, image_table, p.image_cap, key);
}

// ── Selection downsampling ───────────────────────────────────────────────────

// The downsampling voxel of each point in the sensor frame and the squared
// distance to its centre, as `IntensityCandidates::new` takes them.
kernel void im_down_keys(
    device const IMPoint*  scan        [[buffer(20)]],
    device uint*           key_lo      [[buffer(22)]],
    device uint*           key_hi      [[buffer(23)]],
    device float2*         distances   [[buffer(26)]],
    device uchar*          chosen      [[buffer(27)]],
    constant IMParams&     p           [[buffer(17)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n) return;
    chosen[i] = 0;
    key_hi[i] = IM_NONE;
    key_lo[i] = 0u;
    IMPoint s = scan[i];
    float v[3] = {s.x, s.y, s.z};
    float2 distance = float2(0.0f);
    int3 key;
    for (int r = 0; r < 3; r++) {
        if (isnan(v[r]) || isinf(v[r])) return;
        float cell = df_floor(df_div(float2(v[r], 0.0f), p.step_ff));
        float2 d = df_add(float2(v[r], 0.0f), -df_mul(float2(cell + 0.5f, 0.0f), p.step_ff));
        distance = df_add(distance, df_mul(d, d));
        key[r] = int(cell);
    }
    distances[i] = distance;
    uint2 packed = im_pack(key);
    key_hi[i] = packed.x;
    key_lo[i] = packed.y;
}

inline uint im_hash(uint2 key, uint cap) {
    uint h = key.x * 0x9e3779b1u ^ (key.y * 0x85ebca77u + 0x7f4a7c15u);
    h ^= h >> 15;
    h *= 0x2c1b3c6du;
    h ^= h >> 12;
    return h & (cap - 1u);
}

// Order of the low part of a pair as an unsigned integer, zeros of either
// sign alike.
inline uint im_ordered(float x) {
    uint bits = x == 0.0f ? 0u : as_type<uint>(x);
    return (bits & 0x80000000u) != 0u ? ~bits : bits | 0x80000000u;
}

// Empty the downsampling table and its nearest points.
kernel void im_down_clear(
    device uint*   table [[buffer(30)]],
    device uint4*  best  [[buffer(29)]],
    constant IMParams& p [[buffer(17)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.down_cap) return;
    table[i] = IM_NONE;
    best[i] = uint4(IM_NONE);
}

// The table slot of each point's downsampling voxel, in `sort_keys`. The first
// point to claim a slot owns it, and the others compare their keys with the
// owner's, which the dispatch before wrote. Then the high part of the nearest
// distance per voxel.
kernel void im_down_insert(
    device const uint*    key_lo     [[buffer(22)]],
    device const uint*    key_hi     [[buffer(23)]],
    device uint*          point_slot [[buffer(24)]],
    device const float2*  distances  [[buffer(26)]],
    device atomic_uint*   best       [[buffer(29)]],
    device atomic_uint*   table      [[buffer(30)]],
    constant IMParams&    p          [[buffer(17)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n) return;
    uint cap = p.down_cap;
    uint2 key = im_key_of(key_hi, key_lo, i);
    if (key.x == IM_NONE) return;
    uint slot = im_hash(key, cap);
    for (;;) {
        uint owner = IM_NONE;
        if (atomic_compare_exchange_weak_explicit(&table[slot], &owner, i, memory_order_relaxed,
                                                  memory_order_relaxed))
            break;
        // A weak exchange may fail spuriously and leave the slot empty.
        if (owner == IM_NONE) continue;
        if (all(im_key_of(key_hi, key_lo, owner) == key)) break;
        slot = (slot + 1u) & (cap - 1u);
    }
    point_slot[i] = slot;
    atomic_fetch_min_explicit(&best[4 * slot], as_type<uint>(distances[i].x), memory_order_relaxed);
}

// The low part of the nearest distance among the points with the nearest high part.
kernel void im_down_low(
    device const uint*    key_hi     [[buffer(23)]],
    device const uint*    point_slot [[buffer(24)]],
    device const float2*  distances  [[buffer(26)]],
    device atomic_uint*   best       [[buffer(29)]],
    constant IMParams&    p          [[buffer(17)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n || key_hi[i] == IM_NONE) return;
    uint slot = point_slot[i];
    float2 d = distances[i];
    if (as_type<uint>(d.x) != atomic_load_explicit(&best[4 * slot], memory_order_relaxed)) return;
    atomic_fetch_min_explicit(&best[4 * slot + 1], im_ordered(d.y), memory_order_relaxed);
}

// The lowest index among the nearest points.
kernel void im_down_index(
    device const uint*    key_hi     [[buffer(23)]],
    device const uint*    point_slot [[buffer(24)]],
    device const float2*  distances  [[buffer(26)]],
    device atomic_uint*   best       [[buffer(29)]],
    constant IMParams&    p          [[buffer(17)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n || key_hi[i] == IM_NONE) return;
    uint slot = point_slot[i];
    float2 d = distances[i];
    if (as_type<uint>(d.x) != atomic_load_explicit(&best[4 * slot], memory_order_relaxed) ||
        im_ordered(d.y) != atomic_load_explicit(&best[4 * slot + 1], memory_order_relaxed))
        return;
    atomic_fetch_min_explicit(&best[4 * slot + 2], i, memory_order_relaxed);
}

// The point nearest the centre of each downsampling voxel, ties to the lower
// index, as `IntensityCandidates::new` chooses it.
kernel void im_down_pick(
    device const uint*   key_hi     [[buffer(23)]],
    device const uint*   point_slot [[buffer(24)]],
    device uchar*        chosen     [[buffer(27)]],
    device const uint4*  best       [[buffer(29)]],
    constant IMParams&   p          [[buffer(17)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n || key_hi[i] == IM_NONE) return;
    if (best[point_slot[i]].z == i) chosen[i] = 1;
}

// ── Image update ─────────────────────────────────────────────────────────────

// Diagonalize a symmetric 3x3 matrix by cyclic Jacobi rotations, as
// `smallest_eigenvector` on the CPU, and turn the columns of `v` along.
inline void im_jacobi(thread float* a, thread float* v) {
    for (int it = 0; it < 32; it++) {
        int p = 0, q = 1;
        if (fabs(a[2]) > fabs(a[3 * p + q])) { p = 0; q = 2; }
        if (fabs(a[5]) > fabs(a[3 * p + q])) { p = 1; q = 2; }
        float scale = ((fabs(a[0]) + fabs(a[4])) + fabs(a[8])) + 1e-30f;
        if (fabs(a[3 * p + q]) < 1e-15f * scale) break;
        float tau = (a[3 * q + q] - a[3 * p + p]) / (2.0f * a[3 * p + q]);
        float t = (tau < 0.0f ? -1.0f : 1.0f) / (fabs(tau) + sqrt(1.0f + tau * tau));
        float c = 1.0f / sqrt(1.0f + t * t), s = t * c;
        float app = a[3 * p + p], aqq = a[3 * q + q], apq = a[3 * p + q];
        a[3 * p + p] = app - t * apq;
        a[3 * q + q] = aqq + t * apq;
        a[3 * p + q] = 0.0f;
        a[3 * q + p] = 0.0f;
        for (int k = 0; k < 3; k++) {
            if (k != p && k != q) {
                float kp = a[3 * k + p], kq = a[3 * k + q];
                float np = c * kp - s * kq, nq = s * kp + c * kq;
                a[3 * k + p] = np;
                a[3 * p + k] = np;
                a[3 * k + q] = nq;
                a[3 * q + k] = nq;
            }
            float vp = v[3 * k + p], vq = v[3 * k + q];
            v[3 * k + p] = c * vp - s * vq;
            v[3 * k + q] = s * vp + c * vq;
        }
    }
}

// (hi, lo) times f as a renormalized pair.
inline float2 im_scale(float2 a, float f) {
    float2 p = im_two_prod(a.x, f);
    return im_two_sum(p.x, p.y + a.y * f);
}

// Smallest eigenvector of the symmetric matrix `a` given as float-float
// pairs. Single precision rotations leave errors of about 1e-7 of the largest
// eigenvalue in the off-diagonal entries, which turn the eigenvectors by that
// over the eigenvalue gap. So a second pass diagonalizes the matrix seen in
// the first eigenbasis, formed from the pairs, whose small off-diagonal
// entries keep their own precision and give the last small rotation.
inline bool im_smallest_eigenvector(thread const float* a_hi, thread const float* a_lo,
                                    thread float* result) {
    float a[9];
    for (int k = 0; k < 9; k++) {
        a[k] = a_hi[k];
        if (isnan(a_hi[k]) || isinf(a_hi[k]) || isnan(a_lo[k]) || isinf(a_lo[k])) return false;
    }
    float v[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    im_jacobi(a, v);
    // b = v^T a v from the pairs.
    float b[9];
    for (int r = 0; r < 3; r++)
        for (int c = r; c < 3; c++) {
            float hi = 0.0f, lo = 0.0f;
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    float2 t = im_scale(im_scale(float2(a_hi[3 * i + j], a_lo[3 * i + j]),
                                                 v[3 * i + r]),
                                        v[3 * j + c]);
                    im_accumulate(hi, lo, t.x, t.y);
                }
            b[3 * r + c] = hi + lo;
            b[3 * c + r] = hi + lo;
        }
    float w[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    im_jacobi(b, w);
    int smallest = 0;
    for (int k = 1; k < 3; k++)
        if (b[4 * k] < b[4 * smallest]) smallest = k;
    float norm = 0.0f;
    for (int k = 0; k < 3; k++) {
        result[k] = (v[3 * k] * w[smallest] + v[3 * k + 1] * w[3 + smallest]) +
                    v[3 * k + 2] * w[6 + smallest];
        norm += result[k] * result[k];
    }
    norm = sqrt(norm);
    for (int k = 0; k < 3; k++) result[k] = result[k] / norm;
    for (int k = 0; k < 3; k++)
        if (isnan(result[k]) || isinf(result[k])) return false;
    return true;
}

// Unit vector orthogonal to `v`, as Eigen's `unitOrthogonal`.
inline void im_unit_orthogonal(thread const float* v, thread float* result) {
    if (!(fabs(v[0]) <= fabs(v[2]) * 1e-12f && fabs(v[1]) <= fabs(v[2]) * 1e-12f)) {
        float inv = 1.0f / sqrt(v[0] * v[0] + v[1] * v[1]);
        result[0] = -v[1] * inv;
        result[1] = v[0] * inv;
        result[2] = 0.0f;
    } else {
        float inv = 1.0f / sqrt(v[1] * v[1] + v[2] * v[2]);
        result[0] = 0.0f;
        result[1] = -v[2] * inv;
        result[2] = v[1] * inv;
    }
}

constant float IM_GAUSS[9] = {0.2096114f, 0.4578336f, 0.2096114f, 0.4578336f, 1.0f,
                              0.4578336f, 0.2096114f, 0.4578336f, 0.2096114f};

#define IM_BARRIER threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup)

// The pixel of record `k` in the current frame of an image, or IM_NONE.
inline uint im_pixel(device const float* records, uint k, thread const float* rot,
                     thread const float* origin, float inv, uint width, uint height) {
    device const float* r = records + 8 * k;
    float d[3] = {(r[0] - origin[0]) + r[3], (r[1] - origin[1]) + r[4],
                  (r[2] - origin[2]) + r[5]};
    float cx = (rot[0] * d[0] + rot[1] * d[1]) + rot[2] * d[2];
    float cy = (rot[3] * d[0] + rot[4] * d[1]) + rot[5] * d[2];
    float px = im_round(cx * inv), py = im_round(cy * inv);
    if (px < 0.0f || py < 0.0f || px >= float(width) || py >= float(height)) return IM_NONE;
    return uint(py) * width + uint(px);
}

// Refit the plane frame of an image from its sums and, when the normal turns,
// lay out the new image. Returns whether the image goes on with this scan.
// `old_size` receives the width and height before the update.
inline bool im_refit(device IMHeader& h, constant IMParams& p, thread bool& changed_frame,
                     thread uint2& old_size) {
    old_size = uint2(h.width, h.height);
    changed_frame = false;
    uint count = h.count;
    if (count < 4u) return false;
    float sum[3], sum_lo[3], outer[6], outer_lo[6];
    for (int k = 0; k < 3; k++) { sum[k] = h.sum[k]; sum_lo[k] = h.sum_lo[k]; }
    for (int k = 0; k < 6; k++) { outer[k] = h.outer[k]; outer_lo[k] = h.outer_lo[k]; }
    // The mean and the covariance come from the float-float sums, so they
    // keep the precision of the pairs.
    float n = float(count);
    float mean[3], mean_lo[3];
    for (int a = 0; a < 3; a++) {
        mean[a] = sum[a] / n;
        mean_lo[a] = (fma(-mean[a], n, sum[a]) + sum_lo[a]) / n;
        h.centroid[a] = mean[a];
        h.centroid_lo[a] = mean_lo[a];
    }
    const int o[9] = {0, 1, 2, 1, 3, 4, 2, 4, 5};
    float cov[9], cov_lo[9];
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) {
            // (outer - sum mean^T) / (n - 1), all as pairs.
            float2 prod = im_two_prod(sum[r], mean[c]);
            float prod_lo = prod.y + (sum[r] * mean_lo[c] + sum_lo[r] * mean[c]);
            float2 d = im_two_sum(outer[o[3 * r + c]], -prod.x);
            float2 diff = im_two_sum(d.x, d.y + (outer_lo[o[3 * r + c]] - prod_lo));
            float m = n - 1.0f;
            float q = diff.x / m;
            cov[3 * r + c] = q;
            cov_lo[3 * r + c] = (fma(-q, m, diff.x) + diff.y) / m;
        }
    float normal[3];
    bool observed = h.observed != 0u;
    if (im_smallest_eigenvector(cov, cov_lo, normal)) {
        int largest = 0;
        for (int k = 1; k < 3; k++)
            if (fabs(normal[k]) > fabs(normal[largest])) largest = k;
        if (normal[largest] < 0.0f)
            for (int k = 0; k < 3; k++) normal[k] = -normal[k];
        float alignment = min(fabs((h.rotation[6] * normal[0] + h.rotation[7] * normal[1]) +
                                   h.rotation[8] * normal[2]),
                              1.0f);
        changed_frame = !observed || alignment < p.cos_tolerance;
        h.observed = 1u;
    } else if (!observed) {
        return false;
    }
    if (!changed_frame) return true;
    float x[3];
    im_unit_orthogonal(normal, x);
    float y[3] = {normal[1] * x[2] - normal[2] * x[1], normal[2] * x[0] - normal[0] * x[2],
                  normal[0] * x[1] - normal[1] * x[0]};
    float norm = sqrt((y[0] * y[0] + y[1] * y[1]) + y[2] * y[2]);
    for (int k = 0; k < 3; k++) y[k] = y[k] / norm;
    float rot[9], origin[3];
    for (int k = 0; k < 9; k++) h.previous_rotation[k] = h.rotation[k];
    for (int k = 0; k < 3; k++) {
        h.previous_origin[k] = h.origin[k];
        rot[k] = x[k];
        rot[3 + k] = y[k];
        rot[6 + k] = normal[k];
        origin[k] = mean[k] + mean_lo[k];
    }
    for (int k = 0; k < 9; k++) h.rotation[k] = rot[k];
    // Image bounds from the voxel corners projected into the plane.
    float resolution = p.resolution, inv = 1.0f / p.pixel_size;
    float half_edge = 0.5f * resolution;
    float u_min = INFINITY, u_max = -INFINITY, v_min = INFINITY, v_max = -INFINITY;
    for (int dx = 0; dx < 2; dx++)
        for (int dy = 0; dy < 2; dy++)
            for (int dz = 0; dz < 2; dz++) {
                float d[3] = {(float(dx) * resolution - half_edge) - origin[0],
                              (float(dy) * resolution - half_edge) - origin[1],
                              (float(dz) * resolution - half_edge) - origin[2]};
                float u = (rot[0] * d[0] + rot[1] * d[1]) + rot[2] * d[2];
                float v = (rot[3] * d[0] + rot[4] * d[1]) + rot[5] * d[2];
                u_min = min(u_min, u);
                u_max = max(u_max, u);
                v_min = min(v_min, v);
                v_max = max(v_max, v);
            }
    h.width = min(uint(ceil((u_max - u_min) * inv)) + 1u, uint(IM_SIDE));
    h.height = min(uint(ceil((v_max - v_min) * inv)) + 1u, uint(IM_SIDE));
    for (int k = 0; k < 3; k++) h.origin[k] = origin[k] + (rot[k] * u_min + rot[3 + k] * v_min);
    return true;
}

// The image update runs in three kernels over the work items: the point sums
// with one threadgroup per image, the refit with one thread per image, and
// the pixels with one threadgroup per image. Records hold the points relative
// to the voxel centre as high and low parts, weight and raw intensity, eight
// floats each.
kernel void im_sums(
    device IMHeader*       headers           [[buffer(3)]],
    device const float*    records           [[buffer(9)]],
    device const IMWork*   work              [[buffer(10)]],
    constant IMParams&     p                 [[buffer(17)]],
    uint gi [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]])
{
    threadgroup float2 reduce[IM_SUM_TG * 9];
    if (gi >= p.n) return;
    IMWork item = work[gi];
    uint slot = uint(item.slot), begin = item.begin, end = item.end;
    device IMHeader& h = headers[slot];

    // This scan's point sums, each thread over a stride of the points, then
    // reduced in a tree.
    float acc[9], acc_lo[9];
    for (int e = 0; e < 9; e++) { acc[e] = 0.0f; acc_lo[e] = 0.0f; }
    const int oa[6] = {0, 0, 0, 1, 1, 2}, ob[6] = {0, 1, 2, 1, 2, 2};
    for (uint k = begin + t; k < end; k += IM_SUM_TG) {
        device const float* r = records + 8 * k;
        for (int a = 0; a < 3; a++) im_accumulate(acc[a], acc_lo[a], r[a], r[3 + a]);
        for (int e = 0; e < 6; e++) {
            float2 x = im_two_prod(r[oa[e]], r[ob[e]]);
            im_accumulate(acc[3 + e], acc_lo[3 + e], x.x,
                          x.y + (r[oa[e]] * r[3 + ob[e]] + r[3 + oa[e]] * r[ob[e]]));
        }
    }
    for (int e = 0; e < 9; e++) reduce[9 * t + e] = float2(acc[e], acc_lo[e]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = IM_SUM_TG / 2; stride > 0; stride /= 2) {
        if (t < stride)
            for (int e = 0; e < 9; e++) {
                float2 b = reduce[9 * (t + stride) + e];
                float hi = reduce[9 * t + e].x, lo = reduce[9 * t + e].y;
                im_accumulate(hi, lo, b.x, b.y);
                reduce[9 * t + e] = float2(hi, lo);
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0) {
        for (int a = 0; a < 3; a++) {
            float hi = h.sum[a], lo = h.sum_lo[a];
            im_accumulate(hi, lo, reduce[a].x, reduce[a].y);
            h.sum[a] = hi;
            h.sum_lo[a] = lo;
        }
        for (int e = 0; e < 6; e++) {
            float hi = h.outer[e], lo = h.outer_lo[e];
            im_accumulate(hi, lo, reduce[3 + e].x, reduce[3 + e].y);
            h.outer[e] = hi;
            h.outer_lo[e] = lo;
        }
        h.count += end - begin;
    }
}

// Refit the frame of each image from its sums, one thread per image. Each
// work item gets whether its image goes on, whether its frame moved, and its
// size before the update.
kernel void im_refit_frames(
    device IMHeader*       headers [[buffer(3)]],
    device const IMWork*   work    [[buffer(10)]],
    device uint4*          state   [[buffer(28)]],
    constant IMParams&     p       [[buffer(17)]],
    uint gi [[thread_position_in_grid]])
{
    if (gi >= p.n) return;
    bool changed_frame;
    uint2 old_size;
    bool go = im_refit(headers[uint(work[gi].slot)], p, changed_frame, old_size);
    state[gi] = uint4(go ? 1u : 0u, changed_frame ? 1u : 0u, old_size.x, old_size.y);
}

// The pixels of each image, one threadgroup per image.
kernel void im_integrate(
    device IMHeader*       headers           [[buffer(3)]],
    device float*          weights           [[buffer(4)]],
    device float*          intensity_weights [[buffer(5)]],
    device float*          intensity         [[buffer(6)]],
    device float*          smoothed          [[buffer(7)]],
    device const float*    records           [[buffer(9)]],
    device const IMWork*   work              [[buffer(10)]],
    device atomic_uint*    flags             [[buffer(16)]],
    device const uint4*    state             [[buffer(28)]],
    constant IMParams&     p                 [[buffer(17)]],
    uint gi [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]])
{
    threadgroup float2 reduce[IM_TG * 3];
    threadgroup uint pixels[IM_CHUNK];
#if IM_LOCAL_FLAGS
    threadgroup atomic_uint local_flags[IM_PIXELS];
#endif
    if (gi >= p.n) return;
    IMWork item = work[gi];
    uint slot = uint(item.slot), begin = item.begin, end = item.end;
    device IMHeader& h = headers[slot];
    device float* w_img = weights + slot * IM_PIXELS;
    device float* iw_img = intensity_weights + slot * IM_PIXELS;
    device float* i_img = intensity + slot * IM_PIXELS;
    device float* s_img = smoothed + slot * IM_PIXELS;
#if IM_LOCAL_FLAGS
    threadgroup atomic_uint* flag = local_flags;
#else
    device atomic_uint* flag = flags + gi * IM_PIXELS;
#endif
    uint4 frame = state[gi];
    if (frame.x == 0u) return;
    bool changed_frame = frame.y != 0u;
    uint old_width = frame.z, old_height = frame.w;
    float rot[9], origin[3];
    for (int k = 0; k < 9; k++) rot[k] = h.rotation[k];
    for (int k = 0; k < 3; k++) origin[k] = h.origin[k];
    uint width = h.width, height = h.height, size = width * height;
    float pixel_size = p.pixel_size, inv = 1.0f / pixel_size;

    for (uint k = t; k < IM_PIXELS; k += IM_TG) atomic_store_explicit(&flag[k], 0u, memory_order_relaxed);
    IM_BARRIER;
    if (changed_frame) {
        // Reproject the old pixels, lifted onto the old plane, into the new
        // frame. A later old pixel overwrites an earlier one, as on the CPU.
        float prev[9], prev_origin[3];
        for (int k = 0; k < 9; k++) prev[k] = h.previous_rotation[k];
        for (int k = 0; k < 3; k++) prev_origin[k] = h.previous_origin[k];
        for (uint index = t; index < old_width * old_height; index += IM_TG) {
            if (w_img[index] == 0) continue;
            uint i = index / old_width, j = index % old_width;
            float oc0 = float(j) * pixel_size, oc1 = float(i) * pixel_size;
            float d[3];
            for (int r = 0; r < 3; r++)
                d[r] = ((prev[r] * oc0 + prev[3 + r] * oc1) + prev_origin[r]) - origin[r];
            float cx = (rot[0] * d[0] + rot[1] * d[1]) + rot[2] * d[2];
            float cy = (rot[3] * d[0] + rot[4] * d[1]) + rot[5] * d[2];
            float px = im_round(cx * inv), py = im_round(cy * inv);
            if (px < 0.0f || py < 0.0f || px >= float(width) || py >= float(height)) continue;
            atomic_fetch_max_explicit(&flag[uint(py) * width + uint(px)], index + 1u,
                                      memory_order_relaxed);
        }
        IM_BARRIER;
        float3 kept[IM_PER_THREAD];
        for (uint q = 0; q < IM_PER_THREAD; q++) {
            uint k = t + q * IM_TG;
            kept[q] = float3(0.0f);
            if (k >= IM_PIXELS) continue;
            uint source = atomic_load_explicit(&flag[k], memory_order_relaxed);
            if (source != 0u) kept[q] = float3(w_img[source - 1], iw_img[source - 1], i_img[source - 1]);
        }
        IM_BARRIER;
        for (uint q = 0; q < IM_PER_THREAD; q++) {
            uint k = t + q * IM_TG;
            if (k >= IM_PIXELS) continue;
            w_img[k] = kept[q].x;
            iw_img[k] = kept[q].y;
            i_img[k] = kept[q].z;
            s_img[k] = 0.0f;
            uint source = atomic_load_explicit(&flag[k], memory_order_relaxed);
            atomic_store_explicit(&flag[k], source != 0u ? IM_CHANGED : 0u, memory_order_relaxed);
        }
        IM_BARRIER;
    }
    // This scan's sums per pixel in point order. Each thread owns the pixels
    // k with k % IM_TG == t and walks all points, so every pixel sums its
    // points in scan order as on the CPU.
    float support[IM_PER_THREAD], isupport[IM_PER_THREAD], weighted[IM_PER_THREAD];
    bool hit[IM_PER_THREAD];
    for (uint q = 0; q < IM_PER_THREAD; q++) {
        support[q] = 0.0f;
        isupport[q] = 0.0f;
        weighted[q] = 0.0f;
        hit[q] = false;
    }
    for (uint base = begin; base < end; base += IM_CHUNK) {
        uint count = min(uint(IM_CHUNK), end - base);
        for (uint c = t; c < count; c += IM_TG)
            pixels[c] = im_pixel(records, base + c, rot, origin, inv, width, height);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0; c < count; c++) {
            uint index = pixels[c];
            if (index == IM_NONE || index % IM_TG != t) continue;
            uint q = index / IM_TG;
            device const float* r = records + 8 * (base + c);
            float w = r[6], value = r[7];
            support[q] += w;
            if (value >= 0) {
                isupport[q] += w;
                weighted[q] += w * value;
            }
            hit[q] = true;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // One update of each pixel mean.
    for (uint q = 0; q < IM_PER_THREAD; q++) {
        uint k = t + q * IM_TG;
        if (k >= size || !hit[q]) continue;
        atomic_fetch_or_explicit(&flag[k], IM_CHANGED, memory_order_relaxed);
        if (support[q] == 0) continue;
        w_img[k] += support[q];
        float old = iw_img[k], total = old + isupport[q];
        if (total > 0) {
            i_img[k] = (i_img[k] * old + weighted[q]) / total;
            iw_img[k] = total;
        }
    }
    IM_BARRIER;
    // Smooth the changed pixels and their observed neighbours.
    for (uint k = t; k < size; k += IM_TG) {
        bool dilated;
        if (changed_frame) {
            dilated = (atomic_load_explicit(&flag[k], memory_order_relaxed) & IM_CHANGED) != 0u;
        } else {
            dilated = false;
            if (w_img[k] > 0) {
                int i = int(k / width), j = int(k % width);
                for (int ii = max(i - 1, 0); ii <= min(i + 1, int(height) - 1); ii++)
                    for (int jj = max(j - 1, 0); jj <= min(j + 1, int(width) - 1); jj++)
                        if ((atomic_load_explicit(&flag[uint(ii) * width + uint(jj)],
                                                  memory_order_relaxed) &
                             IM_CHANGED) != 0u)
                            dilated = true;
            }
        }
        if (dilated) atomic_fetch_or_explicit(&flag[k], IM_DILATED, memory_order_relaxed);
    }
    IM_BARRIER;
    for (uint k = t; k < size; k += IM_TG) {
        if ((atomic_load_explicit(&flag[k], memory_order_relaxed) & IM_DILATED) == 0u) continue;
        int i = int(k / width), j = int(k % width);
        float acc_s = 0, total = 0;
        for (int ki = 0; ki < 3; ki++)
            for (int kj = 0; kj < 3; kj++) {
                int ii = i - 1 + ki, jj = j - 1 + kj;
                if (ii < 0 || jj < 0 || ii >= int(height) || jj >= int(width)) continue;
                uint index = uint(ii) * width + uint(jj);
                if (w_img[index] > 0) {
                    acc_s += i_img[index] * IM_GAUSS[3 * ki + kj];
                    total += IM_GAUSS[3 * ki + kj];
                }
            }
        if (total > 0) s_img[k] = acc_s / total;
    }
    IM_BARRIER;
    // Structure tensor of the smoothed image from central differences. The
    // differences and their products are exact pairs, summed as pairs.
    float sxx = 0, sxx_lo = 0, sxy = 0, sxy_lo = 0, syy = 0, syy_lo = 0;
    for (uint k = t; k < size; k += IM_TG) {
        uint i = k / width, j = k % width;
        if (i < 1 || j < 1 || i + 1 >= height || j + 1 >= width) continue;
        if (!(w_img[k] > 0 && w_img[k - 1] > 0 && w_img[k + 1] > 0 && w_img[k - width] > 0 &&
              w_img[k + width] > 0))
            continue;
        float2 gx = im_two_sum(s_img[k + 1], -s_img[k - 1]);
        float2 gy = im_two_sum(s_img[k + width], -s_img[k - width]);
        float2 xx = im_two_prod(gx.x, gx.x);
        float2 xy = im_two_prod(gx.x, gy.x);
        float2 yy = im_two_prod(gy.x, gy.x);
        im_accumulate(sxx, sxx_lo, xx.x, xx.y + 2.0f * gx.x * gx.y);
        im_accumulate(sxy, sxy_lo, xy.x, xy.y + (gx.x * gy.y + gx.y * gy.x));
        im_accumulate(syy, syy_lo, yy.x, yy.y + 2.0f * gy.x * gy.y);
    }
    reduce[3 * t] = float2(sxx, sxx_lo);
    reduce[3 * t + 1] = float2(sxy, sxy_lo);
    reduce[3 * t + 2] = float2(syy, syy_lo);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = IM_TG / 2; stride > 0; stride /= 2) {
        if (t < stride)
            for (int e = 0; e < 3; e++) {
                float2 b = reduce[3 * (t + stride) + e];
                float hi = reduce[3 * t + e].x, lo = reduce[3 * t + e].y;
                im_accumulate(hi, lo, b.x, b.y);
                reduce[3 * t + e] = float2(hi, lo);
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0)
        for (int e = 0; e < 3; e++) {
            h.structure[e] = reduce[e].x;
            h.structure_lo[e] = reduce[e].y;
        }
}

// ── Queries ──────────────────────────────────────────────────────────────────

inline float im_valid(device const float* w, int width, int xx, int yy) {
    return w[yy * width + xx] > 0 ? 1.0f : 0.0f;
}

inline float im_value(device const float* s, int width, int xx, int yy) {
    return s[yy * width + xx];
}

// Masked bilinear sample with central-difference gradients in pixels, as
// `sample_value_and_gradient` on the CPU.
inline bool im_sample(device const float* wt, device const float* sm, int width, int height,
                      float x, float y, thread float& value, thread float& gx,
                      thread float& gy) {
    value = 0.0f;
    gx = 0.0f;
    gy = 0.0f;
    int x0 = int(floor(x)), y0 = int(floor(y)), x1 = x0 + 1, y1 = y0 + 1;
    int max_x = width - 1, max_y = height - 1;
    if (x0 < 0 || y0 < 0 || x1 > max_x || y1 > max_y) return false;
    float dx = x - float(x0), dy = y - float(y0), dx1 = 1.0f - dx, dy1 = 1.0f - dy;
    float v00 = im_valid(wt, width, x0, y0), v01 = im_valid(wt, width, x1, y0),
          v10 = im_valid(wt, width, x0, y1), v11 = im_valid(wt, width, x1, y1);
    float w0 = dx1 * dy1 * v00, w1 = dx * dy1 * v01, w2 = dx1 * dy * v10, w3 = dx * dy * v11;
    float ws = ((w0 + w1) + w2) + w3;
    if (ws == 0.0f) return false;
    value = (((w0 * im_value(sm, width, x0, y0) + w1 * im_value(sm, width, x1, y0)) +
              w2 * im_value(sm, width, x0, y1)) +
             w3 * im_value(sm, width, x1, y1)) /
            ws;
    if (x0 >= 1 && x1 < max_x) {
        int xm = x0 - 1, xp = x1 + 1;
        float wm0 = dx1 * dy1 * im_valid(wt, width, xm, y0), wm1 = dx * dy1 * v00,
              wm2 = dx1 * dy * im_valid(wt, width, xm, y1), wm3 = dx * dy * v10;
        float wp0 = dx1 * dy1 * v01, wp1 = dx * dy1 * im_valid(wt, width, xp, y0),
              wp2 = dx1 * dy * v11, wp3 = dx * dy * im_valid(wt, width, xp, y1);
        float wms = ((wm0 + wm1) + wm2) + wm3, wps = ((wp0 + wp1) + wp2) + wp3;
        if (wms > 0.0f && wps > 0.0f) {
            float vm = (((wm0 * im_value(sm, width, xm, y0) + wm1 * im_value(sm, width, x0, y0)) +
                         wm2 * im_value(sm, width, xm, y1)) +
                        wm3 * im_value(sm, width, x0, y1)) /
                       wms;
            float vp = (((wp0 * im_value(sm, width, x1, y0) + wp1 * im_value(sm, width, xp, y0)) +
                         wp2 * im_value(sm, width, x1, y1)) +
                        wp3 * im_value(sm, width, xp, y1)) /
                       wps;
            gx = 0.5f * (vp - vm);
        }
    }
    if (y0 >= 1 && y1 < max_y) {
        int ym = y0 - 1, yp = y1 + 1;
        float wm0 = dx1 * dy1 * im_valid(wt, width, x0, ym),
              wm1 = dx * dy1 * im_valid(wt, width, x1, ym), wm2 = dx1 * dy * v00,
              wm3 = dx * dy * v01;
        float wp0 = dx1 * dy1 * v10, wp1 = dx * dy1 * v11,
              wp2 = dx1 * dy * im_valid(wt, width, x0, yp),
              wp3 = dx * dy * im_valid(wt, width, x1, yp);
        float wms = ((wm0 + wm1) + wm2) + wm3, wps = ((wp0 + wp1) + wp2) + wp3;
        if (wms > 0.0f && wps > 0.0f) {
            float vm = (((wm0 * im_value(sm, width, x0, ym) + wm1 * im_value(sm, width, x1, ym)) +
                         wm2 * im_value(sm, width, x0, y0)) +
                        wm3 * im_value(sm, width, x1, y0)) /
                       wms;
            float vp = (((wp0 * im_value(sm, width, x0, y1) + wp1 * im_value(sm, width, x1, y1)) +
                         wp2 * im_value(sm, width, x0, yp)) +
                        wp3 * im_value(sm, width, x1, yp)) /
                       wps;
            gy = 0.5f * (vp - vm);
        }
    }
    return true;
}

inline bool im_observed(device const IMHeader* headers, int slot) {
    return slot >= 0 && headers[slot].observed != 0u;
}

// 10 floats per sample: valid, value, gradient in pixels (x, y), then the
// tangent rows x and y of the image frame. Samples are lidar points as
// float-float pairs, six floats each, that the pose takes into the map. The
// host weighs the row.
kernel void im_rows(
    device const int4*      slot_keys   [[buffer(2)]],
    device const IMHeader*  headers     [[buffer(3)]],
    device const float*     weights     [[buffer(4)]],
    device const float*     smoothed    [[buffer(7)]],
    device const uint*      image_table [[buffer(8)]],
    device float*           out         [[buffer(11)]],
    device const float*     samples     [[buffer(14)]],
    constant IMParams&      p           [[buffer(17)]],
    constant IMPose&        pose        [[buffer(19)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n) return;
    device float* o = out + 10 * i;
    for (uint f = 0; f < 10; f++) o[f] = 0.0f;
    float2 lidar[3];
    for (int a = 0; a < 3; a++) lidar[a] = float2(samples[6 * i + a], samples[6 * i + 3 + a]);
    // The voxel of the world point as the CPU map finds it, and the point
    // relative to its centre.
    int skey[3];
    float sp[3];
    for (int r = 0; r < 3; r++) {
        float2 world = im_pose_row(pose, r, lidar);
        float cell = df_floor(df_mul(world, p.inverse_ff));
        skey[r] = int(cell);
        float2 centre = df_mul(float2(cell + 0.5f, 0.0f), p.resolution_ff);
        float2 local = df_add(world, -centre);
        sp[r] = local.x + local.y;
    }
    float point[3] = {sp[0], sp[1], sp[2]};
    int slot = im_find_image(slot_keys, image_table, p.image_cap, skey);
    if (!im_observed(headers, slot)) {
        // The neighbour whose centroid lies closest, as `HostImages::near`.
        const int offsets[18] = {1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1};
        float best = 0.0f;
        float best_point[3] = {0, 0, 0};
        slot = -1;
        for (int k = 0; k < 6; k++) {
            int key[3] = {skey[0] + offsets[3 * k], skey[1] + offsets[3 * k + 1],
                          skey[2] + offsets[3 * k + 2]};
            int candidate = im_find_image(slot_keys, image_table, p.image_cap, key);
            if (!im_observed(headers, candidate)) continue;
            device const IMHeader& h = headers[candidate];
            float local[3], distance = 0.0f;
            for (int a = 0; a < 3; a++) {
                local[a] = sp[a] - float(offsets[3 * k + a]) * p.resolution;
                float d = (local[a] - h.centroid[a]) - h.centroid_lo[a];
                distance += d * d;
            }
            if (slot < 0 || distance <= best) {
                best = distance;
                slot = candidate;
                for (int a = 0; a < 3; a++) best_point[a] = local[a];
            }
        }
        if (slot < 0) return;
        for (int a = 0; a < 3; a++) point[a] = best_point[a];
    }
    device const IMHeader& h = headers[slot];
    float inv = 1.0f / p.pixel_size;
    float d[3] = {point[0] - h.origin[0], point[1] - h.origin[1], point[2] - h.origin[2]};
    float cx = (h.rotation[0] * d[0] + h.rotation[1] * d[1]) + h.rotation[2] * d[2];
    float cy = (h.rotation[3] * d[0] + h.rotation[4] * d[1]) + h.rotation[5] * d[2];
    float value, gx, gy;
    uint pix = uint(slot) * IM_PIXELS;
    if (!im_sample(weights + pix, smoothed + pix, int(h.width), int(h.height), cx * inv, cy * inv,
                   value, gx, gy))
        return;
    o[0] = 1.0f;
    o[1] = value;
    o[2] = gx;
    o[3] = gy;
    for (int k = 0; k < 3; k++) {
        o[4 + k] = h.rotation[k];
        o[7 + k] = h.rotation[3 + k];
    }
}
