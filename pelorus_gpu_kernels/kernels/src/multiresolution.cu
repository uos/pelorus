// CUB in its own namespace on CUDA, apart from the CUB of the other sources.
#define CUB_WRAPPED_NAMESPACE pelorus_multires_cccl
#include <algorithm>
#include <core/cuda_wait.cuh>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <core/gpu_cub.cuh>
#include <localmap.cuh>
#include <vector>

#define MR_CHECK(expr)                                                         \
  do {                                                                         \
    auto e = (expr);                                                           \
    if (e != cudaSuccess) {                                                    \
      fprintf(stderr, PELORUS_GPU_NAME " multiresolution %s:%d: %s\n",        \
              __FILE__, __LINE__, cudaGetErrorString(e));                      \
      std::abort();                                                            \
    }                                                                          \
  } while (0)

namespace mr {
template <class T> struct Buffer {
  T *p = nullptr;
  size_t capacity = 0;
  Buffer() = default;
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  ~Buffer() {
    if (p)
      (void)cudaFree(p);
  }
  void reserve(size_t n) {
    if (n <= capacity)
      return;
    if (p)
      MR_CHECK(cudaFree(p));
    capacity = n + n / 2 + 1;
    MR_CHECK(cudaMalloc(&p, capacity * sizeof(T)));
  }
  void swap(Buffer &other) {
    std::swap(p, other.p);
    std::swap(capacity, other.capacity);
  }
};
struct Dist {
  uint64_t count;
  float mean[3], cov[9];
  uint32_t scan;
};
struct Cell {
  int3 key;
  Dist d;
  // Slot of the cell's intensity image in the pool, -1 without one. Only
  // cells of the image level carry images.
  int image;
};
struct Sample {
  int3 key;
  float p[3];
  bool valid;
};
struct Fit {
  // 0: insufficient, 1: conflicting, 2: plane
  int status;
  float mean[3], normal[3], tangent[2][3], extent[2], d;
};
// Fit of a cell that is absent from the map, cached for one map version.
// state = version << 1 | ready; a slot of an older version counts as empty, so
// the cache never has to be cleared.
struct MissSlot {
  uint32_t state;
  int3 key;
  Fit fit;
};
struct MissWork {
  uint32_t level, slot;
  int3 key;
};
struct Level {
  Cell *cells;
  Fit *fits;
  // Hash table slots hold a cell's key in xyz next to its index in w, so a
  // probe reads one slot and not the cell. An index of -1 marks an empty slot.
  int4 *table;
  uint32_t n, table_n;
  float resolution;
  MissSlot *miss;
  uint32_t miss_n;
};
struct Storage {
  // *_next hold the level while a scan is merged, so unchanged fits can be
  // carried over from the previous version instead of being recomputed.
  Buffer<Cell> cells, cells_next;
  Buffer<Fit> fits, fits_next;
  Buffer<int4> table, table_next;
  Buffer<unsigned char> dirty;
  Buffer<MissSlot> miss;
  uint32_t n = 0, budget = 0, table_n = 0, miss_n = 0;
};
struct EvictKey;
struct State {
  Storage level[4];
  float base, sensitivity;
  uint32_t capacity;
  // Map version for the miss caches, advanced after every map update.
  uint32_t version = 1;
  Buffer<Sample> samples;
  Buffer<Cell> batches, parents, scratch, merged;
  Buffer<PointNormal> planes;
  Buffer<unsigned char> flags;
  Buffer<MissWork> work;
  Buffer<uint32_t> counters;
  // The cells the fit refresh refits, and their count.
  Buffer<uint32_t> refit, refit_count;
  Buffer<EvictKey> evict;
  // Histogram of the eviction buckets and the selected bucket.
  Buffer<uint32_t> evict_hist, evict_bucket;
  Buffer<unsigned char> evicted;
  Buffer<Cell> evicted_cells;
  // Temporary storage of the CUB calls, kept between calls, and the count the
  // compactions select, read back through pinned memory.
  Buffer<unsigned char> temp;
  // Image slots of image-level cells the last update evicted.
  std::vector<int> freed;
  Buffer<uint32_t> selected;
  uint32_t *selected_host = nullptr;
  ~State() {
    if (selected_host)
      (void)cudaFreeHost(selected_host);
  }
};
static State *state = nullptr;
__host__ __device__ bool less(int3 a, int3 b) {
  return a.x != b.x ? a.x < b.x : a.y != b.y ? a.y < b.y : a.z < b.z;
}
__host__ __device__ bool equal(int3 a, int3 b) {
  return a.x == b.x && a.y == b.y && a.z == b.z;
}
struct CellLess {
  __host__ __device__ bool operator()(const Cell &a, const Cell &b) const {
    return less(a.key, b.key);
  }
};
// Invalid samples sort after all valid ones, so the valid ones need no
// compaction before the sort. A stable sort leaves them in the order a sort of
// the compacted samples gives.
struct SampleLess {
  __host__ __device__ bool operator()(const Sample &a, const Sample &b) const {
    if (a.valid != b.valid)
      return a.valid;
    return a.valid && less(a.key, b.key);
  }
};
struct ValidCell {
  __host__ __device__ bool operator()(const Cell &a) const {
    return a.d.count != 0;
  }
};
struct Flag {
  __host__ __device__ bool operator()(unsigned char a) const { return a != 0; }
};
__device__ float dot(const float *a, const float *b) {
  return (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2];
}
__device__ int coordinate(float p, float r) {
  float v = floorf(p / r);
  if (v >= float(INT_MAX))
    return INT_MAX;
  if (v <= float(INT_MIN))
    return INT_MIN;
  return int(v);
}
__device__ int3 grid(const float *p, float r) {
  return make_int3(coordinate(p[0], r), coordinate(p[1], r),
                   coordinate(p[2], r));
}
__device__ int parent(int x) { return x / 2 - (x < 0 && x % 2 != 0); }
__device__ int neighbor(int x, int d) {
  return d > 0 && x == INT_MAX   ? INT_MAX
         : d < 0 && x == INT_MIN ? INT_MIN
                                 : x + d;
}
__device__ uint32_t hash(int3 k) {
  uint32_t h = uint32_t(k.x) * 73856093u + uint32_t(k.y) * 471943u +
               uint32_t(k.z) * 83492791u;
  h ^= h >> 16;
  h *= 0x85ebca6bu;
  h ^= h >> 13;
  h *= 0xc2b2ae35u;
  return h ^ (h >> 16);
}
__device__ int lookup(Level l, int3 key) {
  uint32_t slot = hash(key) & (l.table_n - 1);
  for (uint32_t i = 0; i < l.table_n; ++i) {
    int4 entry = l.table[slot];
    if (entry.w < 0)
      return -1;
    if (entry.x == key.x && entry.y == key.y && entry.z == key.z)
      return entry.w;
    slot = (slot + 1) & (l.table_n - 1);
  }
  return -1;
}
__global__ void index_cells(Level l) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= l.n)
    return;
  int3 key = l.cells[i].key;
  uint32_t slot = hash(key) & (l.table_n - 1);
  while (atomicCAS(&l.table[slot].w, -1, int(i)) != -1)
    slot = (slot + 1) & (l.table_n - 1);
  // Lookups run in later kernels, so the key may follow the claimed index.
  l.table[slot].x = key.x;
  l.table[slot].y = key.y;
  l.table[slot].z = key.z;
}
__device__ void pool(Dist &a, const Dist &b) {
  if (!b.count)
    return;
  if (!a.count) {
    a = b;
    return;
  }
  float n1 = float(a.count), n2 = float(b.count), n = n1 + n2, delta[3];
  for (int i = 0; i < 3; ++i)
    delta[i] = a.mean[i] - b.mean[i];
  for (int i = 0; i < 3; ++i)
    a.mean[i] = (n1 * a.mean[i] + n2 * b.mean[i]) / n;
  float w = n1 * n2 / n;
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      a.cov[3 * r + c] = (n1 * a.cov[3 * r + c] + n2 * b.cov[3 * r + c] +
                          delta[r] * delta[c] * w) /
                         n;
  a.count = uint64_t(n);
}
__device__ void update(Dist &a, const Dist &b, float sensitivity) {
  a.scan = b.scan;
  float delta[3];
  for (int i = 0; i < 3; ++i)
    delta[i] = a.mean[i] - b.mean[i];
  float l00 = sqrtf(a.cov[0] + 1e-6f), l10 = a.cov[3] / l00,
        l20 = a.cov[6] / l00;
  float l11 = sqrtf(a.cov[4] + 1e-6f - l10 * l10),
        l21 = (a.cov[7] - l20 * l10) / l11;
  float l22 = sqrtf(a.cov[8] + 1e-6f - (l20 * l20 + l21 * l21));
  float m = dot(delta, delta);
  if (isfinite(l00) && isfinite(l11) && isfinite(l22) && l00 > 0 && l11 > 0 &&
      l22 > 0) {
    float y0 = delta[0] / l00, y1 = (delta[1] - l10 * y0) / l11,
          y2 = (delta[2] - (l20 * y0 + l21 * y1)) / l22;
    float x2 = y2 / l22, x1 = (y1 - l21 * x2) / l11,
          x0 = (y0 - (l10 * x1 + l20 * x2)) / l00;
    m = (delta[0] * x0 + delta[1] * x1) + delta[2] * x2;
  }
  float alpha =
      expf(-m / (2 * (sensitivity / fmaxf(logf(float(a.count)), 1.0f))));
  if (alpha < 1e-5f)
    return;
  float oma = 1 - alpha;
  for (int i = 0; i < 3; ++i)
    a.mean[i] = oma * a.mean[i] + alpha * b.mean[i];
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      a.cov[3 * r + c] = oma * a.cov[3 * r + c] + alpha * b.cov[3 * r + c] +
                         alpha * oma * (delta[r] * delta[c]);
  a.count += b.count;
}
__global__ void transform_samples(const Point *points, uint32_t n, Pose pose,
                                  float resolution, Sample *out) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  double x = points[i].x, y = points[i].y, z = points[i].z;
  auto q = pose.orientation;
  double tx = 2 * (q.y * z - q.z * y), ty = 2 * (q.z * x - q.x * z),
         tz = 2 * (q.x * y - q.y * x);
  Sample s;
  s.p[0] = float(x + q.w * tx + (q.y * tz - q.z * ty) + pose.position.x);
  s.p[1] = float(y + q.w * ty + (q.z * tx - q.x * tz) + pose.position.y);
  s.p[2] = float(z + q.w * tz + (q.x * ty - q.y * tx) + pose.position.z);
  s.valid = isfinite(s.p[0]) && isfinite(s.p[1]) && isfinite(s.p[2]);
  s.key = s.valid ? grid(s.p, resolution) : make_int3(0, 0, 0);
  out[i] = s;
}
__global__ void scan_cells(const Sample *s, uint32_t n, uint32_t scan,
                           Cell *out) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  Cell cell{};
  cell.key = s[i].key;
  cell.image = -1;
  // Invalid samples, sorted last, make no cell (count 0).
  if (!s[i].valid || (i && equal(s[i - 1].key, s[i].key))) {
    out[i] = cell;
    return;
  }
  uint32_t end = i + 1;
  while (end < n && s[end].valid && equal(s[i].key, s[end].key))
    ++end;
  cell.d.count = end - i;
  cell.d.scan = scan;
  float count = float(end - i);
  for (uint32_t j = i; j < end; ++j)
    for (int a = 0; a < 3; ++a)
      cell.d.mean[a] += s[j].p[a];
  for (int a = 0; a < 3; ++a)
    cell.d.mean[a] /= count;
  for (uint32_t j = i; j < end; ++j) {
    float delta[3];
    for (int a = 0; a < 3; ++a)
      delta[a] = s[j].p[a] - cell.d.mean[a];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b)
        cell.d.cov[3 * a + b] += delta[a] * delta[b];
  }
  for (int a = 0; a < 9; ++a)
    cell.d.cov[a] /= count;
  out[i] = cell;
}
__global__ void parent_keys(Cell *cells, uint32_t n) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  int3 k = cells[i].key;
  cells[i].key = make_int3(parent(k.x), parent(k.y), parent(k.z));
}
__global__ void combine(const Cell *in, uint32_t n, Cell *out, bool temporal,
                        float sensitivity) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  Cell c{};
  c.key = in[i].key;
  if (i && equal(in[i - 1].key, c.key)) {
    out[i] = c;
    return;
  }
  c = in[i];
  for (uint32_t j = i + 1; j < n && equal(c.key, in[j].key); ++j) {
    if (temporal)
      update(c.d, in[j].d, sensitivity);
    else
      pool(c.d, in[j].d);
  }
  out[i] = c;
}
// Merges the key-sorted cells of the map `a` with the key-sorted cells `b` of
// a scan, both without repeated keys, and updates the map cell of a key in
// both with the scan's cell. Each cell finds its output slot by binary search
// in the other run. A scan cell that updated a map cell leaves an empty cell
// with its key in its slot, so the output is the stable merge with equal keys
// combined in place, and the compaction drops the empty cells.
__global__ void merge_update_cells(const Cell *a, uint32_t na, const Cell *b,
                                   uint32_t nb, Cell *out, float sensitivity) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= na + nb)
    return;
  if (i < na) {
    // Cells of b with a smaller key.
    int3 k = a[i].key;
    uint32_t lo = 0, hi = nb;
    while (lo < hi) {
      uint32_t m = (lo + hi) / 2;
      if (less(b[m].key, k))
        lo = m + 1;
      else
        hi = m;
    }
    Cell c = a[i];
    if (lo < nb && equal(b[lo].key, k))
      update(c.d, b[lo].d, sensitivity);
    out[i + lo] = c;
  } else {
    // Cells of a with a smaller or equal key.
    uint32_t j = i - na;
    int3 k = b[j].key;
    uint32_t lo = 0, hi = na;
    while (lo < hi) {
      uint32_t m = (lo + hi) / 2;
      if (!less(k, a[m].key))
        lo = m + 1;
      else
        hi = m;
    }
    if (lo && equal(a[lo - 1].key, k)) {
      Cell c{};
      c.key = k;
      out[j + lo] = c;
    } else {
      out[j + lo] = b[j];
    }
  }
}
// The fields eviction ranks by, so it sorts 32 instead of 80 bytes per cell.
struct EvictKey {
  uint64_t count;
  uint32_t age;
  int3 key;
  uint32_t index;
};
// Exact 128-bit age/support products, including a coordinate tie break.
struct EvictKeyLess {
  __host__ __device__ bool operator()(const EvictKey &a,
                                      const EvictKey &b) const {
    uint64_t age_a = a.age, age_b = b.age;
    uint64_t lo_a = age_a * b.count, lo_b = age_b * a.count, hi_a, hi_b;
#ifdef PELORUS_GPU_DEVICE_COMPILE
    hi_a = __umul64hi(age_a, b.count);
    hi_b = __umul64hi(age_b, a.count);
#else
    hi_a = uint64_t((__uint128_t(age_a) * b.count) >> 64);
    hi_b = uint64_t((__uint128_t(age_b) * a.count) >> 64);
#endif
    if (hi_a != hi_b)
      return hi_a > hi_b;
    return lo_a != lo_b ? lo_a > lo_b : less(a.key, b.key);
  }
};
// Eviction without ranking every cell of a full level. The bucket of a cell
// is the top 16 bits of its f32 age/support ratio. A non-negative float orders
// like its bits, so buckets are ordered, and each spans 2^-8 to 2^-7 of its
// value, while the f32 rounding of age, count and the quotient is a few ulps.
// A cell's bucket is therefore at most one below the bucket of its exact
// ratio. The bucket B where the cells counted from the top reach `excess`
// bounds the evicted cells: all of them have bucket + 1 >= B. Only those
// candidates are sorted with the exact comparison, and the first `excess` are
// the same cells in the same order as with a full sort. As
// pelorus_vulkan's MR_SELECT.
constexpr uint32_t kEvictBuckets = 65536;
__device__ __forceinline__ uint32_t evict_bucket_of(const Cell &c, uint32_t scan) {
  if (c.d.count == 0)
    return 0;
  const uint32_t age = scan >= c.d.scan ? scan - c.d.scan : 0u;
  return __float_as_uint(float(age) / float(c.d.count)) >> 16;
}
__global__ void evict_histogram(const Cell *cells, uint32_t n, uint32_t scan,
                                uint32_t *hist) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    atomicAdd(&hist[evict_bucket_of(cells[i], scan)], 1u);
}
// One block of 256 threads. Thread t sums 256 buckets counting down from the
// top, then thread 0 walks the chunks and the buckets of the last one.
__global__ void evict_threshold(const uint32_t *hist, uint32_t excess,
                                uint32_t *bucket_out, uint32_t *candidates) {
  constexpr uint32_t per_lane = kEvictBuckets / 256;
  __shared__ uint32_t chunk_sum[256];
  const uint32_t lane = threadIdx.x;
  const uint32_t top = kEvictBuckets - 1 - lane * per_lane;
  uint32_t sum = 0;
  for (uint32_t b = 0; b < per_lane; ++b)
    sum += hist[top - b];
  chunk_sum[lane] = sum;
  __syncthreads();
  if (lane == 0) {
    uint32_t seen = 0, chunk = 0;
    while (chunk < 255 && seen + chunk_sum[chunk] < excess)
      seen += chunk_sum[chunk++];
    uint32_t bucket = kEvictBuckets - 1 - chunk * per_lane;
    while (bucket > 0 && seen + hist[bucket] < excess)
      seen += hist[bucket--];
    *bucket_out = bucket;
    *candidates = 0;
  }
}
// Lists the candidates in any order. The exact sort orders them.
__global__ void evict_candidates(const Cell *cells, uint32_t n, uint32_t scan,
                                 const uint32_t *bucket, uint32_t *candidates,
                                 EvictKey *out) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const Cell &c = cells[i];
  if (evict_bucket_of(c, scan) + 1 < *bucket)
    return;
  out[atomicAdd(candidates, 1u)] =
      EvictKey{c.d.count, scan >= c.d.scan ? scan - c.d.scan : 0u, c.key, i};
}
// Flags the evicted cells and lists them for mark_dirty.
__global__ void flag_evicted(const EvictKey *keys, uint32_t excess,
                             const Cell *cells, unsigned char *evicted,
                             Cell *evicted_cells) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= excess)
    return;
  evicted[keys[i].index] = 1;
  evicted_cells[i] = cells[keys[i].index];
}
struct NotFlagged {
  __host__ __device__ bool operator()(unsigned char a) const { return a == 0; }
};


__device__ Fit fit(Dist d, float base) {
  Fit f{};
  if (d.count < 6)
    return f;
  f.status = 1;
  double a[3][3], v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) {
      if (!isfinite(d.cov[3 * r + c]))
        return f;
      a[r][c] = d.cov[3 * r + c];
    }
  for (int it = 0; it < 24; ++it) {
    int p = 0, q = 1;
    if (fabs(a[0][2]) > fabs(a[p][q])) {
      p = 0;
      q = 2;
    }
    if (fabs(a[1][2]) > fabs(a[p][q])) {
      p = 1;
      q = 2;
    }
    if (fabs(a[p][q]) <
        1e-14 * (fabs(a[0][0]) + fabs(a[1][1]) + fabs(a[2][2]) + 1e-20))
      break;
    double tau = (a[q][q] - a[p][p]) / (2 * a[p][q]);
    double t = copysign(1.0, tau) / (fabs(tau) + sqrt(1 + tau * tau)),
           c = 1 / sqrt(1 + t * t), s = t * c;
    double app = a[p][p], aqq = a[q][q], apq = a[p][q];
    a[p][p] = app - t * apq;
    a[q][q] = aqq + t * apq;
    a[p][q] = a[q][p] = 0;
    for (int k = 0; k < 3; ++k) {
      if (k != p && k != q) {
        double kp = a[k][p], kq = a[k][q];
        a[k][p] = a[p][k] = c * kp - s * kq;
        a[k][q] = a[q][k] = s * kp + c * kq;
      }
      double vp = v[k][p], vq = v[k][q];
      v[k][p] = c * vp - s * vq;
      v[k][q] = s * vp + c * vq;
    }
  }
  int idx[3] = {0, 1, 2};
  for (int i = 0; i < 3; ++i)
    for (int j = i + 1; j < 3; ++j)
      if (a[idx[j]][idx[j]] < a[idx[i]][idx[i]]) {
        int t = idx[i];
        idx[i] = idx[j];
        idx[j] = t;
      }
  float small = fmaxf(float(a[idx[0]][idx[0]]), 0),
        middle = float(a[idx[1]][idx[1]]), large = float(a[idx[2]][idx[2]]);
  if (!isfinite(middle) || !isfinite(large))
    return f;
  if (middle < 1e-4f) {
    f.status = 0;
    return f;
  }
  float thickness = base * .15f;
  if (small > thickness * thickness || small > .1f * middle)
    return f;
  f.status = 2;
  for (int k = 0; k < 3; ++k) {
    f.mean[k] = d.mean[k];
    f.normal[k] = float(v[k][idx[0]]);
    f.tangent[0][k] = float(v[k][idx[1]]);
    f.tangent[1][k] = float(v[k][idx[2]]);
  }
  f.extent[0] = 3 * sqrtf(fmaxf(middle, 0)) + base * .5f;
  f.extent[1] = 3 * sqrtf(fmaxf(large, 0)) + base * .5f;
  f.d = -dot(f.normal, f.mean);
  return f;
}
__device__ Fit neighborhood(Level l, int3 key, float base) {
  Dist d{};
  for (int x = -1; x <= 1; ++x)
    for (int y = -1; y <= 1; ++y)
      for (int z = -1; z <= 1; ++z) {
        int i = lookup(l, make_int3(neighbor(key.x, x), neighbor(key.y, y),
                                    neighbor(key.z, z)));
        if (i >= 0)
          pool(d, l.cells[i].d);
      }
  return fit(d, base);
}
// A fit only depends on the 27 cells around its key. Marks every cell of the
// new level version next to a cell that was updated, inserted or evicted.
__global__ void mark_dirty(const Cell *changed, uint32_t n, Level next,
                           unsigned char *dirty) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  int3 key = changed[i].key;
  for (int x = -1; x <= 1; ++x)
    for (int y = -1; y <= 1; ++y)
      for (int z = -1; z <= 1; ++z) {
        int j = lookup(next, make_int3(neighbor(key.x, x), neighbor(key.y, y),
                                       neighbor(key.z, z)));
        if (j >= 0)
          dirty[j] = 1;
      }
}
// Pass 1 of the fit refresh: carries unchanged fits over from the previous
// level version and lists the cells to refit. Pass 2 refits them in a kernel
// where all threads take the same path. Together they give the same fits as
// refitting every cell of the new version.
__global__ void carry_fits(Level prev, Level next, const unsigned char *dirty,
                           uint32_t *refit, uint32_t *refit_n) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= next.n)
    return;
  if (!dirty[i]) {
    int j = lookup(prev, next.cells[i].key);
    if (j >= 0) {
      next.fits[i] = prev.fits[j];
      return;
    }
  }
  refit[atomicAdd(refit_n, 1u)] = i;
}
// Pass 2 of the fit refresh, launched for every cell. The count stays on the
// device, so the host does not wait for pass 1.
__global__ void refit_cells(Level next, const uint32_t *refit,
                            const uint32_t *refit_n, float base) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= *refit_n)
    return;
  uint32_t c = refit[i];
  next.fits[c] = neighborhood(next, next.cells[c].key, base);
}
// Neighborhood fits of absent cells do not change while the map is unchanged,
// but the iterated correction queries them up to max_iter + 1 times per scan.
constexpr int MISS_PROBES = 32;
__device__ const Fit *cached_miss(Level l, int3 key, uint32_t version) {
  uint32_t slot = hash(key) & (l.miss_n - 1);
  for (int probe = 0; probe < MISS_PROBES; ++probe) {
    uint32_t st = l.miss[slot].state;
    if ((st >> 1) != version)
      return nullptr;
    if ((st & 1) && equal(l.miss[slot].key, key))
      return &l.miss[slot].fit;
    slot = (slot + 1) & (l.miss_n - 1);
  }
  return nullptr;
}
__device__ void transform_f32(Pose pose, const float *p, float *out) {
  float x = float(pose.orientation.x), y = float(pose.orientation.y),
        z = float(pose.orientation.z), w = float(pose.orientation.w);
  float tx = (y * p[2] - z * p[1]) * 2, ty = (z * p[0] - x * p[2]) * 2,
        tz = (x * p[1] - y * p[0]) * 2;
  out[0] = p[0] + w * tx + (y * tz - z * ty) + float(pose.position.x);
  out[1] = p[1] + w * ty + (z * tx - x * tz) + float(pose.position.y);
  out[2] = p[2] + w * tz + (x * ty - y * tx) + float(pose.position.z);
}
// Pass 1: claims a miss-cache slot for every absent cell a point could query on
// any level and lists it once, so pass 2 computes each fit a single time in a
// kernel where all threads take the same path.
__global__ void collect_misses(const Point *cloud, uint32_t n, Pose ext,
                               Pose pose, Level l0, Level l1, Level l2,
                               Level l3, uint32_t version, MissWork *work,
                               uint32_t work_cap, uint32_t *work_count) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  float local[3] = {cloud[i].x, cloud[i].y, cloud[i].z}, imu[3], world[3];
  transform_f32(ext, local, imu);
  transform_f32(pose, imu, world);
  if (!isfinite(world[0]) || !isfinite(world[1]) || !isfinite(world[2]))
    return;
  Level levels[4] = {l0, l1, l2, l3};
  for (int level = 0; level < 4; ++level) {
    Level l = levels[level];
    int3 k = grid(world, l.resolution);
    if (lookup(l, k) >= 0)
      continue;
    uint32_t slot = hash(k) & (l.miss_n - 1);
    for (int probe = 0; probe < MISS_PROBES; ++probe) {
      volatile MissSlot *s = l.miss + slot;
      uint32_t st = s->state;
      if ((st >> 1) != version) {
        // Empty for this map version: claim it, still not ready.
        if (atomicCAS(&l.miss[slot].state, st, version << 1) == st) {
          l.miss[slot].key = k;
          uint32_t w = atomicAdd(work_count, 1u);
          // A full list leaves the slot unready; pass 3 then fits inline.
          if (w < work_cap)
            work[w] = MissWork{uint32_t(level), slot, k};
          break;
        }
        continue; // lost the race for this slot, look at it again
      }
      // Claimed in this version. A slot claimed in this launch may still show
      // an older key, which at worst lists a key twice or leaves it to pass 3.
      if (s->key.x == k.x && s->key.y == k.y && s->key.z == k.z)
        break;
      slot = (slot + 1) & (l.miss_n - 1);
    }
  }
}
// Pass 2: one fit per listed absent cell.
__global__ void compute_misses(const MissWork *work, const uint32_t *work_count,
                               uint32_t work_cap, Level l0, Level l1, Level l2,
                               Level l3, float base, uint32_t version) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= min(*work_count, work_cap))
    return;
  MissWork w = work[i];
  Level levels[4] = {l0, l1, l2, l3};
  Level l = levels[w.level];
  l.miss[w.slot].fit = neighborhood(l, w.key, base);
  l.miss[w.slot].state = (version << 1) | 1;
}
// Pass 3: plane selection, reading absent-cell fits from the cache.
__global__ void query(const Point *cloud, uint32_t n, Pose ext, Pose pose,
                      Level l0, Level l1, Level l2, Level l3, float base,
                      uint32_t version, PointNormal *out,
                      unsigned char *flags) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  flags[i] = 0;
  float local[3] = {cloud[i].x, cloud[i].y, cloud[i].z}, imu[3], world[3];
  transform_f32(ext, local, imu);
  transform_f32(pose, imu, world);
  if (!isfinite(world[0]) || !isfinite(world[1]) || !isfinite(world[2]))
    return;
  Level levels[4] = {l0, l1, l2, l3};
  // The finest level with a valid plane supplies the residual. Coarser levels
  // only step in where the finer ones are sparse or degenerate.
  Fit selected{};
  for (int level = 0; level < 4; ++level) {
    Level l = levels[level];
    int3 k = grid(world, l.resolution);
    int cell = lookup(l, k);
    Fit f;
    if (cell >= 0) {
      f = l.fits[cell];
    } else {
      const Fit *cached = cached_miss(l, k, version);
      f = cached ? *cached : neighborhood(l, k, base);
    }
    if (f.status != 2)
      continue;
    float delta[3];
    for (int k = 0; k < 3; ++k)
      delta[k] = world[k] - f.mean[k];
    if (fabsf(dot(delta, f.tangent[0])) > f.extent[0] ||
        fabsf(dot(delta, f.tangent[1])) > f.extent[1])
      continue;
    selected = f;
    break;
  }
  if (selected.status != 2)
    return;
  float distance = dot(selected.normal, world) + selected.d;
  float s =
      1 - .9f * fabsf(distance) / sqrtf(sqrtf(fmaxf(dot(local, local), 1e-9f)));
  if (s <= .9f)
    return;
  PointNormal p{};
  p.x = local[0];
  p.y = local[1];
  p.z = local[2];
  p.intensity = selected.d;
  p.normal_x = selected.normal[0];
  p.normal_y = selected.normal[1];
  p.normal_z = selected.normal[2];
  out[i] = p;
  flags[i] = 1;
}
static int blocks(uint32_t n) { return (n + 255) / 256; }
// Runs a CUB call once to size its temporary storage, then for real.
template <class F> static void cub_call(F f) {
  auto &s = *state;
  size_t bytes = 0;
  MR_CHECK(f(nullptr, bytes));
  s.temp.reserve(bytes);
  MR_CHECK(f(s.temp.p, bytes));
}
static uint32_t selected_count(cudaStream_t stream) {
  auto &s = *state;
  MR_CHECK(cudaMemcpyAsync(s.selected_host, s.selected.p, sizeof(uint32_t),
                           cudaMemcpyDeviceToHost, stream));
  MR_CHECK(pelorus_wait_stream(stream));
  return *s.selected_host;
}
// Order-preserving compaction of the items `op` keeps. Returns their count.
template <class In, class Out, class Op>
static uint32_t select_if(cudaStream_t stream, In in, Out out, uint32_t n,
                          Op op) {
  if (!n)
    return 0;
  uint32_t *selected = state->selected.p;
  cub_call([&](void *temp, size_t &bytes) {
    return cub::DeviceSelect::If(temp, bytes, in, out, selected, n, op, stream);
  });
  return selected_count(stream);
}
// Order-preserving compaction of the items whose flag `op` keeps.
template <class In, class Flags, class Out, class Op>
static uint32_t select_flagged_if(cudaStream_t stream, In in, Flags flags,
                                  Out out, uint32_t n, Op op) {
  if (!n)
    return 0;
  uint32_t *selected = state->selected.p;
  cub_call([&](void *temp, size_t &bytes) {
    return cub::DeviceSelect::FlaggedIf(temp, bytes, in, flags, out, selected,
                                        n, op, stream);
  });
  return selected_count(stream);
}
// select_flagged_if without reading the count back, for a count known ahead.
// Builds with PELORUS_GPU_SYNC_CHECKS read it back and check it.
template <class In, class Flags, class Out, class Op>
static void compact_flagged_if(cudaStream_t stream, In in, Flags flags, Out out,
                               uint32_t n, Op op, uint32_t expected) {
  if (!n)
    return;
  uint32_t *selected = state->selected.p;
  cub_call([&](void *temp, size_t &bytes) {
    return cub::DeviceSelect::FlaggedIf(temp, bytes, in, flags, out, selected,
                                        n, op, stream);
  });
#ifdef PELORUS_GPU_SYNC_CHECKS
  assert(selected_count(stream) == expected);
#endif
  (void)expected;
}
// Stable in-place sort by `less`.
template <class T, class Less>
static void stable_sort(cudaStream_t stream, T *items, uint32_t n, Less less) {
  if (n < 2)
    return;
  cub_call([&](void *temp, size_t &bytes) {
    return cub::DeviceMergeSort::StableSortKeys(temp, bytes, items, n, less,
                                                stream);
  });
}
// Ranks the cells to evict into state->evict: its first `excess` entries are
// the first `excess` of a full sort by EvictKeyLess. Returns the candidate
// count. The cells must all be valid (count > 0), as after ValidCell.
static uint32_t rank_eviction_candidates(cudaStream_t stream, const Cell *cells,
                                         uint32_t count, uint32_t excess,
                                         uint32_t scan) {
  auto &s = *state;
  s.evict.reserve(count);
  s.evict_hist.reserve(kEvictBuckets);
  s.evict_bucket.reserve(1);
  MR_CHECK(cudaMemsetAsync(s.evict_hist.p, 0, kEvictBuckets * sizeof(uint32_t),
                          stream));
  evict_histogram<<<blocks(count), 256, 0, stream>>>(cells, count, scan,
                                                     s.evict_hist.p);
  evict_threshold<<<1, 256, 0, stream>>>(s.evict_hist.p, excess,
                                         s.evict_bucket.p, s.selected.p);
  evict_candidates<<<blocks(count), 256, 0, stream>>>(
      cells, count, scan, s.evict_bucket.p, s.selected.p, s.evict.p);
  // The candidate count sizes the exact sort.
  const uint32_t candidates = selected_count(stream);
  assert(candidates >= excess && candidates <= count);
  stable_sort(stream, s.evict.p, candidates, EvictKeyLess{});
  return candidates;
}
static Level view(int i) {
  auto &s = *state;
  auto &l = s.level[i];
  return {l.cells.p, l.fits.p, l.table.p, l.n, l.table_n,
          s.base * (.5f * float(1 << i)), l.miss.p, l.miss_n};
}
// The level version being built while a scan is merged.
static Level view_next(int i, uint32_t n) {
  auto &s = *state;
  auto &l = s.level[i];
  return {l.cells_next.p, l.fits_next.p, l.table_next.p, n, l.table_n,
          s.base * (.5f * float(1 << i)), l.miss.p, l.miss_n};
}
// ---------------------------------------------------------------------------
// Intensity images of the image-level cells, following the CPU reference in
// pelorus_localmap/src/intensity.rs. One thread block updates one image.
// Every sum whose order decides the rounding runs in the order of the
// reference, so both produce the same images.

// Pixels per image at most, the square of the largest image side.
constexpr uint32_t kMaxPixels = 1024;
constexpr uint32_t kMinPoints = 4;
// Threads of the block that updates one image, also the points it stages at
// once.
constexpr uint32_t kImageThreads = 128;

struct ImageHeader {
  int3 cell;
  int observed;
  uint32_t width, height;
  uint64_t count;
  double sum[3];
  // xx, xy, xz, yy, yz, zz
  double outer[6];
  // Rows are the plane axes. The last row is the normal.
  double rotation[9];
  double origin[3];
  double previous_rotation[9];
  double previous_origin[3];
  double centroid[3];
  // xx, xy, yy of the structure tensor.
  double structure[3];
};
struct ImagePixels {
  float *weights, *intensity_weights, *intensity, *smoothed;
};
struct IntensityRecord {
  int3 key;
  double p[3];
  float weight, intensity;
};
// Records with a weight first, by cell.
struct RecordLess {
  __host__ __device__ bool operator()(const IntensityRecord &a,
                                      const IntensityRecord &b) const {
    bool va = a.weight > 0, vb = b.weight > 0;
    if (va != vb)
      return va;
    return less(a.key, b.key);
  }
};
struct DeviceGroup {
  int3 key;
  int cell, image;
  uint32_t begin, end;
};
// What refit_images decided for the image of one group.
struct ImageFrame {
  int mode;
  uint32_t old_width, old_height;
};

// A scan point in its downsampling voxel of the selection.
struct DownEntry {
  int3 key;
  uint32_t index;
  double distance;
  int valid;
};
// Valid entries first, by voxel, then nearest to the centre, then by index.
struct DownLess {
  __host__ __device__ bool operator()(const DownEntry &a,
                                      const DownEntry &b) const {
    if (a.valid != b.valid)
      return a.valid > b.valid;
    if (!equal(a.key, b.key))
      return less(a.key, b.key);
    if (a.distance != b.distance)
      return a.distance < b.distance;
    return a.index < b.index;
  }
};
// Page-locked host memory, so copies run asynchronously.
template <class T> struct Pinned {
  T *p = nullptr;
  size_t capacity = 0;
  Pinned() = default;
  Pinned(const Pinned &) = delete;
  Pinned &operator=(const Pinned &) = delete;
  ~Pinned() {
    if (p)
      (void)cudaFreeHost(p);
  }
  void reserve(size_t n) {
    if (n <= capacity)
      return;
    if (p) {
      // A copy may still read or write the old memory.
      MR_CHECK(cudaDeviceSynchronize());
      MR_CHECK(cudaFreeHost(p));
    }
    capacity = n + n / 2 + 1;
    MR_CHECK(cudaMallocHost(&p, capacity * sizeof(T)));
  }
};
// Device counters of the intensity pipeline.
enum IntensityCount : uint32_t {
  kValidRecords = 0,
  kHeads = 1,
  kKeptGroups = 2,
  kDownsampled = 3,
  kCounts = 4,
};
struct IntensityState {
  uint32_t max_images = 0, side = 0;
  double pixel_size = 0.05, tolerance = 0;
  Buffer<ImageHeader> headers;
  Buffer<float> weights, intensity_weights, intensity, smoothed;
  // The scan of the last upload, on the device and as uploaded.
  Buffer<Point> points;
  Pinned<Point> staged;
  uint32_t n_points = 0;
  Buffer<IntensityRecord> records;
  Buffer<unsigned char> flags, keep;
  Buffer<uint32_t> indices, heads, counts;
  Buffer<DeviceGroup> groups, kept_groups;
  Buffer<IntensityGroup> group_summaries;
  Pinned<IntensityGroup> group_summaries_host;
  Pinned<uint32_t> count_host;
  uint32_t n_groups = 0;
  // Read-back sizes guessed from the last scan.
  uint32_t groups_hint = 1024, down_hint = 4096;
  Buffer<ImageFrame> frames;
  Buffer<DownEntry> down;
  Buffer<uint32_t> down_indices;
  Buffer<IntensityDown> down_out;
  Pinned<IntensityDown> down_out_host;
  Buffer<uint32_t> evicted;
  Pinned<uint32_t> evicted_host;
  Buffer<unsigned char> evicted_flags;
  Buffer<IntensityAssign> assigned;
  Pinned<IntensityAssign> assigned_host;
  // Views of the images the last integration updated, one per kept group,
  // copied to the host without waiting.
  Buffer<IntensityView> views;
  Pinned<IntensityView> views_host;
  uint32_t n_views = 0;
  Buffer<IntensitySample> samples;
  Pinned<IntensitySample> samples_host;
  uint32_t n_samples = 0;
  Buffer<IntensityRow> rows;
  Pinned<IntensityRow> rows_host;
};
static IntensityState *intensity = nullptr;

// nalgebra's isometry times point, in its order of operations:
// t = 2 (q x v), then (t w + q x t) + v, then plus the translation.
__device__ void rotate(const Pose &pose, double x, double y, double z,
                       double *out) {
  auto q = pose.orientation;
  double tx = (q.y * z - q.z * y) * 2, ty = (q.z * x - q.x * z) * 2,
         tz = (q.x * y - q.y * x) * 2;
  out[0] = ((tx * q.w + (q.y * tz - q.z * ty)) + x) + pose.position.x;
  out[1] = ((ty * q.w + (q.z * tx - q.x * tz)) + y) + pose.position.y;
  out[2] = ((tz * q.w + (q.x * ty - q.y * tx)) + z) + pose.position.z;
}

__global__ void intensity_records(const Point *points, uint32_t n, Pose pose,
                                  float resolution, IntensityRecord *out) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  IntensityRecord r{};
  double x = points[i].x, y = points[i].y, z = points[i].z;
  double range = sqrt((x * x + y * y) + z * z);
  out[i] = r;
  if (!isfinite(range) || range == 0)
    return;
  rotate(pose, x, y, z, r.p);
  float w[3] = {float(r.p[0]), float(r.p[1]), float(r.p[2])};
  if (!isfinite(w[0]) || !isfinite(w[1]) || !isfinite(w[2]))
    return;
  r.key = grid(w, resolution);
  r.weight = float(fmin(0.5, 1.0 / range));
  float raw = points[i].i;
  r.intensity = isfinite(raw) && raw >= 0 ? raw * 255.0f : -1.0f;
  out[i] = r;
}
// Heads of the runs of equal cells among the sorted records, and the number
// of records with a weight.
__global__ void record_heads(const IntensityRecord *r, uint32_t n,
                             unsigned char *flags, uint32_t *indices,
                             uint32_t *counts) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  bool valid = r[i].weight > 0;
  flags[i] = valid && (i == 0 || !equal(r[i - 1].key, r[i].key));
  indices[i] = i;
  if (valid && (i + 1 == n || !(r[i + 1].weight > 0)))
    counts[kValidRecords] = i + 1;
}
// One group per head. Groups of cells the map lacks are not kept.
__global__ void record_groups(const IntensityRecord *r, const uint32_t *heads,
                              const uint32_t *counts, uint32_t n, Level l,
                              DeviceGroup *out, unsigned char *keep) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  uint32_t n_heads = counts[kHeads];
  if (i >= n_heads) {
    keep[i] = 0;
    return;
  }
  DeviceGroup g;
  g.begin = heads[i];
  g.end = i + 1 < n_heads ? heads[i + 1] : counts[kValidRecords];
  g.key = r[g.begin].key;
  g.cell = lookup(l, g.key);
  g.image = g.cell >= 0 ? l.cells[g.cell].image : -1;
  out[i] = g;
  keep[i] = g.cell >= 0;
}
// What the host pool needs of each kept group.
__global__ void summarize_groups(const DeviceGroup *groups,
                                 const uint32_t *counts, uint32_t n,
                                 IntensityGroup *out) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || i >= counts[kKeptGroups])
    return;
  const DeviceGroup &g = groups[i];
  out[i].cell = IntensityCell{g.key.x, g.key.y, g.key.z};
  out[i].slot = g.image;
  out[i].points = g.end - g.begin;
}

// Voxel and squared distance to the voxel centre of each point in the sensor
// frame, as IntensityCandidates::new.
__global__ void down_entries(const Point *points, uint32_t n, double step,
                             DownEntry *out) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  DownEntry e{};
  e.index = i;
  double local[3] = {points[i].x, points[i].y, points[i].z};
  if (isfinite(local[0]) && isfinite(local[1]) && isfinite(local[2])) {
    double cell[3], d[3];
    for (int k = 0; k < 3; ++k) {
      cell[k] = floor(local[k] / step);
      d[k] = local[k] - (cell[k] + 0.5) * step;
    }
    e.valid = 1;
    e.distance = (d[0] * d[0] + d[1] * d[1]) + d[2] * d[2];
    e.key = make_int3(int(cell[0]), int(cell[1]), int(cell[2]));
  }
  out[i] = e;
}
// Flag the point that heads each voxel run, by point index.
__global__ void down_heads(const DownEntry *e, uint32_t n,
                           unsigned char *keep) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  keep[e[i].index] =
      e[i].valid && (i == 0 || !equal(e[i - 1].key, e[i].key));
}
// The image-level cell of each downsampled point at the pose, as
// IntensityCandidates::from_downsampled, so the host finds them in cell order.
__global__ void down_cells(const Point *points, const uint32_t *down,
                           const uint32_t *counts, uint32_t n, Pose pose,
                           double inverse, DownEntry *out) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  DownEntry e{};
  if (i < counts[kDownsampled]) {
    uint32_t index = down[i];
    double world[3];
    rotate(pose, points[index].x, points[index].y, points[index].z, world);
    e.key = make_int3(int(floor(world[0] * inverse)),
                      int(floor(world[1] * inverse)),
                      int(floor(world[2] * inverse)));
    e.index = index;
    e.valid = 1;
  }
  out[i] = e;
}
// The downsampled points in order with the intensity the device holds.
__global__ void down_emit(const DownEntry *e, const Point *points, uint32_t n,
                          IntensityDown *out) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && e[i].valid)
    out[i] = {e[i].index, points[e[i].index].i};
}
__global__ void iota(uint32_t *out, uint32_t n) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = i;
}

__global__ void flag_slots(const uint32_t *slots, uint32_t n,
                           unsigned char *flags) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    flags[slots[i]] = 1;
}
__global__ void clear_evicted_images(Cell *cells, uint32_t n,
                                     const unsigned char *evicted) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && cells[i].image >= 0 && evicted[cells[i].image])
    cells[i].image = -1;
}
// One block per new image.
__global__ void assign_images(Cell *cells, const DeviceGroup *groups,
                              const IntensityAssign *assigned,
                              ImageHeader *headers, ImagePixels px,
                              uint32_t pixels) {
  const IntensityAssign a = assigned[blockIdx.x];
  uint32_t slot = a.slot;
  if (threadIdx.x == 0) {
    const DeviceGroup &g = groups[a.group];
    cells[g.cell].image = int(slot);
    ImageHeader h{};
    h.cell = g.key;
    for (int k = 0; k < 9; k += 4) {
      h.rotation[k] = 1;
      h.previous_rotation[k] = 1;
    }
    headers[slot] = h;
  }
  for (uint32_t k = threadIdx.x; k < pixels; k += blockDim.x) {
    size_t at = size_t(slot) * pixels + k;
    px.weights[at] = 0;
    px.intensity_weights[at] = 0;
    px.intensity[at] = 0;
    px.smoothed[at] = 0;
  }
}

// Eigen-style unit vector orthogonal to v.
__device__ void unit_orthogonal(const double *v, double *out) {
  if (!(fabs(v[0]) <= fabs(v[2]) * 1e-12 && fabs(v[1]) <= fabs(v[2]) * 1e-12)) {
    double inv = 1.0 / sqrt(v[0] * v[0] + v[1] * v[1]);
    out[0] = -v[1] * inv;
    out[1] = v[0] * inv;
    out[2] = 0;
  } else {
    double inv = 1.0 / sqrt(v[1] * v[1] + v[2] * v[2]);
    out[0] = 0;
    out[1] = -v[2] * inv;
    out[2] = v[1] * inv;
  }
}
// Smallest eigenvector of a symmetric 3x3 matrix by cyclic Jacobi rotations.
__device__ bool smallest_eigenvector(double a[3][3], double *out) {
  double v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      if (!isfinite(a[r][c]))
        return false;
  for (int it = 0; it < 32; ++it) {
    int p = 0, q = 1;
    if (fabs(a[0][2]) > fabs(a[p][q])) {
      p = 0;
      q = 2;
    }
    if (fabs(a[1][2]) > fabs(a[p][q])) {
      p = 1;
      q = 2;
    }
    if (fabs(a[p][q]) <
        1e-15 * (fabs(a[0][0]) + fabs(a[1][1]) + fabs(a[2][2]) + 1e-300))
      break;
    double tau = (a[q][q] - a[p][p]) / (2 * a[p][q]);
    double t = (tau < 0 ? -1.0 : 1.0) / (fabs(tau) + sqrt(1 + tau * tau)),
           c = 1 / sqrt(1 + t * t), s = t * c;
    double app = a[p][p], aqq = a[q][q], apq = a[p][q];
    a[p][p] = app - t * apq;
    a[q][q] = aqq + t * apq;
    a[p][q] = a[q][p] = 0;
    for (int k = 0; k < 3; ++k) {
      if (k != p && k != q) {
        double kp = a[k][p], kq = a[k][q];
        a[k][p] = a[p][k] = c * kp - s * kq;
        a[k][q] = a[q][k] = s * kp + c * kq;
      }
      double vp = v[k][p], vq = v[k][q];
      v[k][p] = c * vp - s * vq;
      v[k][q] = s * vp + c * vq;
    }
  }
  int smallest = 0;
  for (int k = 1; k < 3; ++k)
    if (a[k][k] < a[smallest][smallest])
      smallest = k;
  for (int k = 0; k < 3; ++k)
    out[k] = v[k][smallest];
  return isfinite(out[0]) && isfinite(out[1]) && isfinite(out[2]);
}

__constant__ float kGauss[3][3] = {{0.2096114f, 0.4578336f, 0.2096114f},
                                   {0.4578336f, 1.0f, 0.4578336f},
                                   {0.2096114f, 0.4578336f, 0.2096114f}};

// Camera coordinates of a world point in a plane frame.
__device__ void to_camera(const double *p, const double *origin,
                          const double *rot, double *c) {
  double d[3] = {p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]};
  for (int r = 0; r < 3; ++r)
    c[r] = (rot[3 * r] * d[0] + rot[3 * r + 1] * d[1]) + rot[3 * r + 2] * d[2];
}

// What the first thread decides about an image after the point sums.
enum ImageMode : int { kImageDone = 0, kSameFrame = 1, kNewFrame = 2 };

// Refit the plane frame from the sums and lay out a new image when the frame
// moved, as IntensityImage::refit and the bounds of update_image.
__device__ int refit_image(ImageHeader &h, const DeviceGroup &g,
                           double pixel_size, double resolution,
                           double tolerance, uint32_t side,
                           uint32_t *new_size, double *new_origin) {
  if (h.count < kMinPoints)
    return kImageDone;
  double n_ = double(h.count), mean[3];
  for (int a = 0; a < 3; ++a)
    mean[a] = h.sum[a] / n_;
  for (int a = 0; a < 3; ++a)
    h.centroid[a] = mean[a];
  const int o[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
  double cov[3][3];
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      cov[r][c] = (h.outer[o[r][c]] - h.sum[r] * mean[c]) / (n_ - 1.0);
  double normal[3];
  bool changed_frame = false;
  if (smallest_eigenvector(cov, normal)) {
    int largest = 0;
    for (int k = 1; k < 3; ++k)
      if (fabs(normal[k]) > fabs(normal[largest]))
        largest = k;
    if (normal[largest] < 0)
      for (int k = 0; k < 3; ++k)
        normal[k] = -normal[k];
    double old_normal[3] = {h.rotation[6], h.rotation[7], h.rotation[8]};
    double alignment =
        fmin(fabs((old_normal[0] * normal[0] + old_normal[1] * normal[1]) +
                  old_normal[2] * normal[2]),
             1.0);
    // tolerance holds the cosine of the angle.
    changed_frame = !h.observed || alignment < tolerance;
    h.observed = 1;
  } else if (!h.observed) {
    // As the reference: no frame yet, so nothing to draw.
    return kImageDone;
  }
  if (!changed_frame)
    return kSameFrame;
  double x[3], y[3];
  unit_orthogonal(normal, x);
  y[0] = normal[1] * x[2] - normal[2] * x[1];
  y[1] = normal[2] * x[0] - normal[0] * x[2];
  y[2] = normal[0] * x[1] - normal[1] * x[0];
  double norm = sqrt((y[0] * y[0] + y[1] * y[1]) + y[2] * y[2]);
  for (int k = 0; k < 3; ++k)
    y[k] /= norm;
  for (int k = 0; k < 9; ++k)
    h.previous_rotation[k] = h.rotation[k];
  for (int k = 0; k < 3; ++k) {
    h.previous_origin[k] = h.origin[k];
    h.rotation[k] = x[k];
    h.rotation[3 + k] = y[k];
    h.rotation[6 + k] = normal[k];
    h.origin[k] = mean[k];
  }
  // Image bounds from the voxel corners projected into the plane.
  double inv = 1.0 / pixel_size;
  double corner[3] = {g.key.x * resolution, g.key.y * resolution,
                      g.key.z * resolution};
  double u_min = INFINITY, u_max = -INFINITY, v_min = INFINITY,
         v_max = -INFINITY;
  for (int dx = 0; dx < 2; ++dx)
    for (int dy = 0; dy < 2; ++dy)
      for (int dz = 0; dz < 2; ++dz) {
        double c[3] = {corner[0] + dx * resolution, corner[1] + dy * resolution,
                       corner[2] + dz * resolution},
               uv[3];
        to_camera(c, h.origin, h.rotation, uv);
        u_min = fmin(u_min, uv[0]);
        u_max = fmax(u_max, uv[0]);
        v_min = fmin(v_min, uv[1]);
        v_max = fmax(v_max, uv[1]);
      }
  new_size[0] = min(uint32_t(ceil((u_max - u_min) * inv)) + 1, side);
  new_size[1] = min(uint32_t(ceil((v_max - v_min) * inv)) + 1, side);
  for (int k = 0; k < 3; ++k)
    new_origin[k] =
        h.origin[k] + ((h.rotation[k] * u_min + h.rotation[3 + k] * v_min) +
                       h.rotation[6 + k] * 0.0);
  return kNewFrame;
}

// First step of IntensityImage::integrate, one thread per group: the point
// sums in point order, then the plane frame. A new frame takes its origin and
// size here, the pixels follow in update_pixels.
__global__ void refit_images(const Cell *cells, const DeviceGroup *groups,
                             uint32_t n, const IntensityRecord *records,
                             ImageHeader *headers, ImageFrame *frames,
                             uint32_t side, double pixel_size,
                             double resolution, double tolerance) {
  uint32_t gi = blockIdx.x * blockDim.x + threadIdx.x;
  if (gi >= n)
    return;
  const DeviceGroup g = groups[gi];
  ImageFrame f{kImageDone, 0, 0};
  int slot = cells[g.cell].image;
  if (slot < 0) {
    frames[gi] = f;
    return;
  }
  ImageHeader &h = headers[slot];
  double sum[3] = {h.sum[0], h.sum[1], h.sum[2]};
  double outer[6];
  for (int k = 0; k < 6; ++k)
    outer[k] = h.outer[k];
  for (uint32_t k = g.begin; k < g.end; ++k) {
    const double *p = records[k].p;
    for (int a = 0; a < 3; ++a)
      sum[a] += p[a];
    outer[0] += p[0] * p[0];
    outer[1] += p[0] * p[1];
    outer[2] += p[0] * p[2];
    outer[3] += p[1] * p[1];
    outer[4] += p[1] * p[2];
    outer[5] += p[2] * p[2];
  }
  for (int a = 0; a < 3; ++a)
    h.sum[a] = sum[a];
  for (int k = 0; k < 6; ++k)
    h.outer[k] = outer[k];
  h.count += g.end - g.begin;
  f.old_width = h.width;
  f.old_height = h.height;
  uint32_t new_size[2];
  double new_origin[3];
  f.mode = refit_image(h, g, pixel_size, resolution, tolerance, side,
                       new_size, new_origin);
  if (f.mode == kNewFrame) {
    for (int k = 0; k < 3; ++k)
      h.origin[k] = new_origin[k];
    h.width = new_size[0];
    h.height = new_size[1];
  }
  frames[gi] = f;
}

// The pixels of IntensityImage::integrate, one block of kImageThreads
// threads per group and one thread per pixel. The points of a pixel add up in
// scan order. Shared memory holds 30 bytes per pixel of the image side.
__global__ void __launch_bounds__(kImageThreads)
    update_pixels(const Cell *cells, const DeviceGroup *groups,
                  const IntensityRecord *records, const ImageHeader *headers,
                  const ImageFrame *frames, ImagePixels px, uint32_t side,
                  double pixel_size) {
  const ImageFrame f = frames[blockIdx.x];
  if (f.mode == kImageDone)
    return;
  const DeviceGroup g = groups[blockIdx.x];
  const int slot = cells[g.cell].image;
  const ImageHeader &h = headers[slot];
  const uint32_t tid = threadIdx.x;
  const uint32_t pixels = side * side;
  extern __shared__ float shared[];
  // The old pixels while the frame changes.
  float *old_w = shared, *old_iw = old_w + pixels, *old_i = old_iw + pixels;
  int *winner = reinterpret_cast<int *>(old_i + pixels);
  float *support = reinterpret_cast<float *>(winner + pixels);
  float *isupport = support + pixels, *weighted = isupport + pixels;
  int *chunk_pixel = reinterpret_cast<int *>(weighted + pixels);
  float *chunk_weight = reinterpret_cast<float *>(chunk_pixel + kImageThreads);
  float *chunk_intensity = chunk_weight + kImageThreads;
  unsigned char *changed =
      reinterpret_cast<unsigned char *>(chunk_intensity + kImageThreads);
  unsigned char *dilated = changed + pixels;

  float *weights = px.weights + size_t(slot) * pixels;
  float *iweights = px.intensity_weights + size_t(slot) * pixels;
  float *intensity = px.intensity + size_t(slot) * pixels;
  float *smoothed = px.smoothed + size_t(slot) * pixels;
  const double inv = 1.0 / pixel_size;
  const uint32_t width = h.width, height = h.height, n_px = width * height;
  for (uint32_t k = tid; k < pixels; k += kImageThreads)
    changed[k] = 0;
  if (f.mode == kNewFrame) {
    const uint32_t old_pixels = f.old_width * f.old_height;
    for (uint32_t k = tid; k < old_pixels; k += kImageThreads) {
      old_w[k] = weights[k];
      old_iw[k] = iweights[k];
      old_i[k] = intensity[k];
    }
    for (uint32_t k = tid; k < pixels; k += kImageThreads)
      winner[k] = -1;
    __syncthreads();
    for (uint32_t k = tid; k < pixels; k += kImageThreads) {
      weights[k] = 0;
      iweights[k] = 0;
      intensity[k] = 0;
      smoothed[k] = 0;
    }
    // Reproject the old pixels, lifted onto the old plane, into the new
    // frame. Where several land on one pixel, the last in raster order wins.
    for (uint32_t index = tid; index < old_pixels; index += kImageThreads) {
      if (old_w[index] == 0)
        continue;
      uint32_t i = index / f.old_width, j = index % f.old_width;
      double oc[3] = {j * pixel_size, i * pixel_size, 0}, world[3];
      for (int r = 0; r < 3; ++r)
        world[r] = ((h.previous_rotation[r] * oc[0] +
                     h.previous_rotation[3 + r] * oc[1]) +
                    h.previous_rotation[6 + r] * oc[2]) +
                   h.previous_origin[r];
      double c[3];
      to_camera(world, h.origin, h.rotation, c);
      double x = round(c[0] * inv), y = round(c[1] * inv);
      if (x < 0 || y < 0 || x >= width || y >= height)
        continue;
      atomicMax(&winner[uint32_t(y) * width + uint32_t(x)], int(index));
    }
    __syncthreads();
    for (uint32_t k = tid; k < n_px; k += kImageThreads) {
      int from = winner[k];
      if (from < 0)
        continue;
      weights[k] = old_w[from];
      iweights[k] = old_iw[from];
      intensity[k] = old_i[from];
      changed[k] = 1;
    }
  }
  // This scan's sums per pixel, then one update of each pixel mean. The
  // thread of a pixel adds its points in scan order.
  for (uint32_t k = tid; k < n_px; k += kImageThreads)
    support[k] = isupport[k] = weighted[k] = 0;
  __syncthreads();
  for (uint32_t begin = g.begin; begin < g.end; begin += kImageThreads) {
    uint32_t k = begin + tid;
    if (k < g.end) {
      double c[3];
      to_camera(records[k].p, h.origin, h.rotation, c);
      double x = round(c[0] * inv), y = round(c[1] * inv);
      int pixel = -1;
      if (!(x < 0 || y < 0 || x >= width || y >= height)) {
        pixel = int(uint32_t(y) * width + uint32_t(x));
        changed[pixel] = 1;
      }
      chunk_pixel[tid] = pixel;
      chunk_weight[tid] = records[k].weight;
      chunk_intensity[tid] = records[k].intensity;
    }
    __syncthreads();
    uint32_t staged = min(kImageThreads, g.end - begin);
    for (uint32_t q = 0; q < staged; ++q) {
      int pixel = chunk_pixel[q];
      if (pixel < 0 || uint32_t(pixel) % kImageThreads != tid)
        continue;
      float w = chunk_weight[q];
      support[pixel] += w;
      if (chunk_intensity[q] >= 0) {
        isupport[pixel] += w;
        weighted[pixel] += w * chunk_intensity[q];
      }
    }
    __syncthreads();
  }
  for (uint32_t k = tid; k < n_px; k += kImageThreads) {
    if (!changed[k] || support[k] == 0)
      continue;
    weights[k] += support[k];
    float old = iweights[k], total = old + isupport[k];
    if (total > 0) {
      intensity[k] = (intensity[k] * old + weighted[k]) / total;
      iweights[k] = total;
    }
  }
  __syncthreads();
  // Smooth the changed pixels and their observed neighbours.
  for (uint32_t k = tid; k < n_px; k += kImageThreads) {
    if (f.mode == kNewFrame) {
      dilated[k] = changed[k];
      continue;
    }
    uint32_t i = k / width, j = k % width;
    unsigned char near_change = 0;
    if (weights[k] > 0)
      for (uint32_t ii = i > 0 ? i - 1 : 0; ii <= min(i + 1, height - 1); ++ii)
        for (uint32_t jj = j > 0 ? j - 1 : 0; jj <= min(j + 1, width - 1); ++jj)
          near_change |= changed[ii * width + jj];
    dilated[k] = near_change;
  }
  __syncthreads();
  for (uint32_t k = tid; k < n_px; k += kImageThreads) {
    if (!dilated[k])
      continue;
    int i = int(k / width), j = int(k % width);
    float sum = 0, total = 0;
    for (int ki = 0; ki < 3; ++ki)
      for (int kj = 0; kj < 3; ++kj) {
        int ii = i - 1 + ki, jj = j - 1 + kj;
        if (ii < 0 || jj < 0 || ii >= int(height) || jj >= int(width))
          continue;
        int index = ii * int(width) + jj;
        if (weights[index] > 0) {
          sum += intensity[index] * kGauss[ki][kj];
          total += kGauss[ki][kj];
        }
      }
    if (total > 0)
      smoothed[k] = sum / total;
  }
}
// Shared memory of update_pixels for images of `side` pixels a side.
static size_t pixel_shared_bytes(uint32_t side) {
  return size_t(side) * side * (7 * sizeof(float) + 2) +
         kImageThreads * 3 * sizeof(float);
}

// Structure tensor of the smoothed image from central differences, one
// thread per group, summed in raster order.
__global__ void structure_tensors(const Cell *cells, const DeviceGroup *groups,
                                  uint32_t n, const ImageFrame *frames,
                                  ImageHeader *headers, ImagePixels px,
                                  uint32_t side) {
  uint32_t gi = blockIdx.x * blockDim.x + threadIdx.x;
  if (gi >= n || frames[gi].mode == kImageDone)
    return;
  int slot = cells[groups[gi].cell].image;
  ImageHeader &h = headers[slot];
  const uint32_t pixels = side * side, width = h.width, height = h.height;
  const float *weights = px.weights + size_t(slot) * pixels;
  const float *smoothed = px.smoothed + size_t(slot) * pixels;
  double sxx = 0, sxy = 0, syy = 0;
  for (uint32_t i = 1; i + 1 < height; ++i)
    for (uint32_t j = 1; j + 1 < width; ++j) {
      uint32_t k = i * width + j;
      if (!(weights[k] > 0 && weights[k - 1] > 0 && weights[k + 1] > 0 &&
            weights[k - width] > 0 && weights[k + width] > 0))
        continue;
      double gx = double(smoothed[k + 1]) - double(smoothed[k - 1]);
      double gy = double(smoothed[k + width]) - double(smoothed[k - width]);
      sxx += gx * gx;
      sxy += gx * gy;
      syy += gy * gy;
    }
  h.structure[0] = sxx;
  h.structure[1] = sxy;
  h.structure[2] = syy;
}

__device__ int image_slot(Level l, int3 key) {
  int index = lookup(l, key);
  return index < 0 ? -1 : l.cells[index].image;
}
// The view of the image of each kept group after the integration.
__global__ void group_views(const Cell *cells, const DeviceGroup *groups,
                            uint32_t n, const ImageHeader *headers,
                            IntensityView *out) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  IntensityView v{};
  int slot = cells[groups[i].cell].image;
  if (slot >= 0 && headers[slot].observed) {
    const ImageHeader &h = headers[slot];
    v.valid = 1;
    for (int k = 0; k < 9; ++k)
      v.rotation[k] = h.rotation[k];
    for (int k = 0; k < 3; ++k) {
      v.centroid[k] = h.centroid[k];
      v.structure[k] = h.structure[k];
    }
  }
  out[i] = v;
}

// Masked bilinear sample with central-difference gradients in pixels.
__device__ bool sample_value_and_gradient(const float *values,
                                          const float *weights, int width,
                                          int height, double x, double y,
                                          double *value, double *gx,
                                          double *gy) {
  int x0 = int(floor(x)), y0 = int(floor(y)), x1 = x0 + 1, y1 = y0 + 1;
  int max_x = width - 1, max_y = height - 1;
  if (x0 < 0 || y0 < 0 || x1 > max_x || y1 > max_y)
    return false;
  auto at = [&](int xx, int yy) { return yy * width + xx; };
  auto valid = [&](int xx, int yy) { return weights[at(xx, yy)] > 0 ? 1.0 : 0.0; };
  auto val = [&](int xx, int yy) { return double(values[at(xx, yy)]); };
  double dx = x - x0, dy = y - y0, dx1 = 1.0 - dx, dy1 = 1.0 - dy;
  double v00 = valid(x0, y0), v01 = valid(x1, y0), v10 = valid(x0, y1),
         v11 = valid(x1, y1);
  double w0 = dx1 * dy1 * v00, w1 = dx * dy1 * v01, w2 = dx1 * dy * v10,
         w3 = dx * dy * v11;
  double ws = ((w0 + w1) + w2) + w3;
  if (ws == 0.0)
    return false;
  *value = (((w0 * val(x0, y0) + w1 * val(x1, y0)) + w2 * val(x0, y1)) +
            w3 * val(x1, y1)) /
           ws;
  *gx = 0;
  *gy = 0;
  if (x0 >= 1 && x1 < max_x) {
    int xm = x0 - 1, xp = x1 + 1;
    double wm0 = dx1 * dy1 * valid(xm, y0), wm1 = dx * dy1 * v00,
           wm2 = dx1 * dy * valid(xm, y1), wm3 = dx * dy * v10;
    double wp0 = dx1 * dy1 * v01, wp1 = dx * dy1 * valid(xp, y0),
           wp2 = dx1 * dy * v11, wp3 = dx * dy * valid(xp, y1);
    double wms = ((wm0 + wm1) + wm2) + wm3, wps = ((wp0 + wp1) + wp2) + wp3;
    if (wms > 0.0 && wps > 0.0) {
      double vm = (((wm0 * val(xm, y0) + wm1 * val(x0, y0)) + wm2 * val(xm, y1)) +
                   wm3 * val(x0, y1)) /
                  wms;
      double vp = (((wp0 * val(x1, y0) + wp1 * val(xp, y0)) + wp2 * val(x1, y1)) +
                   wp3 * val(xp, y1)) /
                  wps;
      *gx = 0.5 * (vp - vm);
    }
  }
  if (y0 >= 1 && y1 < max_y) {
    int ym = y0 - 1, yp = y1 + 1;
    double wm0 = dx1 * dy1 * valid(x0, ym), wm1 = dx * dy1 * valid(x1, ym),
           wm2 = dx1 * dy * v00, wm3 = dx * dy * v01;
    double wp0 = dx1 * dy1 * v10, wp1 = dx * dy1 * v11,
           wp2 = dx1 * dy * valid(x0, yp), wp3 = dx * dy * valid(x1, yp);
    double wms = ((wm0 + wm1) + wm2) + wm3, wps = ((wp0 + wp1) + wp2) + wp3;
    if (wms > 0.0 && wps > 0.0) {
      double vm = (((wm0 * val(x0, ym) + wm1 * val(x1, ym)) + wm2 * val(x0, y0)) +
                   wm3 * val(x1, y0)) /
                  wms;
      double vp = (((wp0 * val(x0, y1) + wp1 * val(x1, y1)) + wp2 * val(x0, yp)) +
                   wp3 * val(x1, yp)) /
                  wps;
      *gy = 0.5 * (vp - vm);
    }
  }
  return true;
}

// The weighted photometric row of each sample, as IntensityImage::weighted_row.
__global__ void photometric_rows(Level l, const IntensitySample *samples,
                                 uint32_t n, Pose pose, double resolution,
                                 const ImageHeader *headers, ImagePixels px,
                                 uint32_t side, double pixel_size,
                                 double weight, double huber,
                                 IntensityRow *out) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  IntensityRow row{};
  out[i] = row;
  double p[3];
  rotate(pose, samples[i].x, samples[i].y, samples[i].z, p);
  double inverse = 1.0 / resolution;
  int3 key = make_int3(int(floor(p[0] * inverse)), int(floor(p[1] * inverse)),
                       int(floor(p[2] * inverse)));
  int slot = image_slot(l, key);
  if (slot < 0 || !headers[slot].observed) {
    // The neighbour whose centroid lies closest, as IVoxHashMap::image_near.
    const int offsets[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0},
                               {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    double best = INFINITY;
    slot = -1;
    for (int k = 0; k < 6; ++k) {
      int s = image_slot(l, make_int3(key.x + offsets[k][0], key.y + offsets[k][1],
                                      key.z + offsets[k][2]));
      if (s < 0 || !headers[s].observed)
        continue;
      const double *c = headers[s].centroid;
      double d0 = p[0] - c[0], d1 = p[1] - c[1], d2 = p[2] - c[2];
      double distance = (d0 * d0 + d1 * d1) + d2 * d2;
      if (slot < 0 || distance <= best) {
        best = distance;
        slot = s;
      }
    }
    if (slot < 0)
      return;
  }
  const ImageHeader &h = headers[slot];
  double inv = 1.0 / pixel_size, c[3];
  double d[3] = {p[0] - h.origin[0], p[1] - h.origin[1], p[2] - h.origin[2]};
  for (int r = 0; r < 3; ++r)
    c[r] = (h.rotation[3 * r] * d[0] + h.rotation[3 * r + 1] * d[1]) +
           h.rotation[3 * r + 2] * d[2];
  uint32_t pixels = side * side;
  double value, gx, gy;
  if (!sample_value_and_gradient(px.smoothed + size_t(slot) * pixels,
                                 px.weights + size_t(slot) * pixels,
                                 int(h.width), int(h.height), c[0] * inv,
                                 c[1] * inv, &value, &gx, &gy))
    return;
  double residual = (double(samples[i].intensity) - value) * weight;
  double w = sqrt(huber / fmax(fabs(residual), huber));
  row.valid = 1;
  row.residual = residual * w;
  for (int k = 0; k < 3; ++k)
    row.gradient[k] =
        -((h.rotation[k] * gx + h.rotation[3 + k] * gy) * inv) * (weight * w);
  out[i] = row;
}

} // namespace mr

bool multiresolution_active_impl() { return mr::state != nullptr; }
void init_multiresolution_impl(uint32_t capacity, float base,
                               float sensitivity) {
  assert(!mr::state && capacity >= 4 && std::isfinite(base) && base > 0);
  mr::state = new mr::State();
  auto &s = *mr::state;
  s.capacity = capacity;
  s.base = base;
  s.sensitivity = sensitivity;
  s.counters.reserve(1);
  s.refit_count.reserve(1);
  s.selected.reserve(1);
  MR_CHECK(cudaMallocHost(&s.selected_host, sizeof(uint32_t)));
  for (int i = 0; i < 4; ++i) {
    auto &l = s.level[i];
    l.budget = capacity / 4 + uint32_t(i < int(capacity % 4));
    l.cells.reserve(l.budget);
    l.cells_next.reserve(l.budget);
    l.fits.reserve(l.budget);
    l.fits_next.reserve(l.budget);
    l.dirty.reserve(l.budget);
    // Power-of-two tables avoid integer division on every neighborhood probe.
    l.table_n = 1;
    while (l.table_n < 2 * l.budget)
      l.table_n *= 2;
    l.table.reserve(l.table_n);
    l.table_next.reserve(l.table_n);
    MR_CHECK(cudaMemset(l.table.p, 255, size_t(l.table_n) * sizeof(int4)));
    // State 0 belongs to version 0, which is never current: all slots empty.
    l.miss_n = l.table_n;
    l.miss.reserve(l.miss_n);
    MR_CHECK(cudaMemset(l.miss.p, 0, size_t(l.miss_n) * sizeof(mr::MissSlot)));
  }
}
void add_multiresolution_impl(cudaStream_t stream, Point *points, uint32_t n,
                              Pose pose, uint32_t scan) {
  if (!n)
    return;
  using namespace mr;
  auto &s = *state;

  s.samples.reserve(n);
  s.scratch.reserve(n);
  s.batches.reserve(n);
  s.parents.reserve(n);
  transform_samples<<<blocks(n), 256, 0, stream>>>(points, n, pose,
                                                   s.base * .5f, s.samples.p);
  stable_sort(stream, s.samples.p, n, SampleLess{});
  scan_cells<<<blocks(n), 256, 0, stream>>>(s.samples.p, n, scan,
                                            s.scratch.p);
  uint32_t batches =
      select_if(stream, s.scratch.p, s.batches.p, n, ValidCell{});
  // No cells means no valid samples. The map stays as it is.
  if (!batches)
    return;
  for (int i = 0; i < 4; ++i) {
    if (i) {
      parent_keys<<<blocks(batches), 256, 0, stream>>>(s.batches.p, batches);
      stable_sort(stream, s.batches.p, batches, CellLess{});
      combine<<<blocks(batches), 256, 0, stream>>>(
          s.batches.p, batches, s.parents.p, false, s.sensitivity);
      batches =
          select_if(stream, s.parents.p, s.batches.p, batches, ValidCell{});
    }
    auto &l = s.level[i];
    uint32_t total = l.n + batches;
    s.scratch.reserve(total);
    s.merged.reserve(total);

    // Both inputs are key-sorted, so one pass merges and updates them.
    if (total)
      merge_update_cells<<<blocks(total), 256, 0, stream>>>(
          l.cells.p, l.n, s.batches.p, batches, s.merged.p, s.sensitivity);
    // The surviving cells go straight to the next level. Evictions compact
    // them once more into scratch, which then becomes the next level.
    l.cells_next.reserve(total);
    uint32_t count =
        select_if(stream, s.merged.p, l.cells_next.p, total, ValidCell{});
    uint32_t excess = count > l.budget ? count - l.budget : 0;
    uint32_t n_next = count - excess;
    if (excess) {
      // Rank compact keys instead of whole cells, then drop the evicted cells
      // with an order-preserving compaction: the merge is already key-sorted,
      // so no second sort is needed.
      s.evict.reserve(count);
      s.evicted.reserve(count);
      s.evicted_cells.reserve(excess);
      rank_eviction_candidates(stream, l.cells_next.p, count, excess, scan);
      MR_CHECK(cudaMemsetAsync(s.evicted.p, 0, count, stream));
      flag_evicted<<<blocks(excess), 256, 0, stream>>>(
          s.evict.p, excess, l.cells_next.p, s.evicted.p, s.evicted_cells.p);
      if (i == 1 && mr::intensity != nullptr) {
        // Evicted cells free their images.
        std::vector<Cell> gone(excess);
        MR_CHECK(cudaMemcpyAsync(gone.data(), s.evicted_cells.p,
                                 excess * sizeof(Cell), cudaMemcpyDeviceToHost,
                                 stream));
        MR_CHECK(pelorus_wait_stream(stream));
        for (auto &c : gone)
          if (c.image >= 0)
            s.freed.push_back(c.image);
      }
      compact_flagged_if(stream, l.cells_next.p, s.evicted.p, s.scratch.p,
                         count, NotFlagged{}, n_next);
      l.cells_next.swap(s.scratch);
    }
    Level prev = view(i), next = view_next(i, n_next);
    MR_CHECK(cudaMemsetAsync(next.table, 255, next.table_n * sizeof(int4),
                             stream));
    if (n_next)
      index_cells<<<blocks(n_next), 256, 0, stream>>>(next);
    // Only fits next to this scan's updates, insertions and evictions change.
    MR_CHECK(cudaMemsetAsync(l.dirty.p, 0, n_next, stream));
    if (batches && n_next)
      mark_dirty<<<blocks(batches), 256, 0, stream>>>(s.batches.p, batches,
                                                      next, l.dirty.p);
    if (excess && n_next)
      mark_dirty<<<blocks(excess), 256, 0, stream>>>(s.evicted_cells.p, excess, next,
                                                     l.dirty.p);
    if (n_next) {
      s.refit.reserve(n_next);
      MR_CHECK(cudaMemsetAsync(s.refit_count.p, 0, sizeof(uint32_t), stream));
      carry_fits<<<blocks(n_next), 256, 0, stream>>>(
          prev, next, l.dirty.p, s.refit.p, s.refit_count.p);
      refit_cells<<<blocks(n_next), 256, 0, stream>>>(next, s.refit.p,
                                                      s.refit_count.p, s.base);
    }
    l.cells.swap(l.cells_next);
    l.fits.swap(l.fits_next);
    l.table.swap(l.table_next);
    l.n = n_next;
  }
  MR_CHECK(cudaGetLastError());
  MR_CHECK(pelorus_wait_stream(stream));
  // The map changed, so cached fits of absent cells are stale.
  ++s.version;
}
uint32_t planes_multiresolution_impl(cudaStream_t stream, Point *cloud,
                                     uint32_t n, Pose ext, Pose pose,
                                     PointNormal *out) {
  if (!n)
    return 0;
  using namespace mr;
  auto &s = *state;
  s.planes.reserve(n);
  s.flags.reserve(n);
  uint32_t work_cap = 4 * n;
  s.work.reserve(work_cap);
  MR_CHECK(cudaMemsetAsync(s.counters.p, 0, sizeof(uint32_t), stream));
  collect_misses<<<blocks(n), 256, 0, stream>>>(
      cloud, n, ext, pose, view(0), view(1), view(2), view(3), s.version,
      s.work.p, work_cap, s.counters.p);
  compute_misses<<<blocks(work_cap), 256, 0, stream>>>(
      s.work.p, s.counters.p, work_cap, view(0), view(1), view(2), view(3),
      s.base, s.version);
  query<<<blocks(n), 256, 0, stream>>>(cloud, n, ext, pose, view(0), view(1),
                                       view(2), view(3), s.base, s.version,
                                       s.planes.p, s.flags.p);
  uint32_t count =
      select_flagged_if(stream, s.planes.p, s.flags.p, out, n, Flag{});
  MR_CHECK(cudaGetLastError());
  return count;
}
uint32_t multiresolution_capacity_impl() {
  return mr::state ? mr::state->capacity : 0;
}
uint32_t multiresolution_size_impl() {
  if (!mr::state)
    return 0;
  uint32_t n = 0;
  for (auto &l : mr::state->level)
    n += l.n;
  return n;
}
void get_multiresolution_impl(Point *points, uint32_t *size) {
  uint32_t total = 0;
  for (int level = 0; level < 4; ++level) {
    auto &l = mr::state->level[level];
    if (!l.n)
      continue;
    std::vector<mr::Cell> cells(l.n);
    MR_CHECK(cudaMemcpy(cells.data(), l.cells.p, l.n * sizeof(mr::Cell),
                        cudaMemcpyDeviceToHost));
    for (uint32_t i = 0; i < l.n; ++i) {
      Point p{};
      p.x = cells[i].d.mean[0];
      p.y = cells[i].d.mean[1];
      p.z = cells[i].d.mean[2];
      // Resolution level this cell lives at, and the scan it was last
      // touched on, stashed in the otherwise-unused intensity/time slots so
      // callers that only want geometry can ignore them.
      p.i = float(level);
      p.t = float(cells[i].d.scan);
      points[total++] = p;
    }
  }
  *size = total;
}
uint32_t rank_eviction_for_test_impl(cudaStream_t stream, const int32_t *keys,
                                     const uint32_t *scans,
                                     const uint64_t *counts, uint32_t n,
                                     uint32_t excess, uint32_t scan,
                                     uint32_t *ranked) {
  using namespace mr;
  if (state == nullptr || n == 0)
    return 0;
  std::vector<Cell> host(n);
  for (uint32_t i = 0; i < n; ++i) {
    host[i] = Cell{};
    host[i].key = make_int3(keys[3 * i], keys[3 * i + 1], keys[3 * i + 2]);
    host[i].d.scan = scans[i];
    host[i].d.count = counts[i];
    host[i].image = -1;
  }
  auto &s = *state;
  s.scratch.reserve(n);
  MR_CHECK(cudaMemcpyAsync(s.scratch.p, host.data(), n * sizeof(Cell),
                          cudaMemcpyHostToDevice, stream));
  const uint32_t candidates =
      rank_eviction_candidates(stream, s.scratch.p, n, excess, scan);
  std::vector<EvictKey> ranked_keys(candidates);
  MR_CHECK(cudaMemcpyAsync(ranked_keys.data(), s.evict.p,
                          candidates * sizeof(EvictKey), cudaMemcpyDeviceToHost,
                          stream));
  MR_CHECK(pelorus_wait_stream(stream));
  for (uint32_t i = 0; i < candidates; ++i)
    ranked[i] = ranked_keys[i].index;
  return candidates;
}
void cleanup_multiresolution_impl() {
  delete mr::intensity;
  mr::intensity = nullptr;
  delete mr::state;
  mr::state = nullptr;
}

bool intensity_active_impl() { return mr::intensity != nullptr; }
void intensity_init_impl(uint32_t max_images, uint32_t side, double pixel_size,
                         double tolerance) {
  using namespace mr;
  assert(state && side * side <= kMaxPixels);
  // A new pool starts empty, also when the map is reused.
  delete intensity;
  intensity = new IntensityState();
  auto &t = *intensity;
  t.max_images = max_images;
  t.side = side;
  t.pixel_size = pixel_size;
  t.tolerance = tolerance;
  size_t pixels = size_t(max_images) * side * side;
  t.headers.reserve(max_images);
  t.weights.reserve(pixels);
  t.intensity_weights.reserve(pixels);
  t.intensity.reserve(pixels);
  t.smoothed.reserve(pixels);
  t.evicted_flags.reserve(max_images);
  t.counts.reserve(kCounts);
  t.count_host.reserve(1);
}

namespace mr {
// Order-preserving compaction of the items whose flag `op` keeps. The count
// stays on the device, so nothing waits.
template <class In, class Flags, class Out, class Op>
static void select_flagged_async(cudaStream_t stream, In in, Flags flags,
                                 Out out, uint32_t *count, uint32_t n, Op op) {
  cub_call([&](void *temp, size_t &bytes) {
    return cub::DeviceSelect::FlaggedIf(temp, bytes, in, flags, out, count, n,
                                        op, stream);
  });
}
// Read a device count and the items it counts. One wait in the common case:
// the first copy takes as many items as `hint` guesses from the last call.
template <class T>
static uint32_t read_counted(cudaStream_t stream, const uint32_t *count,
                             const T *items, uint32_t limit, uint32_t &hint,
                             Pinned<T> &host, T *out, uint32_t capacity) {
  auto &t = *intensity;
  host.reserve(limit);
  uint32_t guess = hint < limit ? hint : limit;
  MR_CHECK(cudaMemcpyAsync(t.count_host.p, count, sizeof(uint32_t),
                           cudaMemcpyDeviceToHost, stream));
  if (guess)
    MR_CHECK(cudaMemcpyAsync(host.p, items, guess * sizeof(T),
                             cudaMemcpyDeviceToHost, stream));
  MR_CHECK(pelorus_wait_stream(stream));
  uint32_t n = *t.count_host.p;
  if (n > guess) {
    MR_CHECK(cudaMemcpyAsync(host.p + guess, items + guess,
                             (n - guess) * sizeof(T), cudaMemcpyDeviceToHost,
                             stream));
    MR_CHECK(pelorus_wait_stream(stream));
  }
  hint = n + n / 4 + 64;
  uint32_t written = n < capacity ? n : capacity;
  if (written)
    memcpy(out, host.p, written * sizeof(T));
  return n;
}
} // namespace mr

uint32_t intensity_upload_impl(cudaStream_t stream, const Point *points,
                               uint32_t n, ScanNormalization normalization) {
  using namespace mr;
  auto &t = *intensity;
  t.n_points = n;
  if (!n)
    return 1;
  t.staged.reserve(n);
  memcpy(t.staged.p, points, size_t(n) * sizeof(Point));
  t.points.reserve(n);
  MR_CHECK(cudaMemcpyAsync(t.points.p, t.staged.p, size_t(n) * sizeof(Point),
                           cudaMemcpyHostToDevice, stream));
  if (normalization.mode != 0)
    scan_normalize_impl(stream, t.points.p, n, normalization);
  return 1;
}
uint32_t intensity_scan_impl(cudaStream_t stream, Point *out,
                             uint32_t capacity) {
  using namespace mr;
  auto &t = *intensity;
  uint32_t n = t.n_points < capacity ? t.n_points : capacity;
  if (n) {
    MR_CHECK(cudaMemcpyAsync(out, t.points.p, size_t(n) * sizeof(Point),
                             cudaMemcpyDeviceToHost, stream));
    MR_CHECK(pelorus_wait_stream(stream));
  }
  return t.n_points;
}
uint32_t intensity_downsample_impl(cudaStream_t stream, double step,
                                   Pose pose, double inverse,
                                   IntensityDown *out, uint32_t capacity) {
  using namespace mr;
  auto &t = *intensity;
  uint32_t n = t.n_points;
  if (!n)
    return 0;
  t.down.reserve(n);
  t.keep.reserve(n);
  t.indices.reserve(n);
  t.down_indices.reserve(n);
  t.down_out.reserve(n);
  down_entries<<<blocks(n), 256, 0, stream>>>(t.points.p, n, step, t.down.p);
  stable_sort(stream, t.down.p, n, DownLess{});
  down_heads<<<blocks(n), 256, 0, stream>>>(t.down.p, n, t.keep.p);
  iota<<<blocks(n), 256, 0, stream>>>(t.indices.p, n);
  select_flagged_async(stream, t.indices.p, t.keep.p, t.down_indices.p,
                       t.counts.p + kDownsampled, n, Flag{});
  // In image-level cell order, by index inside a cell.
  down_cells<<<blocks(n), 256, 0, stream>>>(t.points.p, t.down_indices.p,
                                            t.counts.p, n, pose, inverse,
                                            t.down.p);
  stable_sort(stream, t.down.p, n, DownLess{});
  down_emit<<<blocks(n), 256, 0, stream>>>(t.down.p, t.points.p, n,
                                           t.down_out.p);
  MR_CHECK(cudaGetLastError());
  return read_counted(stream, t.counts.p + kDownsampled, t.down_out.p, n,
                      t.down_hint, t.down_out_host, out, capacity);
}
uint32_t intensity_groups_impl(cudaStream_t stream, Pose pose,
                               IntensityGroup *out, uint32_t capacity) {
  using namespace mr;
  auto &t = *intensity;
  t.n_groups = 0;
  uint32_t n = t.n_points;
  if (!n)
    return 0;
  t.records.reserve(n);
  t.flags.reserve(n);
  t.keep.reserve(n);
  t.indices.reserve(n);
  t.heads.reserve(n);
  t.groups.reserve(n);
  t.kept_groups.reserve(n);
  t.group_summaries.reserve(n);
  MR_CHECK(cudaMemsetAsync(t.counts.p, 0, kCounts * sizeof(uint32_t), stream));
  Level l = view(1);
  intensity_records<<<blocks(n), 256, 0, stream>>>(t.points.p, n, pose,
                                                   l.resolution, t.records.p);
  // Stable, so the points of a cell keep their scan order.
  stable_sort(stream, t.records.p, n, RecordLess{});
  record_heads<<<blocks(n), 256, 0, stream>>>(t.records.p, n, t.flags.p,
                                              t.indices.p, t.counts.p);
  select_flagged_async(stream, t.indices.p, t.flags.p, t.heads.p,
                       t.counts.p + kHeads, n, Flag{});
  record_groups<<<blocks(n), 256, 0, stream>>>(
      t.records.p, t.heads.p, t.counts.p, n, l, t.groups.p, t.keep.p);
  select_flagged_async(stream, t.groups.p, t.keep.p, t.kept_groups.p,
                       t.counts.p + kKeptGroups, n, Flag{});
  summarize_groups<<<blocks(n), 256, 0, stream>>>(t.kept_groups.p, t.counts.p,
                                                  n, t.group_summaries.p);
  MR_CHECK(cudaGetLastError());
  t.n_groups = read_counted(stream, t.counts.p + kKeptGroups,
                            t.group_summaries.p, n, t.groups_hint,
                            t.group_summaries_host, out, capacity);
  return t.n_groups;
}
void intensity_apply_impl(cudaStream_t stream, const uint32_t *evicted,
                          uint32_t n_evicted, const IntensityAssign *assigned,
                          uint32_t n_assigned) {
  using namespace mr;
  auto &t = *intensity;
  Level l = view(1);
  ImagePixels px{t.weights.p, t.intensity_weights.p, t.intensity.p,
                 t.smoothed.p};
  uint32_t pixels = t.side * t.side;
  if (n_evicted) {
    t.evicted.reserve(n_evicted);
    t.evicted_host.reserve(n_evicted);
    memcpy(t.evicted_host.p, evicted, n_evicted * sizeof(uint32_t));
    MR_CHECK(cudaMemcpyAsync(t.evicted.p, t.evicted_host.p,
                             n_evicted * sizeof(uint32_t),
                             cudaMemcpyHostToDevice, stream));
    MR_CHECK(cudaMemsetAsync(t.evicted_flags.p, 0, t.max_images, stream));
    flag_slots<<<blocks(n_evicted), 256, 0, stream>>>(t.evicted.p, n_evicted,
                                                      t.evicted_flags.p);
    if (l.n)
      clear_evicted_images<<<blocks(l.n), 256, 0, stream>>>(
          l.cells, l.n, t.evicted_flags.p);
  }
  if (n_assigned) {
    t.assigned.reserve(n_assigned);
    t.assigned_host.reserve(n_assigned);
    memcpy(t.assigned_host.p, assigned, n_assigned * sizeof(IntensityAssign));
    MR_CHECK(cudaMemcpyAsync(t.assigned.p, t.assigned_host.p,
                             n_assigned * sizeof(IntensityAssign),
                             cudaMemcpyHostToDevice, stream));
    assign_images<<<n_assigned, 256, 0, stream>>>(
        l.cells, t.kept_groups.p, t.assigned.p, t.headers.p, px, pixels);
  }
  t.n_views = t.n_groups;
  if (t.n_groups) {
    t.frames.reserve(t.n_groups);
    refit_images<<<blocks(t.n_groups), 256, 0, stream>>>(
        l.cells, t.kept_groups.p, t.n_groups, t.records.p, t.headers.p,
        t.frames.p, t.side, t.pixel_size, double(l.resolution), t.tolerance);
    update_pixels<<<t.n_groups, kImageThreads, pixel_shared_bytes(t.side),
                    stream>>>(l.cells, t.kept_groups.p, t.records.p,
                              t.headers.p, t.frames.p, px, t.side,
                              t.pixel_size);
    structure_tensors<<<blocks(t.n_groups), 256, 0, stream>>>(
        l.cells, t.kept_groups.p, t.n_groups, t.frames.p, t.headers.p, px,
        t.side);
    // The host caches the views of the updated images. The copy completes
    // while the host goes on, intensity_take_views waits for it.
    t.views.reserve(t.n_groups);
    t.views_host.reserve(t.n_groups);
    group_views<<<blocks(t.n_groups), 256, 0, stream>>>(
        l.cells, t.kept_groups.p, t.n_groups, t.headers.p, t.views.p);
    MR_CHECK(cudaMemcpyAsync(t.views_host.p, t.views.p,
                             t.n_groups * sizeof(IntensityView),
                             cudaMemcpyDeviceToHost, stream));
  }
  MR_CHECK(cudaGetLastError());
}
uint32_t intensity_take_views_impl(cudaStream_t stream, IntensityView *out,
                                   uint32_t capacity) {
  auto &t = *mr::intensity;
  uint32_t n = t.n_views;
  t.n_views = 0;
  if (!n)
    return 0;
  MR_CHECK(pelorus_wait_stream(stream));
  uint32_t written = n < capacity ? n : capacity;
  memcpy(out, t.views_host.p, written * sizeof(IntensityView));
  return n;
}
uint32_t intensity_take_freed_impl(uint32_t *out, uint32_t capacity) {
  auto &freed = mr::state->freed;
  uint32_t n = uint32_t(freed.size()) < capacity ? uint32_t(freed.size())
                                                 : capacity;
  for (uint32_t i = 0; i < n; ++i)
    out[i] = uint32_t(freed[i]);
  freed.erase(freed.begin(), freed.begin() + n);
  return n;
}
void intensity_samples_impl(cudaStream_t stream,
                            const IntensitySample *samples, uint32_t n) {
  using namespace mr;
  auto &t = *intensity;
  t.n_samples = n;
  if (!n)
    return;
  t.samples.reserve(n);
  t.samples_host.reserve(n);
  memcpy(t.samples_host.p, samples, n * sizeof(IntensitySample));
  MR_CHECK(cudaMemcpyAsync(t.samples.p, t.samples_host.p,
                           n * sizeof(IntensitySample), cudaMemcpyHostToDevice,
                           stream));
}
void intensity_rows_impl(cudaStream_t stream, uint32_t n, Pose pose,
                         double weight, double huber, IntensityRow *out) {
  using namespace mr;
  auto &t = *intensity;
  assert(n == t.n_samples);
  if (!n)
    return;
  t.rows.reserve(n);
  t.rows_host.reserve(n);
  Level l = view(1);
  ImagePixels px{t.weights.p, t.intensity_weights.p, t.intensity.p,
                 t.smoothed.p};
  photometric_rows<<<blocks(n), 256, 0, stream>>>(
      l, t.samples.p, n, pose, double(l.resolution), t.headers.p, px, t.side,
      t.pixel_size, weight, huber, t.rows.p);
  MR_CHECK(cudaMemcpyAsync(t.rows_host.p, t.rows.p, n * sizeof(IntensityRow),
                           cudaMemcpyDeviceToHost, stream));
  MR_CHECK(pelorus_wait_stream(stream));
  memcpy(out, t.rows_host.p, n * sizeof(IntensityRow));
}
void intensity_cleanup_impl() {
  delete mr::intensity;
  mr::intensity = nullptr;
}
