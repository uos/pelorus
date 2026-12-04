#include <core/cuda_debug.cuh>
#include <core/memory_cuda.cuh>
#include <core/stream_context_guard.cuh>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <lib.h>

namespace {

constexpr uint32_t SIDE = 20;
constexpr uint32_t PIXELS_PER_TILE = SIDE * SIDE;
constexpr uint32_t WEIGHT_MASK = 127;
constexpr uint32_t SUPPORTED = 128;
constexpr uint32_t BLOCK_SIZE = 128;

struct Pixel {
  float height;
  uint32_t state;
  uint32_t last_scan;
};

struct CachedPixel {
  float height;
  uint32_t supported;
};

struct Tile {
  uint32_t slot, start, end, reset;
  float4 center;
  float4 axes[3];
};

struct Query {
  float x, y, z;
  uint32_t slot;
};

static_assert(sizeof(Tile) == 80 && sizeof(Query) == 16);
static_assert(sizeof(CachedPixel) == 8 && sizeof(float4) == 16);

__device__ float project(float3 p, float4 axis) {
  return p.x * axis.x + p.y * axis.y + p.z * axis.z;
}

__global__ void update_pixels(Pixel *pixels, CachedPixel *cache,
                              const Tile *tiles, uint32_t count,
                              const float4 *points, uint32_t scan) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count)
    return;
  const Tile tile = tiles[index];
  const uint32_t start = tile.slot * PIXELS_PER_TILE;
  if (tile.reset) {
    for (uint32_t i = start; i < start + PIXELS_PER_TILE; ++i) {
      pixels[i] = {};
      if (cache)
        cache[i] = {};
    }
  }

  // A single writer per tile preserves the CPU's observation order.
  for (uint32_t i = tile.start; i < tile.end; ++i) {
    const float4 world = points[i];
    const float3 p =
        make_float3(world.x - tile.center.x, world.y - tile.center.y,
                    world.z - tile.center.z);
    const float x = __fdiv_rn(project(p, tile.axes[0]), 0.05f) + SIDE * 0.5f;
    const float y = __fdiv_rn(project(p, tile.axes[1]), 0.05f) + SIDE * 0.5f;
    if (!(x >= 0 && y >= 0 && x < SIDE && y < SIDE))
      continue;
    const uint32_t id = start + uint32_t(x) * SIDE + uint32_t(y);
    Pixel pixel = pixels[id];
    uint32_t weight = pixel.state & WEIGHT_MASK;
    uint32_t supported = pixel.state & SUPPORTED;
    if (weight != 0 && pixel.last_scan != scan)
      supported = SUPPORTED;
    weight = min(weight + 1, 64u);
    pixel.state = weight | supported;
    pixel.last_scan = scan;
    pixel.height +=
        __fdiv_rn(project(p, tile.axes[2]) - pixel.height, float(weight));
    pixels[id] = pixel;
    if (cache)
      cache[id] = {pixel.height, supported};
  }
}

__global__ void query_pixels(const Pixel *pixels, uint32_t slots,
                             const Query *queries, uint32_t count,
                             float4 *results) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count)
    return;
  const Query q = queries[index];
  results[index] = {};
  if (q.slot >= slots ||
      !(q.x >= 0 && q.y >= 0 && q.x < SIDE - 1 && q.y < SIDE - 1))
    return;

  const uint32_t i = uint32_t(q.x), j = uint32_t(q.y);
  const uint32_t start = q.slot * PIXELS_PER_TILE + i * SIDE + j;
  const Pixel a = pixels[start];
  const Pixel b = pixels[start + SIDE];
  const Pixel c = pixels[start + 1];
  const Pixel d = pixels[start + SIDE + 1];
  if (!(a.state & b.state & c.state & d.state & SUPPORTED))
    return;

  const float u = q.x - float(i), v = q.y - float(j);
  const float left = a.height + v * (c.height - a.height);
  const float right = b.height + v * (d.height - b.height);
  const float height = left + u * (right - left);
  const float du = __fdiv_rn(right - left, 0.05f);
  const float dv = __fdiv_rn(
      (1.0f - u) * (c.height - a.height) + u * (d.height - b.height), 0.05f);
  const float residual = q.z - height;
  if (fabsf(residual) > 0.08f || du * du + dv * dv > 1.0f)
    return;
  results[index] = {residual, -du, -dv, 1.0f};
}

template <typename T> struct TransferBuffer {
  rmagine::Memory<T, rmagine::RAM_CUDA> host;
  rmagine::Memory<T, rmagine::VRAM_CUDA> device;

  void reserve(size_t count) {
    if (device.size() >= count)
      return;
    size_t capacity = 1;
    while (capacity < count)
      capacity *= 2;
    device.resize(capacity);
    host.resize(capacity);
  }

  void upload(const void *src, size_t count, cudaStream_t stream) {
    if (!count)
      return;
    reserve(count);
    const size_t bytes = count * sizeof(T);
    std::memcpy(host.raw(), src, bytes);
    RM_CUDA_CHECK(cudaMemcpyAsync(device.raw(), host.raw(), bytes,
                                  cudaMemcpyHostToDevice, stream));
  }
};

struct HeightGrid {
  uint32_t slots;
  bool pending = false;
  rmagine::Memory<Pixel, rmagine::VRAM_CUDA> pixels;
  rmagine::Memory<CachedPixel, rmagine::RAM_CUDA> cache;
  CachedPixel *device_cache = nullptr;
  TransferBuffer<Tile> tiles;
  TransferBuffer<float4> points;
  TransferBuffer<Query> queries;
  TransferBuffer<float4> results;

  HeightGrid(uint32_t slots, bool host_queries, cudaStream_t stream)
      : slots(slots), pixels(size_t(slots) * PIXELS_PER_TILE) {
    if (host_queries) {
      cache.resize(pixels.size());
      std::memset(cache.raw(), 0, cache.size() * sizeof(CachedPixel));
      RM_CUDA_CHECK(cudaHostGetDevicePointer(&device_cache, cache.raw(), 0));
    }
    RM_CUDA_CHECK(cudaMemsetAsync(pixels.raw(), 0,
                                  pixels.size() * sizeof(Pixel), stream));
    pending = true;
  }

  void wait(cudaStream_t stream) {
    if (!pending)
      return;
    RM_CUDA_CHECK(cudaStreamSynchronize(stream));
    pending = false;
  }
};

template <typename Call> auto checked_cuda(Call call) {
  try {
    return call();
  } catch (const std::exception &error) {
    std::fprintf(stderr, "CUDA height grid: %s\n", error.what());
    std::abort();
  }
}

} // namespace

extern "C" {

void *cupcl_create_height_grid(void *stream, uint32_t slots,
                               bool host_queries) {
  return checked_cuda([&] {
    auto *owner = static_cast<rmagine::CudaStream *>(stream);
    StreamContextGuard current(owner);
    return new HeightGrid(slots, host_queries, owner->handle());
  });
}

void cupcl_destroy_height_grid(void *stream, void *grid) {
  checked_cuda([&] {
    auto *owner = static_cast<rmagine::CudaStream *>(stream);
    StreamContextGuard current(owner);
    auto *map = static_cast<HeightGrid *>(grid);
    map->wait(owner->handle());
    delete map;
  });
}

void cupcl_update_height_grid(void *stream, void *grid, const void *tiles,
                              uint32_t tile_count, const void *points,
                              uint32_t point_count, uint32_t scan) {
  checked_cuda([&] {
    auto *owner = static_cast<rmagine::CudaStream *>(stream);
    StreamContextGuard current(owner);
    const cudaStream_t queue = owner->handle();
    auto &map = *static_cast<HeightGrid *>(grid);
    map.wait(queue);
    map.tiles.upload(tiles, tile_count, queue);
    map.points.upload(points, point_count, queue);
    update_pixels<<<(tile_count + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0,
                    queue>>>(map.pixels.raw(), map.device_cache,
                             map.tiles.device.raw(), tile_count,
                             map.points.device.raw(), scan);
    RM_CUDA_CHECK(cudaGetLastError());
    map.pending = true;
  });
}

const void *cupcl_height_grid_host_pixels(void *stream, void *grid) {
  return checked_cuda([&] {
    auto *owner = static_cast<rmagine::CudaStream *>(stream);
    StreamContextGuard current(owner);
    auto &map = *static_cast<HeightGrid *>(grid);
    map.wait(owner->handle());
    return map.cache.raw();
  });
}

void cupcl_query_height_grid(void *stream, void *grid, const void *queries,
                             uint32_t count, void *results) {
  checked_cuda([&] {
    auto *owner = static_cast<rmagine::CudaStream *>(stream);
    StreamContextGuard current(owner);
    const cudaStream_t queue = owner->handle();
    auto &map = *static_cast<HeightGrid *>(grid);
    map.results.reserve(count);
    map.queries.upload(queries, count, queue);
    query_pixels<<<(count + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0,
                   queue>>>(map.pixels.raw(), map.slots,
                            map.queries.device.raw(), count,
                            map.results.device.raw());
    RM_CUDA_CHECK(cudaGetLastError());
    const size_t bytes = size_t(count) * sizeof(float4);
    RM_CUDA_CHECK(cudaMemcpyAsync(map.results.host.raw(),
                                  map.results.device.raw(), bytes,
                                  cudaMemcpyDeviceToHost, queue));
    map.pending = true;
    map.wait(queue);
    std::memcpy(results, map.results.host.raw(), bytes);
  });
}

} // extern "C"
