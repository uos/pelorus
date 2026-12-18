#include <cassert>
#include <core/gpu_backend.cuh>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <core/gpu_compat.cuh>
#include <pelorus_gpu.h>
#include <localmap.cuh>
#include <memory>

namespace rm = rmagine;

static_assert(sizeof(Point) % 4 == 0, "Point is not aligned properly");

static uint32_t nbtype_to_count(NearbyType t) {
  switch (t) {
  case Nearby6:
    return 6;
  case Nearby18:
    return 18;
  case Nearby26:
    return 26;
  default:
    return 0;
  }
}

extern "C" {

void *PELORUS_GPU_FN(create_empty_buffer)(void *stream, unsigned int element_size, unsigned int n) {
  try {
    rm::CudaStream *stream_ = (rm::CudaStream *)stream;
    StreamContextGuard context_guard(stream_);
    void *buff = NULL;
    RM_CUDA_CHECK(cudaMallocAsync(&buff, element_size * n, stream_->handle()));
    RM_CUDA_CHECK(cudaMemsetAsync(buff, 0, element_size * n, stream_->handle()));
    return buff;
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

void PELORUS_GPU_FN(upload_buffer)(void *stream, void *gpu_buffer, void *cpu_buffer,
                                   unsigned int element_size, unsigned int n) {
  try {
    rm::CudaStream *stream_ = (rm::CudaStream *)stream;
    StreamContextGuard context_guard(stream_);
    RM_CUDA_CHECK(cudaMemcpyAsync(gpu_buffer, cpu_buffer, element_size * n, cudaMemcpyHostToDevice,
                                  stream_->handle()));
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

void PELORUS_GPU_FN(download_buffer)(void *stream, void *cpu_buffer, void *gpu_buffer,
                                     unsigned int element_size, unsigned int n) {
  try {
    rm::CudaStream *stream_ = (rm::CudaStream *)stream;
    StreamContextGuard context_guard(stream_);
    RM_CUDA_CHECK(cudaMemcpyAsync(cpu_buffer, gpu_buffer, element_size * n, cudaMemcpyDeviceToHost,
                                  stream_->handle()));
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

void PELORUS_GPU_FN(copy_buffer)(void *stream, void *src, void *target, unsigned int element_size,
                                 unsigned int n) {
  try {
    rm::CudaStream *stream_ = (rm::CudaStream *)stream;
    StreamContextGuard context_guard(stream_);
    RM_CUDA_CHECK(cudaMemcpyAsync(target, src, element_size * n, cudaMemcpyDeviceToDevice,
                                  stream_->handle()));
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

void *PELORUS_GPU_FN(create_buffer)(void *stream, void *buffer_cpu, unsigned int element_size,
                                    unsigned int n) {
  try {
    rm::CudaStream *stream_ = (rm::CudaStream *)stream;
    StreamContextGuard context_guard(stream_);
    void *buff = NULL;
    RM_CUDA_CHECK(cudaMallocAsync(&buff, element_size * n, stream_->handle()));
    RM_CUDA_CHECK(cudaMemcpyAsync(buff, buffer_cpu, element_size * n, cudaMemcpyHostToDevice,
                                  stream_->handle()));
    return buff;
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

void PELORUS_GPU_FN(free_buffer)(void *buffer) {
  try {
    if (buffer != NULL) {
      cudaError_t err = cudaFree(buffer);
      if (err != cudaSuccess && err != cudaErrorCudartUnloading) {
        std::cerr << PELORUS_GPU_NAME " free failed: " << cudaGetErrorString(err) << std::endl;
      }
      buffer = NULL;
    }
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

void PELORUS_GPU_FN(sync_stream)(void *stream) {
  try {
    rm::CudaStream *stream_ = (rm::CudaStream *)stream;
    StreamContextGuard context_guard(stream_);
    stream_->synchronize();
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

void *PELORUS_GPU_FN(create_stream)() {
  try {
    rm::CudaStream *stream = new rm::CudaStream();
    return (void *)stream;
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

float *PELORUS_GPU_FN(create_pointcloud)(void *stream, Point *point_buffer_cpu,
                                         unsigned int n_points) {
  return (float *)PELORUS_GPU_FN(create_buffer)(stream, point_buffer_cpu, sizeof(Point), n_points);
}

Point *PELORUS_GPU_FN(create_empty_pointcloud)(void *stream, unsigned int n_points) {
  return (Point *)PELORUS_GPU_FN(create_empty_buffer)(stream, sizeof(Point), n_points);
}

void PELORUS_GPU_FN(free_pointcloud)(Point *cloud) { PELORUS_GPU_FN(free_buffer)(cloud); }

void PELORUS_GPU_FN(destroy_stream)(void *stream) {
  if (stream != NULL) {
    rm::CudaStream *stream_ = static_cast<rm::CudaStream *>(stream);
    StreamContextGuard context_guard(stream_);
    stream_->synchronize();
    delete stream_;
    stream = NULL;
  }
}

void PELORUS_GPU_FN(add_to_map)(void *stream, Point *points, u_int32_t size, Pose registered_pose,
                                uint32_t scan_id) {
  try {
    assert(stream != NULL);
    rm::CudaStream *stream_ = (rm::CudaStream *)stream;
    StreamContextGuard context_guard(stream_);
    add_to_map_impl(stream_->handle(), points, size, registered_pose, scan_id);
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

void PELORUS_GPU_FN(init_map)(void *stream, u_int32_t map_capacity, float sensitivity,
                              uint32_t update_rule, float min_dist, float map_resolution,
                              NearbyType nbtype) {
  try {
    assert(stream != NULL);
    rm::CudaStream *stream_ = (rm::CudaStream *)stream;
    StreamContextGuard context_guard(stream_);
    init_map_impl(stream_->handle(), map_capacity, map_resolution, sensitivity, update_rule,
                  min_dist, nbtype_to_count(nbtype));
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

void PELORUS_GPU_FN(init_multiresolution_map)(void *stream, uint32_t capacity, float resolution,
                                              float sensitivity, uint32_t update_rule) {
  try {
    assert(stream != NULL);
    auto *stream_ = static_cast<rm::CudaStream *>(stream);
    StreamContextGuard context_guard(stream_);
    init_multiresolution_impl(capacity, resolution, sensitivity, update_rule);
  } catch (const std::exception &e) {
    std::cerr << PELORUS_GPU_NAME " multiresolution init: " << e.what() << std::endl;
    std::exit(1);
  }
}

uint32_t PELORUS_GPU_FN(rank_eviction_for_test)(void *stream, const int32_t *keys,
                                                const uint32_t *scans, const uint64_t *counts,
                                                uint32_t n, uint32_t excess, uint32_t scan,
                                                uint32_t *ranked) {
  try {
    assert(stream != NULL);
    auto *stream_ = static_cast<rm::CudaStream *>(stream);
    StreamContextGuard context_guard(stream_);
    return rank_eviction_for_test_impl(stream_->handle(), keys, scans, counts, n, excess, scan,
                                       ranked);
  } catch (const std::exception &e) {
    std::cerr << PELORUS_GPU_NAME " eviction test: " << e.what() << std::endl;
    std::exit(1);
  }
}

#define INTENSITY_CALL(body)                                                                       \
  try {                                                                                            \
    body                                                                                           \
  } catch (const std::exception &e) {                                                              \
    std::cerr << PELORUS_GPU_NAME " intensity: " << e.what() << std::endl;                         \
    std::exit(1);                                                                                  \
  }

void PELORUS_GPU_FN(intensity_init)(void *stream, uint32_t max_images, uint32_t side,
                                    double pixel_size, double tolerance){INTENSITY_CALL({
  auto *stream_ = static_cast<rm::CudaStream *>(stream);
  StreamContextGuard context_guard(stream_);
  intensity_init_impl(max_images, side, pixel_size, tolerance);
})} uint32_t PELORUS_GPU_FN(intensity_upload)(void *stream, const Point *points, uint32_t n,
                                              ScanNormalization normalization) {
  INTENSITY_CALL({
    auto *stream_ = static_cast<rm::CudaStream *>(stream);
    StreamContextGuard context_guard(stream_);
    return intensity_upload_impl(stream_->handle(), points, n, normalization);
  })
  return 0;
}
uint32_t PELORUS_GPU_FN(intensity_scan)(void *stream, Point *out, uint32_t capacity) {
  INTENSITY_CALL({
    auto *stream_ = static_cast<rm::CudaStream *>(stream);
    StreamContextGuard context_guard(stream_);
    return intensity_scan_impl(stream_->handle(), out, capacity);
  })
  return 0;
}
uint32_t PELORUS_GPU_FN(intensity_downsample)(void *stream, double step, Pose pose, double inverse,
                                              IntensityDown *out, uint32_t capacity) {
  INTENSITY_CALL({
    auto *stream_ = static_cast<rm::CudaStream *>(stream);
    StreamContextGuard context_guard(stream_);
    return intensity_downsample_impl(stream_->handle(), step, pose, inverse, out, capacity);
  })
  return 0;
}
uint32_t PELORUS_GPU_FN(intensity_groups)(void *stream, Pose pose, IntensityGroup *out,
                                          uint32_t capacity) {
  INTENSITY_CALL({
    auto *stream_ = static_cast<rm::CudaStream *>(stream);
    StreamContextGuard context_guard(stream_);
    return intensity_groups_impl(stream_->handle(), pose, out, capacity);
  })
  return 0;
}
void PELORUS_GPU_FN(intensity_apply)(void *stream, const uint32_t *evicted, uint32_t n_evicted,
                                     const IntensityAssign *assigned,
                                     uint32_t n_assigned){INTENSITY_CALL({
  auto *stream_ = static_cast<rm::CudaStream *>(stream);
  StreamContextGuard context_guard(stream_);
  intensity_apply_impl(stream_->handle(), evicted, n_evicted, assigned, n_assigned);
})} uint32_t
    PELORUS_GPU_FN(intensity_take_views)(void *stream, IntensityView *out, uint32_t capacity) {
  INTENSITY_CALL({
    auto *stream_ = static_cast<rm::CudaStream *>(stream);
    StreamContextGuard context_guard(stream_);
    return intensity_take_views_impl(stream_->handle(), out, capacity);
  })
  return 0;
}
uint32_t PELORUS_GPU_FN(intensity_take_freed)(uint32_t *out, uint32_t capacity) {
  INTENSITY_CALL({ return intensity_take_freed_impl(out, capacity); })
  return 0;
}
void PELORUS_GPU_FN(intensity_samples)(void *stream, const IntensitySample *samples, uint32_t n) {
  INTENSITY_CALL({
    auto *stream_ = static_cast<rm::CudaStream *>(stream);
    StreamContextGuard context_guard(stream_);
    intensity_samples_impl(stream_->handle(), samples, n);
  })
}
void PELORUS_GPU_FN(intensity_rows)(void *stream, uint32_t n, Pose pose, double weight,
                                    double huber, IntensityRow *out) {
  INTENSITY_CALL({
    auto *stream_ = static_cast<rm::CudaStream *>(stream);
    StreamContextGuard context_guard(stream_);
    intensity_rows_impl(stream_->handle(), n, pose, weight, huber, out);
  })
}
void PELORUS_GPU_FN(intensity_cleanup)() {
  INTENSITY_CALL({ intensity_cleanup_impl(); })
}

void PELORUS_GPU_FN(get_map)(Point *points, uint32_t *points_size) {
  try {
    rm::cuda_current_context()->use();
    get_map_impl(points, points_size);
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

uint32_t PELORUS_GPU_FN(get_map_capacity)() {
  try {
    return get_map_capacity_impl();
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

uint32_t PELORUS_GPU_FN(get_map_size)() {
  try {
    rm::cuda_current_context()->use();
    return get_map_size_impl();
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

void PELORUS_GPU_FN(cleanup_map)() {
  try {
    cleanup_map_impl();
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

u_int32_t PELORUS_GPU_FN(planes)(void *stream, Point *cloud, uint32_t cloud_size,
                                 Pose ekf_lidar_to_imu, Pose ekf_pose, PointNormal *out_buff) {
  try {
    rm::CudaStream *stream_ = (rm::CudaStream *)stream;
    StreamContextGuard context_guard(stream_);
    return planes_impl(stream_->handle(), cloud, cloud_size, ekf_lidar_to_imu, ekf_pose, out_buff);
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

// CUDA Event timing functions
void *PELORUS_GPU_FN(event_create)() {
  try {
    cudaEvent_t *event = new cudaEvent_t;
    RM_CUDA_CHECK(cudaEventCreate(event));
    return (void *)event;
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

void PELORUS_GPU_FN(event_destroy)(void *event) {
  try {
    if (event != NULL) {
      cudaEvent_t *evt = (cudaEvent_t *)event;
      (void)cudaEventDestroy(*evt);
      delete evt;
    }
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

void PELORUS_GPU_FN(event_record)(void *event, void *stream) {
  try {
    rm::CudaStream *stream_ = (rm::CudaStream *)stream;
    StreamContextGuard context_guard(stream_);
    cudaEvent_t *evt = (cudaEvent_t *)event;
    RM_CUDA_CHECK(cudaEventRecord(*evt, stream_->handle()));
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

float PELORUS_GPU_FN(event_elapsed)(void *start, void *stop) {
  try {
    cudaEvent_t *start_evt = (cudaEvent_t *)start;
    cudaEvent_t *stop_evt = (cudaEvent_t *)stop;
    float ms = 0.0f;
    RM_CUDA_CHECK(cudaEventElapsedTime(&ms, *start_evt, *stop_evt));
    return ms;
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

int PELORUS_GPU_FN(event_query)(void *event) {
  try {
    cudaEvent_t *evt = (cudaEvent_t *)event;
    cudaError_t err = cudaEventQuery(*evt);
    return (err == cudaSuccess) ? 1 : 0;
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

} // extern "C"
