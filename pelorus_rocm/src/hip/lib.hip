#include <cassert>
#include <core/hip_debug.hpp>
#include <core/hip_stream.hpp>
#include <core/stream_context_guard.hpp>
#include <core/memory.hpp>
#include <core/memory_hip.hpp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <rocm.h>
#include <localmap.hpp>
#include <memory>

namespace rm = rmagine;

static_assert(sizeof(Point) % 4 == 0, "Point is not aligned properly");

// Convert C NearbyType enum (0/1/2/3) to neighbor count (0/6/18/26)
static uint32_t nbtype_to_count(NearbyType t) {
    switch (t) {
    case Nearby6:  return 6;
    case Nearby18: return 18;
    case Nearby26: return 26;
    default:       return 0;
    }
}

extern "C" {

bool rocm_is_available() {
  int count = 0;
  return hipGetDeviceCount(&count) == hipSuccess && count > 0;
}

void *rocm_create_empty_buffer(void *stream, unsigned int element_size,
                                unsigned int n) {
  try {
    rm::HipStream *stream_ = (rm::HipStream *)stream;
    StreamContextGuard context_guard(stream_);
    void *buff = NULL;
    RM_HIP_CHECK(hipMallocAsync(&buff, element_size * n, stream_->handle()));
    RM_HIP_CHECK(
        hipMemsetAsync(buff, 0, element_size * n, stream_->handle()));
    return buff;
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

void rocm_upload_buffer(void *stream, void *gpu_buffer, void *cpu_buffer,
                         unsigned int element_size, unsigned int n) {
  try {
    rm::HipStream *stream_ = (rm::HipStream *)stream;
    StreamContextGuard context_guard(stream_);
    RM_HIP_CHECK(hipMemcpyAsync(gpu_buffer, cpu_buffer, element_size * n,
                                  hipMemcpyHostToDevice, stream_->handle()));
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

void rocm_download_buffer(void *stream, void *cpu_buffer, void *gpu_buffer,
                           unsigned int element_size, unsigned int n) {
  try {
    rm::HipStream *stream_ = (rm::HipStream *)stream;
    StreamContextGuard context_guard(stream_);
    RM_HIP_CHECK(hipMemcpyAsync(cpu_buffer, gpu_buffer, element_size * n,
                                  hipMemcpyDeviceToHost, stream_->handle()));
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

void rocm_copy_buffer(void *stream, void *src, void *target,
                       unsigned int element_size, unsigned int n) {
  try {
    rm::HipStream *stream_ = (rm::HipStream *)stream;
    StreamContextGuard context_guard(stream_);
    RM_HIP_CHECK(hipMemcpyAsync(target, src, element_size * n,
                                  hipMemcpyDeviceToDevice, stream_->handle()));
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

void *rocm_create_buffer(void *stream, void *buffer_cpu,
                          unsigned int element_size, unsigned int n) {
  try {
    rm::HipStream *stream_ = (rm::HipStream *)stream;
    StreamContextGuard context_guard(stream_);
    void *buff = NULL;
    RM_HIP_CHECK(hipMallocAsync(&buff, element_size * n, stream_->handle()));
    RM_HIP_CHECK(hipMemcpyAsync(buff, buffer_cpu, element_size * n,
                                  hipMemcpyHostToDevice, stream_->handle()));
    return buff;
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

void rocm_free_buffer(void *buffer) {
  try {
    if (buffer != NULL) {
      hipError_t err = hipFree(buffer);
      if (err != hipSuccess && err != hipErrorDeinitialized) {
        std::cerr << "HIP free failed: " << hipGetErrorString(err) << std::endl;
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

void rocm_sync_stream(void *stream) {
  try {
    rm::HipStream *stream_ = (rm::HipStream *)stream;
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

void *rocm_create_stream() {
  try {
    rm::HipStream *stream = new rm::HipStream();
    return (void *)stream;
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

float *rocm_create_pointcloud(void *stream, Point *point_buffer_cpu,
                               unsigned int n_points) {
  return (float *)rocm_create_buffer(stream, point_buffer_cpu, sizeof(Point),
                                      n_points);
}

Point *rocm_create_empty_pointcloud(void *stream, unsigned int n_points) {
  return (Point *)rocm_create_empty_buffer(stream, sizeof(Point), n_points);
}

void rocm_free_pointcloud(Point *cloud) { rocm_free_buffer(cloud); }

void rocm_destroy_stream(void *stream) {
  if (stream != NULL) {
    rm::HipStream *stream_ = static_cast<rm::HipStream *>(stream);
    StreamContextGuard context_guard(stream_);
    stream_->synchronize();
    delete stream_;
    stream = NULL;
  }
}

void rocm_add_to_map(void *stream, Point *points, u_int32_t size,
                Pose registered_pose, uint32_t scan_id) {
  try {
    assert(stream != NULL);
    rm::HipStream *stream_ = (rm::HipStream *)stream;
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

void rocm_init_map(void *stream, u_int32_t map_capacity, float sensitivity,
              float min_dist, float map_resolution, NearbyType nbtype) {
  try {
    assert(stream != NULL);
    rm::HipStream *stream_ = (rm::HipStream *)stream;
    StreamContextGuard context_guard(stream_);
    init_map_impl(stream_->handle(), map_capacity, map_resolution,
                  sensitivity, min_dist, nbtype_to_count(nbtype));
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

void rocm_init_multiresolution_map(void *stream, uint32_t capacity, float resolution, float sensitivity) {
  try {
    assert(stream != NULL);
    auto* stream_ = static_cast<rm::HipStream*>(stream);
    StreamContextGuard context_guard(stream_);
    init_multiresolution_impl(capacity, resolution, sensitivity);
  } catch (const std::exception& e) {
    std::cerr << "HIP multiresolution init: " << e.what() << std::endl;
    std::exit(1);
  }
}

uint32_t rocm_rank_eviction_for_test(void *stream, const int32_t *keys,
                                     const uint32_t *scans, const uint64_t *counts,
                                     uint32_t n, uint32_t excess, uint32_t scan,
                                     uint32_t *ranked) {
  try {
    assert(stream != NULL);
    auto* stream_ = static_cast<rm::HipStream*>(stream);
    StreamContextGuard context_guard(stream_);
    return rank_eviction_for_test_impl(stream_->handle(), keys, scans, counts, n,
                                       excess, scan, ranked);
  } catch (const std::exception& e) {
    std::cerr << "HIP eviction test: " << e.what() << std::endl;
    std::exit(1);
  }
}

#define INTENSITY_CALL(body)                                                   \
  try {                                                                        \
    body                                                                       \
  } catch (const std::exception &e) {                                          \
    std::cerr << "HIP intensity: " << e.what() << std::endl;                  \
    std::exit(1);                                                              \
  }

void rocm_intensity_init(void *stream, uint32_t max_images, uint32_t side,
                         double pixel_size, double tolerance) {
  INTENSITY_CALL({
    auto *stream_ = static_cast<rm::HipStream *>(stream);
    StreamContextGuard context_guard(stream_);
    intensity_init_impl(max_images, side, pixel_size, tolerance);
  })
}
uint32_t rocm_intensity_upload(void *stream, const Point *points, uint32_t n,
                               ScanNormalization normalization) {
  INTENSITY_CALL({
    auto *stream_ = static_cast<rm::HipStream *>(stream);
    StreamContextGuard context_guard(stream_);
    return intensity_upload_impl(stream_->handle(), points, n, normalization);
  })
  return 0;
}
uint32_t rocm_intensity_scan(void *stream, Point *out, uint32_t capacity) {
  INTENSITY_CALL({
    auto *stream_ = static_cast<rm::HipStream *>(stream);
    StreamContextGuard context_guard(stream_);
    return intensity_scan_impl(stream_->handle(), out, capacity);
  })
  return 0;
}
uint32_t rocm_intensity_downsample(void *stream, double step, Pose pose,
                                   double inverse, IntensityDown *out,
                                   uint32_t capacity) {
  INTENSITY_CALL({
    auto *stream_ = static_cast<rm::HipStream *>(stream);
    StreamContextGuard context_guard(stream_);
    return intensity_downsample_impl(stream_->handle(), step, pose, inverse,
                                     out, capacity);
  })
  return 0;
}
uint32_t rocm_intensity_groups(void *stream, Pose pose, IntensityGroup *out,
                               uint32_t capacity) {
  INTENSITY_CALL({
    auto *stream_ = static_cast<rm::HipStream *>(stream);
    StreamContextGuard context_guard(stream_);
    return intensity_groups_impl(stream_->handle(), pose, out, capacity);
  })
  return 0;
}
void rocm_intensity_apply(void *stream, const uint32_t *evicted,
                          uint32_t n_evicted, const IntensityAssign *assigned,
                          uint32_t n_assigned) {
  INTENSITY_CALL({
    auto *stream_ = static_cast<rm::HipStream *>(stream);
    StreamContextGuard context_guard(stream_);
    intensity_apply_impl(stream_->handle(), evicted, n_evicted, assigned,
                         n_assigned);
  })
}
uint32_t rocm_intensity_take_views(void *stream, IntensityView *out,
                                   uint32_t capacity) {
  INTENSITY_CALL({
    auto *stream_ = static_cast<rm::HipStream *>(stream);
    StreamContextGuard context_guard(stream_);
    return intensity_take_views_impl(stream_->handle(), out, capacity);
  })
  return 0;
}
uint32_t rocm_intensity_take_freed(uint32_t *out, uint32_t capacity) {
  INTENSITY_CALL({ return intensity_take_freed_impl(out, capacity); })
  return 0;
}
void rocm_intensity_samples(void *stream, const IntensitySample *samples,
                            uint32_t n) {
  INTENSITY_CALL({
    auto *stream_ = static_cast<rm::HipStream *>(stream);
    StreamContextGuard context_guard(stream_);
    intensity_samples_impl(stream_->handle(), samples, n);
  })
}
void rocm_intensity_rows(void *stream, uint32_t n, Pose pose, double weight,
                         double huber, IntensityRow *out) {
  INTENSITY_CALL({
    auto *stream_ = static_cast<rm::HipStream *>(stream);
    StreamContextGuard context_guard(stream_);
    intensity_rows_impl(stream_->handle(), n, pose, weight, huber, out);
  })
}
void rocm_intensity_cleanup() { INTENSITY_CALL({ intensity_cleanup_impl(); }) }

void rocm_get_map(Point *points, uint32_t *points_size) {
  try {
    rm::hip_current_context()->use();
    get_map_impl(points, points_size);
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

uint32_t rocm_get_map_capacity() {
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

uint32_t rocm_get_map_size() {
  try {
    rm::hip_current_context()->use();
    return get_map_size_impl();
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

void rocm_cleanup_map() {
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

u_int32_t rocm_planes(void *stream, Point *cloud, uint32_t cloud_size,
                 Pose ekf_lidar_to_imu, Pose ekf_pose, PointNormal *out_buff) {
  try {
    rm::HipStream *stream_ = (rm::HipStream *)stream;
    StreamContextGuard context_guard(stream_);
    return planes_impl(stream_->handle(), cloud, cloud_size,
                       ekf_lidar_to_imu, ekf_pose, out_buff);
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

// HIP Event timing functions
void *rocm_event_create() {
  try {
    hipEvent_t *event = new hipEvent_t;
    RM_HIP_CHECK(hipEventCreate(event));
    return (void *)event;
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

void rocm_event_destroy(void *event) {
  try {
    if (event != NULL) {
      hipEvent_t *evt = (hipEvent_t *)event;
      (void)hipEventDestroy(*evt);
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

void rocm_event_record(void *event, void *stream) {
  try {
    rm::HipStream *stream_ = (rm::HipStream *)stream;
    StreamContextGuard context_guard(stream_);
    hipEvent_t *evt = (hipEvent_t *)event;
    RM_HIP_CHECK(hipEventRecord(*evt, stream_->handle()));
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

float rocm_event_elapsed(void *start, void *stop) {
  try {
    hipEvent_t *start_evt = (hipEvent_t *)start;
    hipEvent_t *stop_evt = (hipEvent_t *)stop;
    float ms = 0.0f;
    RM_HIP_CHECK(hipEventElapsedTime(&ms, *start_evt, *stop_evt));
    return ms;
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

int rocm_event_query(void *event) {
  try {
    hipEvent_t *evt = (hipEvent_t *)event;
    hipError_t err = hipEventQuery(*evt);
    return (err == hipSuccess) ? 1 : 0;
  } catch (const std::exception &e) {
    std::cerr << "Caught exception: " << e.what() << std::endl;
    std::exit(1);
  } catch (...) {
    std::cerr << "Caught unknown exception." << std::endl;
    std::exit(1);
  }
}

} // extern "C"
