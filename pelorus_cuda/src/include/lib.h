#ifndef PELORUS_CUDA_H
#define PELORUS_CUDA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#if defined(__CUDACC__)
#define MY_ALIGN(n) __align__(n)
#elif defined(__GNUC__)
#define MY_ALIGN(n) __attribute__((aligned(n)))
#elif defined(_MSC_VER)
#define MY_ALIGN(n) __declspec(align(n))
#else
#error "Provide MY_ALIGN"
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ------------------- Types -------------------
typedef enum { Center, Nearby6, Nearby18, Nearby26 } NearbyType;

typedef struct MY_ALIGN(4) {
  float x;
  float y;
  float z;
  float i;
  float t;
} Point;

typedef struct {
  double total_ms;
  double upload_ms;
  double key_build_ms;
  double keyed_sort_ms;
  double run_length_encode_ms;
  double run_starts_scan_ms;
  double unique_count_sync_ms;
  double medoid_reduce_ms;
  double timestamp_key_build_ms;
  double timestamp_sort_ms;
  double download_ms;
} CudaDownsampleTimings;

typedef struct MY_ALIGN(16) {
  float x;
  float y;
  float z;
  float intensity;
  float normal_x;
  float normal_y;
  float normal_z;
} PointNormal;

typedef struct {
  double x;
  double y;
  double z;
} Vector3;

typedef struct {
  double w;
  double x;
  double y;
  double z;
} Quaternion;

typedef struct {
  Vector3 position;
  Quaternion orientation;
} Pose;

typedef struct {
  double data[3][3];
} Matrix3;

// Intensity images of the multiresolution map, see multiresolution.cu.
typedef struct {
  int32_t x;
  int32_t y;
  int32_t z;
} IntensityCell;

// One image-level cell a scan updates. slot is -1 without an image.
typedef struct {
  IntensityCell cell;
  int32_t slot;
  uint32_t points;
} IntensityGroup;

typedef struct {
  uint32_t group;
  uint32_t slot;
} IntensityAssign;

// How the device brings an uploaded scan onto the 0..1 intensity scale, as
// pelorus_localmap::normalize_scan_intensity does. mode 0 keeps the
// intensities, 1 normalizes the brightness after the factor scale and 2 only
// divides the intensities of a preprocessed scan by 255.
typedef struct {
  uint32_t mode;
  float scale;
} ScanNormalization;

// A downsampled point of the uploaded scan and its intensity on the device.
typedef struct {
  uint32_t index;
  float intensity;
} IntensityDown;

typedef struct {
  int32_t valid;
  double rotation[9];
  double centroid[3];
  double structure[3];
} IntensityView;

typedef struct {
  double x;
  double y;
  double z;
  double intensity;
} IntensitySample;

typedef struct {
  int32_t valid;
  double residual;
  double gradient[3];
} IntensityRow;

void cuda_intensity_init(void *stream, uint32_t max_images, uint32_t side,
                         double pixel_size, double tolerance);
// Upload a scan for the next downsampling and grouping and normalize its
// intensities on the device. The host points stay as they are.
uint32_t cuda_intensity_upload(void *stream, const Point *points, uint32_t n,
                               ScanNormalization normalization);
// Copy the uploaded scan as the device holds it to out. Returns its size.
uint32_t cuda_intensity_scan(void *stream, Point *out, uint32_t capacity);
// Index and device intensity of the point nearest the centre of each
// downsampling voxel of edge step of the uploaded scan. Sorted by the
// image-level cell each falls in at pose, with cells of edge 1 / inverse, then
// by index. Returns their count.
uint32_t cuda_intensity_downsample(void *stream, double step, Pose pose,
                                   double inverse, IntensityDown *out,
                                   uint32_t capacity);
// The image-level cells of the uploaded scan at pose that the map holds, in
// cell order. Returns their count.
uint32_t cuda_intensity_groups(void *stream, Pose pose, IntensityGroup *out,
                               uint32_t capacity);
void cuda_intensity_apply(void *stream, const uint32_t *evicted,
                          uint32_t n_evicted, const IntensityAssign *assigned,
                          uint32_t n_assigned);
// The views after the last apply, one per group. Returns their count, 0 when
// they were taken already.
uint32_t cuda_intensity_take_views(void *stream, IntensityView *out,
                                   uint32_t capacity);
uint32_t cuda_intensity_take_freed(uint32_t *out, uint32_t capacity);
// The samples of the next rows.
void cuda_intensity_samples(void *stream, const IntensitySample *samples,
                            uint32_t n);
// One row per sample of the last cuda_intensity_samples.
void cuda_intensity_rows(void *stream, uint32_t n, Pose pose, double weight,
                         double huber, IntensityRow *out);
void cuda_intensity_cleanup();

void *cupcl_create_stream();
float *cupcl_create_pointcloud(void *stream, Point *point_buffer_cpu,
                               unsigned int n_points);
void *cupcl_create_buffer(void *stream, void *buffer_cpu,
                          unsigned int element_size, unsigned int n_points);
void *cupcl_create_empty_buffer(void *stream, unsigned int element_size,
                                unsigned int n);
void cupcl_upload_buffer(void *stream, void *gpu_buffer, void *cpu_buffer,
                         unsigned int element_size, unsigned int n);
void cupcl_free_buffer(void *buffer);
Point *cupcl_create_empty_pointcloud(void *stream, unsigned int n_points);
void cupcl_free_pointcloud(Point *cloud);
void cupcl_sync_stream(void *stream);
void cupcl_destroy_stream(void *stream);
void cupcl_download_buffer(void *stream, void *cpu_buffer, void *gpu_buffer,
                           unsigned int element_size, unsigned int n);
void cupcl_copy_buffer(void *stream, void *src, void *target,
                       unsigned int element_size, unsigned int n);

u_int32_t planes(void *stream, Point *cloud, uint32_t cloud_size,
                 Pose ekf_lidar_to_imu, Pose ekf_pose, PointNormal *out_buff);

uint32_t downsample_points(void *stream, const Point *points_cpu,
                           uint32_t cloud_size, uint32_t point_skip,
                           float voxel_size, Point *out_cpu,
                           uint32_t out_capacity,
                           CudaDownsampleTimings *timings_out);
uint32_t downsample_points_device(void *stream, const Point *points_cpu,
                                  uint32_t cloud_size, uint32_t point_skip,
                                  float voxel_size, Point *out_gpu,
                                  uint32_t out_capacity,
                                  CudaDownsampleTimings *timings_out);

void add_to_map(void *stream, Point *points, u_int32_t size,
                Pose registered_pose, uint32_t scan_id);

uint32_t get_map_capacity();
void get_map(Point *points, uint32_t *points_size);
uint32_t get_map_size();

void init_map(void *stream, uint32_t map_capacity, float sensitivity,
              float min_dist, float map_resolution, NearbyType nbtype);

void init_multiresolution_map(void *stream, uint32_t capacity, float resolution, float sensitivity);

void cleanup_map();

bool cupcl_is_available(void);

// CUDA Event timing functions
void *cupcl_event_create();
void cupcl_event_destroy(void *event);
void cupcl_event_record(void *event, void *stream);
float cupcl_event_elapsed(void *start, void *stop);
int cupcl_event_query(void *event);

#ifdef __cplusplus
}
#endif

#include "photometric.h"

#endif // PELORUS_CUDA_H
