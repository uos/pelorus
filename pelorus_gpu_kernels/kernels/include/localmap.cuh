#pragma once

#include <core/gpu_compat.cuh>
#include <cstdint>
#include <pelorus_gpu.h>

struct GpuVoxelDist {
    int      lock_flag;      //  4 bytes, offset  0
    float    transform[9];   // 36 bytes, offset  4
    uint32_t point_count;    //  4 bytes, offset 40
    float    mean[3];        // 12 bytes, offset 44
    float    cov[9];         // 36 bytes, offset 56
    uint32_t last_scan;      //  4 bytes, offset 92
};
static_assert(sizeof(GpuVoxelDist) == 96, "GpuVoxelDist must be 96 bytes");

struct BuildVoxelsParams {
    float    pose_quat[4];      // 16 bytes, offset  0
    float    pose_trans[3];     // 12 bytes, offset 16
    float    _pad0;             //  4 bytes, offset 28
    float    resolution;        //  4 bytes, offset 32
    uint32_t scan_number;       //  4 bytes, offset 36
    float    sensitivity;       //  4 bytes, offset 40
    float    min_dist;          //  4 bytes, offset 44
    uint32_t unique_key_count;  //  4 bytes, offset 48
    uint32_t table_cap;         //  4 bytes, offset 52
    uint32_t dist_cap;          //  4 bytes, offset 56
    uint32_t _pad1;             //  4 bytes, offset 60  → 64 total
};

struct PlanesParams {
    float    lidar_to_imu_quat[4]; // 16 bytes, offset  0
    float    lidar_to_imu_pos[3];  // 12 bytes, offset 16
    float    _pad0;                //  4 bytes, offset 28
    float    pose_quat[4];         // 16 bytes, offset 32
    float    pose_pos[3];          // 12 bytes, offset 48
    float    _pad1;                //  4 bytes, offset 60
    uint32_t cloud_size;           //  4 bytes, offset 64
    uint32_t table_cap;            //  4 bytes, offset 68
    float    resolution;           //  4 bytes, offset 72
    float    sphericity_threshold; //  4 bytes, offset 76
    uint32_t nbtype;               //  4 bytes, offset 80  → 84 total
};

#ifdef __cplusplus
extern "C++" {
#endif

void     init_map_impl(cudaStream_t stream, uint32_t capacity, float voxel_size,
                       float sensitivity, float min_dist, uint32_t nbtype);
void     add_to_map_impl(cudaStream_t stream, Point* points, uint32_t n_points, Pose pose, uint32_t scan_id);
uint32_t planes_impl(cudaStream_t stream, Point* cloud, uint32_t cloud_size,
                     Pose lidar_to_imu, Pose pose, PointNormal* out_buff);
void     get_map_impl(Point* points, uint32_t* size);
uint32_t get_map_capacity_impl();
uint32_t get_map_size_impl();
void     cleanup_map_impl();

#ifdef __cplusplus
} // extern "C++"
#endif

// Multiresolution GPU map (exact total capacity, no power-of-two rounding).
bool multiresolution_active_impl();
void init_multiresolution_impl(uint32_t capacity, float base, float sensitivity);
void add_multiresolution_impl(cudaStream_t, Point*, uint32_t, Pose, uint32_t);
uint32_t planes_multiresolution_impl(cudaStream_t, Point*, uint32_t, Pose, Pose, PointNormal*);
uint32_t multiresolution_capacity_impl();
uint32_t multiresolution_size_impl();
void get_multiresolution_impl(Point*, uint32_t*);
void cleanup_multiresolution_impl();
uint32_t rank_eviction_for_test_impl(cudaStream_t, const int32_t*, const uint32_t*,
                                     const uint64_t*, uint32_t, uint32_t, uint32_t,
                                     uint32_t*);
bool intensity_active_impl();
void intensity_init_impl(uint32_t max_images, uint32_t side, double pixel_size,
                         double tolerance);
uint32_t intensity_upload_impl(cudaStream_t stream, const Point *points,
                               uint32_t n, ScanNormalization normalization);
uint32_t intensity_scan_impl(cudaStream_t stream, Point *out,
                             uint32_t capacity);
uint32_t intensity_downsample_impl(cudaStream_t stream, double step,
                                   Pose pose, double inverse,
                                   IntensityDown *out, uint32_t capacity);
// Normalize the intensities of the n device points in place, see
// photometric.cu. Enqueued on stream without waiting.
void scan_normalize_impl(cudaStream_t stream, Point *points, uint32_t n,
                         ScanNormalization normalization);
uint32_t intensity_groups_impl(cudaStream_t stream, Pose pose,
                               IntensityGroup *out, uint32_t capacity);
void intensity_apply_impl(cudaStream_t stream, const uint32_t *evicted,
                          uint32_t n_evicted, const IntensityAssign *assigned,
                          uint32_t n_assigned);
uint32_t intensity_take_views_impl(cudaStream_t stream, IntensityView *out,
                                   uint32_t capacity);
uint32_t intensity_take_freed_impl(uint32_t *out, uint32_t capacity);
void intensity_samples_impl(cudaStream_t stream,
                            const IntensitySample *samples, uint32_t n);
void intensity_rows_impl(cudaStream_t stream, uint32_t n, Pose pose,
                         double weight, double huber, IntensityRow *out);
void intensity_cleanup_impl();
