#pragma once

#include <core/gpu_compat.cuh>
#include <cstdint>

// Map update rules, numbered as pelorus_core::MapUpdate::rule_code.
#define PELORUS_MAP_UPDATE_KERNEL_COUNT 0u
#define PELORUS_MAP_UPDATE_KERNEL 1u
#define PELORUS_MAP_UPDATE_COUNT 2u

// Weight of a scan's distribution when the map fuses it into a stored one, or a
// negative value when the update is skipped. The same expressions as
// pelorus_core::MapUpdate::weight, in the same order. `m_sq` is the squared
// Mahalanobis distance of the scan's mean, `stored` and `incoming` are point
// counts.
__device__ __forceinline__ float map_update_weight(uint32_t rule, float sensitivity, float m_sq,
                                                   float stored, float incoming) {
  float share = incoming / (stored + incoming);
  if (rule == PELORUS_MAP_UPDATE_COUNT)
    return share;
  float alpha = expf(-m_sq / (2.0f * (sensitivity / fmaxf(logf(stored), 1.0f))));
  if (rule == PELORUS_MAP_UPDATE_KERNEL_COUNT)
    alpha = alpha * share;
  return alpha >= 1e-5f ? alpha : -1.0f;
}
