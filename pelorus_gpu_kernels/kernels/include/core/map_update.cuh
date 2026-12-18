#pragma once

#include <core/gpu_compat.cuh>
#include <cstdint>

// Matches pelorus_core::MapUpdate::rule_code.
#define PELORUS_MAP_UPDATE_KERNEL_COUNT 0u
#define PELORUS_MAP_UPDATE_KERNEL 1u
#define PELORUS_MAP_UPDATE_COUNT 2u

// Matches pelorus_core::MapUpdate::weight. Negative weights skip the update.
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
