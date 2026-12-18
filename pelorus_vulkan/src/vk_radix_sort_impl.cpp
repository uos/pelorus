// The sort takes its Vulkan entry points from the loader that the Rust side
// opens at runtime, so this library does not link against libvulkan. A
// binary built with Vulkan then starts on machines without a Vulkan loader
// and falls back to another backend there.
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#define VRDX_DEVICE_FUNCTIONS(X)                                                                   \
  X(vkCmdBindPipeline)                                                                             \
  X(vkCmdCopyBuffer)                                                                               \
  X(vkCmdDispatch)                                                                                 \
  X(vkCmdFillBuffer)                                                                               \
  X(vkCmdPipelineBarrier)                                                                          \
  X(vkCmdPushConstants)                                                                            \
  X(vkCmdUpdateBuffer)                                                                             \
  X(vkCmdWriteTimestamp)                                                                           \
  X(vkCreateComputePipelines)                                                                      \
  X(vkCreateDescriptorSetLayout)                                                                   \
  X(vkCreatePipelineLayout)                                                                        \
  X(vkCreateShaderModule)                                                                          \
  X(vkDestroyDescriptorSetLayout)                                                                  \
  X(vkDestroyPipeline)                                                                             \
  X(vkDestroyPipelineLayout)                                                                       \
  X(vkDestroyShaderModule)

#define VRDX_DECLARE(name) static PFN_##name name = nullptr;
VRDX_DEVICE_FUNCTIONS(VRDX_DECLARE)
static PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr = nullptr;
static PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties = nullptr;

// Resolves the entry points for `device`. Returns 0 when all of them exist.
extern "C" int vrdxLoadFunctions(PFN_vkGetInstanceProcAddr get_instance_proc_addr,
                                 VkInstance instance, VkDevice device) {
  vkGetDeviceProcAddr = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
      get_instance_proc_addr(instance, "vkGetDeviceProcAddr"));
  vkGetPhysicalDeviceProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
      get_instance_proc_addr(instance, "vkGetPhysicalDeviceProperties"));
  if (vkGetDeviceProcAddr == nullptr || vkGetPhysicalDeviceProperties == nullptr)
    return -1;
  int missing = 0;
#define VRDX_LOAD(name)                                                                            \
  name = reinterpret_cast<PFN_##name>(vkGetDeviceProcAddr(device, #name));                         \
  missing += name == nullptr;
  VRDX_DEVICE_FUNCTIONS(VRDX_LOAD)
#undef VRDX_LOAD
  return missing == 0 ? 0 : -1;
}

#define VRDX_IMPLEMENTATION
#include "vk_radix_sort.h"
