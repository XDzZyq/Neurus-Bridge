#pragma once

#include "neurus_bridge/VulkanInterop.hpp"

#include <cstdint>

namespace neurus::bridge::platform
{

VulkanInteropPlan QueryVulkanInterop(VkPhysicalDevice physicalDevice);
std::uint64_t ExportMemoryHandle(VkDevice device, VkDeviceMemory memory,
                                 VkExternalMemoryHandleTypeFlagBits handleType);
void CloseMemoryHandle(std::uint64_t handle) noexcept;

}  // namespace neurus::bridge::platform
