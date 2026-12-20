#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>

namespace neurus::bridge::platform
{

/// Platform Vulkan external-memory capability. extensionName is nullptr and
/// handleType is zero when the platform cannot export external memory.
struct VulkanExternalMemoryPlatform
{
	const char* extensionName = nullptr;
	VkExternalMemoryHandleTypeFlagBits handleType = {};
};

VulkanExternalMemoryPlatform VulkanExternalMemoryForPlatform() noexcept;

std::uint64_t ExportVulkanMemoryHandle(VkDevice device, VkDeviceMemory memory,
	VkExternalMemoryHandleTypeFlagBits handleType);

}  // namespace neurus::bridge::platform
