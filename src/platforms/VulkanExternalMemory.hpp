#pragma once

#include "neurus_bridge/Backend.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>

namespace neurus::bridge::platform
{

/// Platform Vulkan external-memory capability. extensionName is nullptr and
/// handleType is zero when the platform cannot export external memory.
struct VulkanExternalMemoryPlatform
{
	Backend backend = Backend::CPU;
	const char* extensionName = nullptr;
	VkExternalMemoryHandleTypeFlagBits handleType = {};
};

VulkanExternalMemoryPlatform VulkanExternalMemoryForPlatform() noexcept;

/// Whether platform-specific external-memory runtime preconditions were declared.
bool VulkanExternalMemoryConfigurationReady() noexcept;

std::uint64_t ExportVulkanMemoryHandle(VkDevice device, VkDeviceMemory memory,
	VkExternalMemoryHandleTypeFlagBits handleType);

VkDeviceMemory ImportVulkanMemoryHandle(VkDevice device, VkPhysicalDevice physicalDevice,
	VkBuffer buffer, VkExternalMemoryHandleTypeFlagBits handleType,
	std::uint64_t nativeHandle, VkDeviceSize allocationSize);

}  // namespace neurus::bridge::platform
