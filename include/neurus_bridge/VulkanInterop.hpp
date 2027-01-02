#pragma once

#include "neurus_bridge/Backend.hpp"

#include <vulkan/vulkan.h>

#include <string>
#include <vector>

namespace neurus::bridge
{

/// Vulkan device requirements selected by Neurus-Bridge for the backend it can
/// use with this physical device. The host enables the listed extensions before
/// device creation; Bridge ExternalBuffer allocates and exports transport memory
/// with externalHandleType. externalMemory reports transfer source/destination
/// buffer exportability for that handle type.
struct VulkanInteropPlan
{
	Backend backend = Backend::CPU;
	bool externalMemory = false;
	bool externalImport = false;
	std::vector<std::string> deviceExtensions;
	VkExternalMemoryHandleTypeFlagBits externalHandleType = {};
};

VulkanInteropPlan QueryVulkanInterop(VkPhysicalDevice physicalDevice);

}  // namespace neurus::bridge
