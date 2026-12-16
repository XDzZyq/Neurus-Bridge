#pragma once

#include "neurus_bridge/Backend.hpp"

#include <vulkan/vulkan.h>

#include <string>
#include <vector>

namespace neurus::bridge
{

/// Vulkan device requirements selected by Neurus-Bridge for the backend it can
/// use with this physical device. The host enables the listed extensions before
/// device creation and uses the handle type when allocating exported memory.
struct VulkanInteropPlan
{
	Backend backend = Backend::Cpu;
	bool externalMemory = false;
	std::vector<std::string> deviceExtensions;
	VkExternalMemoryHandleTypeFlagBits externalHandleType = {};
};

VulkanInteropPlan QueryVulkanInterop(VkPhysicalDevice physicalDevice);

}  // namespace neurus::bridge
