#include "neurus_bridge/VulkanInterop.hpp"

#include "platform/VulkanInterop.hpp"

namespace neurus::bridge
{

VulkanInteropPlan QueryVulkanInterop(VkPhysicalDevice physicalDevice)
{
	return platform::QueryVulkanInterop(physicalDevice);
}

}  // namespace neurus::bridge
