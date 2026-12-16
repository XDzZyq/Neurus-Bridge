#include "platform/VulkanInterop.hpp"

#include <stdexcept>

namespace neurus::bridge::platform
{

VulkanInteropPlan QueryVulkanInterop(VkPhysicalDevice)
{
	return {};
}

std::uint64_t ExportMemoryHandle(VkDevice, VkDeviceMemory, VkExternalMemoryHandleTypeFlagBits)
{
	throw std::runtime_error("Vulkan external memory export is unavailable on this platform");
}

void CloseMemoryHandle(std::uint64_t) noexcept
{
}

}  // namespace neurus::bridge::platform
