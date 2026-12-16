#include "platforms/VulkanExternalMemory.hpp"

#include <stdexcept>

namespace neurus::bridge::platform
{

VulkanExternalMemoryPlatform VulkanExternalMemoryForPlatform() noexcept
{
	return VulkanExternalMemoryPlatform{};
}

std::uint64_t ExportVulkanMemoryHandle(VkDevice, VkDeviceMemory,
	VkExternalMemoryHandleTypeFlagBits)
{
	throw std::runtime_error("Vulkan external memory export is unavailable on this platform");
}

}  // namespace neurus::bridge::platform
