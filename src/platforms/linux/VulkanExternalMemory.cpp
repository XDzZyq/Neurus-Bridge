#include "platforms/VulkanExternalMemory.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <stdexcept>

namespace neurus::bridge::platform
{

VulkanExternalMemoryPlatform VulkanExternalMemoryForPlatform() noexcept
{
	return {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
		VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT};
}

std::uint64_t ExportVulkanMemoryHandle(VkDevice device, VkDeviceMemory memory,
	VkExternalMemoryHandleTypeFlagBits handleType)
{
	if (handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT)
		throw std::invalid_argument("Unsupported Vulkan external-memory handle type");
	const auto getFd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(
		vkGetDeviceProcAddr(device, "vkGetMemoryFdKHR"));
	if (!getFd)
		throw std::runtime_error("Vulkan external memory fd export is unavailable");
	VkMemoryGetFdInfoKHR info{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
	info.memory = memory;
	info.handleType = handleType;
	int fd = -1;
	if (getFd(device, &info, &fd) != VK_SUCCESS || fd < 0)
		throw std::runtime_error("Vulkan memory fd export failed");
	if (fcntl(fd, F_GETFD) == -1)
	{
		::close(fd);
		throw std::runtime_error("Vulkan returned an invalid memory file descriptor");
	}
	return static_cast<std::uint64_t>(fd);
}

}  // namespace neurus::bridge::platform
