#include "platform/VulkanInterop.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace neurus::bridge::platform
{

VulkanInteropPlan QueryVulkanInterop(VkPhysicalDevice physicalDevice)
{
	VulkanInteropPlan plan;
	if (!physicalDevice)
		return plan;

	uint32_t count = 0;
	if (vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &count, nullptr) != VK_SUCCESS || !count)
		return plan;
	std::vector<VkExtensionProperties> available(count);
	if (vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &count, available.data()) != VK_SUCCESS)
		return plan;
	const bool hasFd = std::any_of(available.begin(), available.end(), [](const auto& extension)
	{
		return std::strcmp(extension.extensionName, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) == 0;
	});
	if (!hasFd)
		return plan;

	VkPhysicalDeviceExternalBufferInfo info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
	info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
	VkExternalBufferProperties properties{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
	vkGetPhysicalDeviceExternalBufferProperties(physicalDevice, &info, &properties);
	if (!(properties.externalMemoryProperties.externalMemoryFeatures &
	      VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT))
		return plan;

	plan.backend = Backend::Cuda;
	plan.externalMemory = true;
	plan.deviceExtensions.emplace_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
	plan.externalHandleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
	return plan;
}

std::uint64_t ExportMemoryHandle(VkDevice device, VkDeviceMemory memory,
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

void CloseMemoryHandle(std::uint64_t handle) noexcept
{
	if (!handle)
		return;
	const int fd = static_cast<int>(handle);
	if (fd >= 0)
		::close(fd);
}

}  // namespace neurus::bridge::platform
