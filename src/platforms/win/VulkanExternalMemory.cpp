#include "platforms/VulkanExternalMemory.hpp"

#include <Windows.h>

#include <stdexcept>

namespace neurus::bridge::platform
{

VulkanExternalMemoryPlatform VulkanExternalMemoryForPlatform() noexcept
{
	return {Backend::CUDA, VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME,
		VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT};
}

bool VulkanExternalMemoryConfigurationReady() noexcept { return true; }

std::uint64_t ExportVulkanMemoryHandle(VkDevice device, VkDeviceMemory memory,
	VkExternalMemoryHandleTypeFlagBits handleType)
{
	if (handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT)
		throw std::invalid_argument("Unsupported Vulkan external-memory handle type");
	const auto getHandle = reinterpret_cast<PFN_vkGetMemoryWin32HandleKHR>(
		vkGetDeviceProcAddr(device, "vkGetMemoryWin32HandleKHR"));
	if (!getHandle)
		throw std::runtime_error("Vulkan Win32 memory export is unavailable");
	VkMemoryGetWin32HandleInfoKHR info{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR};
	info.memory = memory;
	info.handleType = handleType;
	HANDLE handle = nullptr;
	if (getHandle(device, &info, &handle) != VK_SUCCESS || !handle)
		throw std::runtime_error("Vulkan memory handle export failed");
	DWORD handleFlags = 0;
	if (!GetHandleInformation(handle, &handleFlags))
	{
		CloseHandle(handle);
		throw std::runtime_error("Vulkan returned an invalid Win32 memory handle");
	}
	return reinterpret_cast<std::uint64_t>(handle);
}

VkDeviceMemory ImportVulkanMemoryHandle(VkDevice, VkPhysicalDevice, VkBuffer,
	VkExternalMemoryHandleTypeFlagBits, std::uint64_t, VkDeviceSize)
{
	throw std::runtime_error("Vulkan memory import is unavailable on this platform");
}

}  // namespace neurus::bridge::platform
