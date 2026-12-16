#include "platform/VulkanInterop.hpp"

#include <Windows.h>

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
	const bool hasWin32 = std::any_of(available.begin(), available.end(), [](const auto& extension)
	{
		return std::strcmp(extension.extensionName, VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME) == 0;
	});
	if (!hasWin32)
		return plan;

	VkPhysicalDeviceExternalBufferInfo info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
	info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
	VkExternalBufferProperties properties{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
	vkGetPhysicalDeviceExternalBufferProperties(physicalDevice, &info, &properties);
	if (!(properties.externalMemoryProperties.externalMemoryFeatures &
	      VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT))
		return plan;

	plan.backend = Backend::Cuda;
	plan.externalMemory = true;
	plan.deviceExtensions.emplace_back(VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME);
	plan.externalHandleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
	return plan;
}

std::uint64_t ExportMemoryHandle(VkDevice device, VkDeviceMemory memory,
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

void CloseMemoryHandle(std::uint64_t handle) noexcept
{
	if (!handle)
		return;
	HANDLE native = reinterpret_cast<HANDLE>(handle);
	DWORD flags = 0;
	if (GetHandleInformation(native, &flags))
		CloseHandle(native);
}

}  // namespace neurus::bridge::platform
