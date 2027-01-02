#include "platforms/VulkanExternalMemory.hpp"

#include <vulkan/vulkan.h>
#include <vulkan/vulkan_metal.h>

#include <limits>
#include <stdexcept>

namespace neurus::bridge::platform
{

namespace
{

std::uint32_t SelectMemoryType(VkPhysicalDevice physicalDevice, std::uint32_t typeBits)
{
	VkPhysicalDeviceMemoryProperties properties{};
	vkGetPhysicalDeviceMemoryProperties(physicalDevice, &properties);
	const std::uint32_t invalid = std::numeric_limits<std::uint32_t>::max();
	std::uint32_t fallback = invalid;
	for (std::uint32_t index = 0; index < properties.memoryTypeCount; ++index)
	{
		if ((typeBits & (1u << index)) == 0)
			continue;
		if ((properties.memoryTypes[index].propertyFlags &
			(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) ==
			(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
			return index;
		if ((properties.memoryTypes[index].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
			fallback == invalid)
			fallback = index;
	}
	if (fallback == invalid)
		throw std::runtime_error("Vulkan buffer has no compatible memory type");
	return fallback;
}

}  // namespace

VulkanExternalMemoryPlatform VulkanExternalMemoryForPlatform() noexcept
{
	return {Backend::Metal, VK_EXT_EXTERNAL_MEMORY_METAL_EXTENSION_NAME,
		VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT};
}

std::uint64_t ExportVulkanMemoryHandle(VkDevice device, VkDeviceMemory memory,
	VkExternalMemoryHandleTypeFlagBits handleType)
{
	if (handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT)
		throw std::invalid_argument("Unsupported Vulkan external-memory handle type");
	const auto getHandle = reinterpret_cast<PFN_vkGetMemoryMetalHandleEXT>(
		vkGetDeviceProcAddr(device, "vkGetMemoryMetalHandleEXT"));
	if (!getHandle)
		throw std::runtime_error("Vulkan Metal memory handle export failed");
	VkMemoryGetMetalHandleInfoEXT info{VK_STRUCTURE_TYPE_MEMORY_GET_METAL_HANDLE_INFO_EXT};
	info.memory = memory;
	info.handleType = handleType;
	void* handle = nullptr;
	if (getHandle(device, &info, &handle) != VK_SUCCESS || !handle)
		throw std::runtime_error("Vulkan Metal memory handle export failed");
	return reinterpret_cast<std::uint64_t>(handle);
}

VkDeviceMemory ImportVulkanMemoryHandle(VkDevice device, VkPhysicalDevice physicalDevice,
	VkBuffer buffer, VkExternalMemoryHandleTypeFlagBits handleType,
	std::uint64_t nativeHandle, VkDeviceSize allocationSize)
{
	if (handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT || !nativeHandle)
		throw std::runtime_error("Failed to import Vulkan Metal memory");
	const auto getProperties = reinterpret_cast<PFN_vkGetMemoryMetalHandlePropertiesEXT>(
		vkGetDeviceProcAddr(device, "vkGetMemoryMetalHandlePropertiesEXT"));
	if (!getProperties)
		throw std::runtime_error("Failed to import Vulkan Metal memory");
	VkMemoryMetalHandlePropertiesEXT properties{VK_STRUCTURE_TYPE_MEMORY_METAL_HANDLE_PROPERTIES_EXT};
	if (getProperties(device, handleType, reinterpret_cast<const void*>(nativeHandle),
		&properties) != VK_SUCCESS)
		throw std::runtime_error("Failed to import Vulkan Metal memory");
	VkMemoryRequirements requirements{};
	vkGetBufferMemoryRequirements(device, buffer, &requirements);
	const std::uint32_t typeBits = properties.memoryTypeBits & requirements.memoryTypeBits;
	if (!typeBits)
		throw std::runtime_error("Failed to import Vulkan Metal memory");
	const std::uint32_t memoryType = SelectMemoryType(physicalDevice, typeBits);
	VkImportMemoryMetalHandleInfoEXT importInfo{VK_STRUCTURE_TYPE_IMPORT_MEMORY_METAL_HANDLE_INFO_EXT};
	importInfo.handleType = handleType;
	importInfo.handle = reinterpret_cast<void*>(nativeHandle);
	VkMemoryAllocateInfo allocateInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
	allocateInfo.pNext = &importInfo;
	allocateInfo.allocationSize = allocationSize;
	allocateInfo.memoryTypeIndex = memoryType;
	VkDeviceMemory memory = VK_NULL_HANDLE;
	if (vkAllocateMemory(device, &allocateInfo, nullptr, &memory) != VK_SUCCESS)
		throw std::runtime_error("Failed to import Vulkan Metal memory");
	return memory;
}

}  // namespace neurus::bridge::platform
