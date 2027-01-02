#include "platforms/VulkanExternalMemory.hpp"

#include <vulkan/vulkan.h>
#include <vulkan/vulkan_metal.h>

#include <limits>
#include <cstdlib>
#include <cctype>
#include <string_view>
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

bool VulkanExternalMemoryConfigurationReady() noexcept
{
	const char* value = std::getenv("MVK_CONFIG_USE_MTLHEAP");
	if (!value)
		return false;
	const std::string_view setting(value);
	if (setting == "0")
		return true;
	constexpr std::string_view expected = "NEVER";
	if (setting.size() != expected.size())
		return false;
	for (std::size_t index = 0; index < expected.size(); ++index)
		if (std::toupper(static_cast<unsigned char>(setting[index])) != expected[index])
			return false;
	return true;
}

std::uint64_t ExportVulkanMemoryHandle(VkDevice device, VkDeviceMemory memory,
	VkExternalMemoryHandleTypeFlagBits handleType)
{
	if (!VulkanExternalMemoryConfigurationReady())
		throw std::runtime_error("Metal/Vulkan external memory requires MVK_CONFIG_USE_MTLHEAP=0 before Vulkan initialization.");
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
	if (!VulkanExternalMemoryConfigurationReady())
		throw std::runtime_error("Metal/Vulkan external memory requires MVK_CONFIG_USE_MTLHEAP=0 before Vulkan initialization.");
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
	// An allocation smaller than the Vulkan buffer requirement cannot be bound.
	if (allocationSize < requirements.size)
		throw std::invalid_argument("Metal import allocation size is smaller than Vulkan buffer requirements");
	const std::uint32_t typeBits = properties.memoryTypeBits & requirements.memoryTypeBits;
	if (!typeBits)
		throw std::runtime_error("Failed to import Vulkan Metal memory");
	const std::uint32_t memoryType = SelectMemoryType(physicalDevice, typeBits);
	VkPhysicalDeviceMemoryProperties memoryProperties{};
	vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memoryProperties);
	if (memoryType >= memoryProperties.memoryTypeCount ||
		(typeBits & (1u << memoryType)) == 0)
		throw std::runtime_error("Failed to import Vulkan Metal memory: invalid memory type");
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
