#include "neurus_bridge/VulkanInterop.hpp"

#include "platforms/VulkanExternalMemory.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

namespace neurus::bridge
{

VulkanInteropPlan QueryVulkanInterop(VkPhysicalDevice physicalDevice)
{
	VulkanInteropPlan plan;
	if (!physicalDevice)
		return plan;
	const platform::VulkanExternalMemoryPlatform platformSupport =
		platform::VulkanExternalMemoryForPlatform();
	if (platformSupport.backend == Backend::Metal)
	{
		plan.backend = Backend::Metal;
		if (!platform::VulkanExternalMemoryConfigurationReady())
			return plan;
	}
	if (!platformSupport.extensionName)
		return plan;

	uint32_t count = 0;
	if (vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &count, nullptr) != VK_SUCCESS || !count)
		return plan;
	std::vector<VkExtensionProperties> available(count);
	if (vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &count, available.data()) != VK_SUCCESS)
		return plan;
	const bool hasExternalMemory = std::any_of(available.begin(), available.end(),
		[&platformSupport](const auto& extension)
		{
			return std::strcmp(extension.extensionName, platformSupport.extensionName) == 0;
		});
	if (!hasExternalMemory)
		return plan;

	VkPhysicalDeviceExternalBufferInfo info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
	info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	info.handleType = platformSupport.handleType;
	VkExternalBufferProperties properties{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
	vkGetPhysicalDeviceExternalBufferProperties(physicalDevice, &info, &properties);
	if (!(properties.externalMemoryProperties.externalMemoryFeatures &
	      VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT))
		return plan;

	plan.backend = platformSupport.backend;
	plan.externalMemory = true;
	plan.externalImport = (properties.externalMemoryProperties.externalMemoryFeatures &
		VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) != 0;
	plan.deviceExtensions.emplace_back(platformSupport.extensionName);
	plan.externalHandleType = platformSupport.handleType;
	return plan;
}

}  // namespace neurus::bridge
