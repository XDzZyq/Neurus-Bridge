#include "neurus_bridge/VulkanInterop.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace neurus::bridge;

namespace {

void require(bool condition, const char* message)
{
	if (!condition)
		throw std::runtime_error(message);
}

void checkNullPhysicalDevice()
{
	const VulkanInteropPlan plan = QueryVulkanInterop(VK_NULL_HANDLE);
	require(plan.backend == Backend::CPU, "Null physical device must select the CPU backend");
	require(!plan.externalMemory, "Null physical device must not report external memory");
	require(!plan.externalImport, "Null physical device must not report external import");
	require(plan.deviceExtensions.empty(),
		"Null physical device must not request device extensions");
	require(plan.externalHandleType == static_cast<VkExternalMemoryHandleTypeFlagBits>(0),
		"Null physical device must not report an external handle type");
}

void checkAvailableDevices()
{
	VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
	appInfo.pApplicationName = "NeurusBridgeVulkanTest";
	appInfo.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
	appInfo.pEngineName = "NeurusBridge";
	appInfo.engineVersion = VK_MAKE_VERSION(0, 1, 0);
	appInfo.apiVersion = VK_API_VERSION_1_2;

	VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
	instanceInfo.pApplicationInfo = &appInfo;
#ifdef __APPLE__
	const char* instanceExtensions[] = {VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME};
	instanceInfo.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
	instanceInfo.enabledExtensionCount = 1;
	instanceInfo.ppEnabledExtensionNames = instanceExtensions;
#endif
	VkInstance instance = VK_NULL_HANDLE;
	const VkResult createResult = vkCreateInstance(&instanceInfo, nullptr, &instance);
	if (createResult != VK_SUCCESS)
	{
		std::cout << "No Vulkan instance available; null-device capability checks passed\n";
		return;
	}

	uint32_t deviceCount = 0;
	if (vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr) != VK_SUCCESS ||
	    deviceCount == 0)
	{
		vkDestroyInstance(instance, nullptr);
		std::cout << "No Vulkan physical devices available; null-device capability checks passed\n";
		return;
	}

	std::vector<VkPhysicalDevice> devices;
	VkResult enumerateResult = vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr);
	if (enumerateResult == VK_SUCCESS && deviceCount != 0)
	{
		devices.resize(deviceCount);
		enumerateResult = vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data());
	}
	if (enumerateResult != VK_SUCCESS)
		devices.clear();

	std::uint32_t reportedExternal = 0;
	for (const VkPhysicalDevice physicalDevice : devices)
	{
		const VulkanInteropPlan plan = QueryVulkanInterop(physicalDevice);
		if (plan.externalMemory)
		{
			++reportedExternal;
#ifdef __APPLE__
			require(plan.backend == Backend::Metal,
				"External memory capability must report the Metal backend");
			require(plan.externalHandleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT,
				"External memory capability must report the MTLBuffer handle type");
			VkPhysicalDeviceDriverProperties driverProperties{
				VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
			VkPhysicalDeviceProperties2 deviceProperties{
				VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
			deviceProperties.pNext = &driverProperties;
			vkGetPhysicalDeviceProperties2(physicalDevice, &deviceProperties);
			if (driverProperties.driverID == VK_DRIVER_ID_MOLTENVK)
			{
				require(plan.externalImport,
					"MoltenVK external memory capability must report importability");
			}
#else
			require(plan.backend == Backend::CUDA,
				"External memory capability must report the CUDA backend");
#endif
			require(!plan.deviceExtensions.empty(),
				"External memory capability must request its device extension");
			require(plan.externalHandleType != static_cast<VkExternalMemoryHandleTypeFlagBits>(0),
				"External memory capability must report its handle type");
		}
		else
		{
	#ifdef __APPLE__
			require(plan.backend == Backend::Metal,
				"macOS must identify Metal even when external memory is unavailable");
	#else
			require(plan.backend == Backend::CPU,
				"Missing external memory capability must select the CPU backend");
	#endif
			require(!plan.externalImport,
				"Missing external memory capability must not report importability");
			require(plan.deviceExtensions.empty(),
				"Missing external memory capability must not request device extensions");
			require(plan.externalHandleType == static_cast<VkExternalMemoryHandleTypeFlagBits>(0),
				"Missing external memory capability must not report an external handle type");
		}
	}
	vkDestroyInstance(instance, nullptr);
	std::cout << "Vulkan interop capability checks passed (" << deviceCount
	          << " device(s), " << reportedExternal
	          << " reporting transfer export)\n";
}

} // namespace

int main()
{
	try
	{
		checkNullPhysicalDevice();
		checkAvailableDevices();
		return 0;
	}
	catch (const std::exception& error)
	{
		std::cerr << error.what() << '\n';
		return 1;
	}
}
