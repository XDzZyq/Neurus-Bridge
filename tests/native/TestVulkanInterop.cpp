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
	appInfo.apiVersion = VK_API_VERSION_1_1;

	VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
	instanceInfo.pApplicationInfo = &appInfo;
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
			require(plan.backend == Backend::CUDA,
				"External memory capability must report the CUDA backend");
			require(!plan.deviceExtensions.empty(),
				"External memory capability must request its device extension");
			require(plan.externalHandleType != static_cast<VkExternalMemoryHandleTypeFlagBits>(0),
				"External memory capability must report its handle type");
		}
		else
		{
			require(plan.backend == Backend::CPU,
				"Missing external memory capability must select the CPU backend");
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
