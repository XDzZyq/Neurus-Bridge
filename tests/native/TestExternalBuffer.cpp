#include "neurus_bridge/ExternalBuffer.hpp"
#include "neurus_bridge/ExternalBufferPool.hpp"
#include "neurus_bridge/VulkanInterop.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace neurus::bridge;

namespace neurus::bridge
{
struct ExternalBufferTestAccess
{
	static VkBuffer Buffer(const ExternalBuffer& buffer) { return buffer.m_buffer; }
};
}

namespace {

constexpr std::uint32_t kInvalidIndex = std::numeric_limits<std::uint32_t>::max();

void require(bool condition, const char* message)
{
	if (!condition)
		throw std::runtime_error(message);
}

template<class Exception, class Function>
void rejects(Function function)
{
	try { function(); }
	catch (const Exception&) { return; }
	throw std::runtime_error("Expected exception was not raised");
}

template<class Handle>
Handle NonnullHandle()
{
	if constexpr (std::is_pointer_v<Handle>)
		return reinterpret_cast<Handle>(static_cast<std::uintptr_t>(1));
	else
		return static_cast<Handle>(1);
}

bool HasInstanceLayer(const char* name)
{
	std::uint32_t count = 0;
	if (vkEnumerateInstanceLayerProperties(&count, nullptr) != VK_SUCCESS || count == 0)
		return false;
	std::vector<VkLayerProperties> properties(count);
	if (vkEnumerateInstanceLayerProperties(&count, properties.data()) != VK_SUCCESS)
		return false;
	return std::any_of(properties.begin(), properties.end(),
		[name](const VkLayerProperties& property)
		{
			return std::strcmp(property.layerName, name) == 0;
		});
}

bool HasInstanceExtension(const char* name)
{
	std::uint32_t count = 0;
	if (vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr) != VK_SUCCESS ||
	    count == 0)
		return false;
	std::vector<VkExtensionProperties> properties(count);
	if (vkEnumerateInstanceExtensionProperties(nullptr, &count, properties.data()) != VK_SUCCESS)
		return false;
	return std::any_of(properties.begin(), properties.end(),
		[name](const VkExtensionProperties& property)
		{
			return std::strcmp(property.extensionName, name) == 0;
		});
}

bool HasDeviceExtension(VkPhysicalDevice physicalDevice, const char* name)
{
	std::uint32_t count = 0;
	if (vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &count, nullptr) != VK_SUCCESS ||
	    count == 0)
		return false;
	std::vector<VkExtensionProperties> properties(count);
	if (vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &count, properties.data()) !=
	    VK_SUCCESS)
		return false;
	return std::any_of(properties.begin(), properties.end(),
		[name](const VkExtensionProperties& property)
		{
			return std::strcmp(property.extensionName, name) == 0;
		});
}

VKAPI_ATTR VkBool32 VKAPI_CALL DebugUtilsCallback(
	VkDebugUtilsMessageSeverityFlagBitsEXT severity,
	VkDebugUtilsMessageTypeFlagsEXT,
	const VkDebugUtilsMessengerCallbackDataEXT* callbackData,
	void* userData)
{
	if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0)
	{
		if (userData)
			++*static_cast<int*>(userData);
		if (callbackData && callbackData->pMessage)
			std::cerr << "Vulkan validation error: " << callbackData->pMessage << '\n';
	}
	return VK_FALSE;
}

std::uint32_t FindTransferQueueFamily(VkPhysicalDevice physicalDevice)
{
	std::uint32_t count = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &count, nullptr);
	if (!count)
		return kInvalidIndex;
	std::vector<VkQueueFamilyProperties> families(count);
	vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &count, families.data());
	for (std::uint32_t i = 0; i < count; ++i)
	{
		if (families[i].queueCount == 0)
			continue;
		if ((families[i].queueFlags &
		     (VK_QUEUE_TRANSFER_BIT | VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) != 0)
			return i;
	}
	return kInvalidIndex;
}

VkDevice CreateDeviceFor(VkPhysicalDevice physicalDevice, std::uint32_t queueFamilyIndex,
	const std::vector<const char*>& extensions)
{
	std::vector<const char*> enabledExtensions = extensions;
	if (HasDeviceExtension(physicalDevice, "VK_KHR_portability_subset"))
	{
		const bool alreadyEnabled = std::any_of(enabledExtensions.begin(), enabledExtensions.end(),
			[](const char* extension)
			{
				return std::strcmp(extension, "VK_KHR_portability_subset") == 0;
			});
		if (!alreadyEnabled)
			enabledExtensions.push_back("VK_KHR_portability_subset");
	}
	const float priority = 1.0f;
	VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
	queueInfo.queueFamilyIndex = queueFamilyIndex;
	queueInfo.queueCount = 1;
	queueInfo.pQueuePriorities = &priority;
	VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
	deviceInfo.queueCreateInfoCount = 1;
	deviceInfo.pQueueCreateInfos = &queueInfo;
	deviceInfo.enabledExtensionCount = static_cast<std::uint32_t>(enabledExtensions.size());
	deviceInfo.ppEnabledExtensionNames =
		enabledExtensions.empty() ? nullptr : enabledExtensions.data();
	VkDevice device = VK_NULL_HANDLE;
	if (vkCreateDevice(physicalDevice, &deviceInfo, nullptr, &device) != VK_SUCCESS)
		return VK_NULL_HANDLE;
	return device;
}

struct TestContext
{
	VkInstance instance = VK_NULL_HANDLE;
	VkDebugUtilsMessengerEXT debugMessenger = VK_NULL_HANDLE;
	VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
	VkDevice device = VK_NULL_HANDLE;
	VkQueue queue = VK_NULL_HANDLE;
	std::uint32_t queueFamilyIndex = 0;
	VkCommandPool commandPool = VK_NULL_HANDLE;
	VkPhysicalDeviceMemoryProperties memoryProperties{};
	int validationErrors = 0;

	TestContext() = default;
	~TestContext() { Destroy(); }
	TestContext(const TestContext&) = delete;
	TestContext& operator=(const TestContext&) = delete;

	bool Initialize()
	{
		if (!CreateInstance())
			return false;
		std::uint32_t deviceCount = 0;
		if (vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr) != VK_SUCCESS ||
		    deviceCount == 0)
			return false;
		std::vector<VkPhysicalDevice> devices(deviceCount);
		if (vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data()) != VK_SUCCESS)
			return false;
		const std::vector<const char*> noExtensions;
		for (const VkPhysicalDevice candidate : devices)
		{
			const std::uint32_t family = FindTransferQueueFamily(candidate);
			if (family == kInvalidIndex)
				continue;
			const VkDevice created = CreateDeviceFor(candidate, family, noExtensions);
			if (!created)
				continue;
			VkQueue createdQueue = VK_NULL_HANDLE;
			vkGetDeviceQueue(created, family, 0, &createdQueue);
			if (!createdQueue)
			{
				vkDestroyDevice(created, nullptr);
				continue;
			}
			VkCommandPool pool = VK_NULL_HANDLE;
			VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
			poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
			poolInfo.queueFamilyIndex = family;
			if (vkCreateCommandPool(created, &poolInfo, nullptr, &pool) != VK_SUCCESS)
			{
				vkDestroyDevice(created, nullptr);
				continue;
			}
			physicalDevice = candidate;
			device = created;
			queue = createdQueue;
			queueFamilyIndex = family;
			commandPool = pool;
			vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memoryProperties);
			return true;
		}
		return false;
	}

	bool Available() const { return device != VK_NULL_HANDLE; }

	bool EnableExtensions(const std::vector<const char*>& extensions)
	{
		VkDevice replacement = CreateDeviceFor(physicalDevice, queueFamilyIndex, extensions);
		if (!replacement)
			return false;
		VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
		poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
		poolInfo.queueFamilyIndex = queueFamilyIndex;
		VkCommandPool replacementPool = VK_NULL_HANDLE;
		if (vkCreateCommandPool(replacement, &poolInfo, nullptr, &replacementPool) != VK_SUCCESS)
		{
			vkDestroyDevice(replacement, nullptr);
			return false;
		}
		vkDestroyCommandPool(device, commandPool, nullptr);
		vkDestroyDevice(device, nullptr);
		device = replacement;
		commandPool = replacementPool;
		vkGetDeviceQueue(device, queueFamilyIndex, 0, &queue);
		return true;
	}

	void RequireNoValidationErrors() const
	{
		if (validationErrors != 0)
			throw std::runtime_error("Vulkan validation reported errors during external-buffer checks");
	}

	VkCommandBuffer AllocateCommandBuffer() const
	{
		VkCommandBufferAllocateInfo allocateInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
		allocateInfo.commandPool = commandPool;
		allocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		allocateInfo.commandBufferCount = 1;
		VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
		if (vkAllocateCommandBuffers(device, &allocateInfo, &commandBuffer) != VK_SUCCESS)
			throw std::runtime_error("Failed to allocate Vulkan command buffer");
		return commandBuffer;
	}

	VkCommandBuffer BeginOneTimeCommandBuffer() const
	{
		VkCommandBuffer commandBuffer = AllocateCommandBuffer();
		VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
		beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		if (vkBeginCommandBuffer(commandBuffer, &beginInfo) != VK_SUCCESS)
		{
			vkFreeCommandBuffers(device, commandPool, 1, &commandBuffer);
			throw std::runtime_error("Failed to begin Vulkan command buffer");
		}
		return commandBuffer;
	}

	void SubmitAndWait(VkCommandBuffer commandBuffer) const
	{
		if (vkEndCommandBuffer(commandBuffer) != VK_SUCCESS)
			throw std::runtime_error("Failed to end Vulkan command buffer");
		VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
		VkFence fence = VK_NULL_HANDLE;
		if (vkCreateFence(device, &fenceInfo, nullptr, &fence) != VK_SUCCESS)
			throw std::runtime_error("Failed to create Vulkan fence");
		VkSubmitInfo submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
		submitInfo.commandBufferCount = 1;
		submitInfo.pCommandBuffers = &commandBuffer;
		const VkResult submitResult = vkQueueSubmit(queue, 1, &submitInfo, fence);
		if (submitResult != VK_SUCCESS)
		{
			vkDestroyFence(device, fence, nullptr);
			throw std::runtime_error("Failed to submit Vulkan command buffer");
		}
		const VkResult waitResult = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
		vkDestroyFence(device, fence, nullptr);
		if (waitResult != VK_SUCCESS)
			throw std::runtime_error("Failed to wait for Vulkan fence");
		vkFreeCommandBuffers(device, commandPool, 1, &commandBuffer);
	}

private:
	bool CreateInstance()
	{
		std::vector<const char*> layers;
		if (HasInstanceLayer("VK_LAYER_KHRONOS_validation"))
			layers.push_back("VK_LAYER_KHRONOS_validation");
		const bool debugUtilsAvailable = HasInstanceExtension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
		const bool portabilityAvailable =
			HasInstanceExtension(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
		std::vector<const char*> extensions;
		if (debugUtilsAvailable)
			extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
		if (portabilityAvailable)
			extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);

		VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
		appInfo.pApplicationName = "NeurusBridgeVulkanBufferTest";
		appInfo.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
		appInfo.pEngineName = "NeurusBridge";
		appInfo.engineVersion = VK_MAKE_VERSION(0, 1, 0);
		appInfo.apiVersion = VK_API_VERSION_1_1;

		VkInstanceCreateInfo createInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
		createInfo.flags = portabilityAvailable
			? VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR : 0;
		createInfo.pApplicationInfo = &appInfo;
		createInfo.enabledLayerCount = static_cast<std::uint32_t>(layers.size());
		createInfo.ppEnabledLayerNames = layers.empty() ? nullptr : layers.data();
		createInfo.enabledExtensionCount = static_cast<std::uint32_t>(extensions.size());
		createInfo.ppEnabledExtensionNames = extensions.empty() ? nullptr : extensions.data();
		if (vkCreateInstance(&createInfo, nullptr, &instance) != VK_SUCCESS)
		{
			instance = VK_NULL_HANDLE;
			if (layers.empty())
				return false;
			createInfo.enabledLayerCount = 0;
			createInfo.ppEnabledLayerNames = nullptr;
			if (vkCreateInstance(&createInfo, nullptr, &instance) != VK_SUCCESS)
			{
				instance = VK_NULL_HANDLE;
				return false;
			}
		}
		if (debugUtilsAvailable)
			CreateDebugMessenger();
		return true;
	}

	void CreateDebugMessenger()
	{
		const auto createMessenger = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
			vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
		if (!createMessenger)
			return;
		VkDebugUtilsMessengerCreateInfoEXT messengerInfo{
			VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
		messengerInfo.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
		messengerInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
			VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
			VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
		messengerInfo.pfnUserCallback = DebugUtilsCallback;
		messengerInfo.pUserData = &validationErrors;
		if (createMessenger(instance, &messengerInfo, nullptr, &debugMessenger) != VK_SUCCESS)
			debugMessenger = VK_NULL_HANDLE;
	}

	void Destroy()
	{
		if (device != VK_NULL_HANDLE)
		{
			vkDeviceWaitIdle(device);
			if (commandPool != VK_NULL_HANDLE)
				vkDestroyCommandPool(device, commandPool, nullptr);
			commandPool = VK_NULL_HANDLE;
			vkDestroyDevice(device, nullptr);
			device = VK_NULL_HANDLE;
		}
		if (debugMessenger != VK_NULL_HANDLE && instance != VK_NULL_HANDLE)
		{
			const auto destroyMessenger = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
				vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
			if (destroyMessenger)
				destroyMessenger(instance, debugMessenger, nullptr);
			debugMessenger = VK_NULL_HANDLE;
		}
		if (instance != VK_NULL_HANDLE)
		{
			vkDestroyInstance(instance, nullptr);
			instance = VK_NULL_HANDLE;
		}
	}
};

std::uint32_t FindMemoryType(const VkPhysicalDeviceMemoryProperties& properties,
	std::uint32_t typeBits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred = 0)
{
	std::uint32_t fallback = kInvalidIndex;
	for (std::uint32_t i = 0; i < properties.memoryTypeCount; ++i)
	{
		if ((typeBits & (1u << i)) == 0)
			continue;
		const VkMemoryPropertyFlags flags = properties.memoryTypes[i].propertyFlags;
		if ((flags & required) != required)
			continue;
		if (preferred != 0 && (flags & preferred) == preferred)
			return i;
		if (fallback == kInvalidIndex)
			fallback = i;
	}
	return fallback;
}

struct TestBuffer
{
	VkDevice device = VK_NULL_HANDLE;
	VkBuffer buffer = VK_NULL_HANDLE;
	VkDeviceMemory memory = VK_NULL_HANDLE;
	void* mapped = nullptr;

	TestBuffer() = default;
	TestBuffer(const TestBuffer&) = delete;
	TestBuffer& operator=(const TestBuffer&) = delete;
	TestBuffer(TestBuffer&& other) noexcept { *this = std::move(other); }
	TestBuffer& operator=(TestBuffer&& other) noexcept
	{
		if (this != &other)
		{
			Destroy();
			device = std::exchange(other.device, VK_NULL_HANDLE);
			buffer = std::exchange(other.buffer, VK_NULL_HANDLE);
			memory = std::exchange(other.memory, VK_NULL_HANDLE);
			mapped = std::exchange(other.mapped, nullptr);
		}
		return *this;
	}
	~TestBuffer() { Destroy(); }

	void Destroy()
	{
		if (mapped && device != VK_NULL_HANDLE && memory != VK_NULL_HANDLE)
			vkUnmapMemory(device, memory);
		mapped = nullptr;
		if (device != VK_NULL_HANDLE && buffer != VK_NULL_HANDLE)
			vkDestroyBuffer(device, buffer, nullptr);
		buffer = VK_NULL_HANDLE;
		if (device != VK_NULL_HANDLE && memory != VK_NULL_HANDLE)
			vkFreeMemory(device, memory, nullptr);
		memory = VK_NULL_HANDLE;
		device = VK_NULL_HANDLE;
	}
};

struct TestImage
{
	VkDevice device = VK_NULL_HANDLE;
	VkImage image = VK_NULL_HANDLE;
	VkDeviceMemory memory = VK_NULL_HANDLE;

	TestImage() = default;
	TestImage(const TestImage&) = delete;
	TestImage& operator=(const TestImage&) = delete;
	TestImage(TestImage&& other) noexcept { *this = std::move(other); }
	TestImage& operator=(TestImage&& other) noexcept
	{
		if (this != &other)
		{
			Destroy();
			device = std::exchange(other.device, VK_NULL_HANDLE);
			image = std::exchange(other.image, VK_NULL_HANDLE);
			memory = std::exchange(other.memory, VK_NULL_HANDLE);
		}
		return *this;
	}
	~TestImage() { Destroy(); }

	void Destroy()
	{
		if (device != VK_NULL_HANDLE && image != VK_NULL_HANDLE)
			vkDestroyImage(device, image, nullptr);
		image = VK_NULL_HANDLE;
		if (device != VK_NULL_HANDLE && memory != VK_NULL_HANDLE)
			vkFreeMemory(device, memory, nullptr);
		memory = VK_NULL_HANDLE;
		device = VK_NULL_HANDLE;
	}
};

TestBuffer CreateHostVisibleBuffer(TestContext& context, VkDeviceSize size, VkBufferUsageFlags usage)
{
	TestBuffer result;
	result.device = context.device;
	VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
	bufferInfo.size = size;
	bufferInfo.usage = usage;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	if (vkCreateBuffer(context.device, &bufferInfo, nullptr, &result.buffer) != VK_SUCCESS)
		throw std::runtime_error("Failed to create test buffer");
	VkMemoryRequirements requirements{};
	vkGetBufferMemoryRequirements(context.device, result.buffer, &requirements);
	const std::uint32_t memoryType = FindMemoryType(context.memoryProperties,
		requirements.memoryTypeBits,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
		VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	if (memoryType == kInvalidIndex)
		throw std::runtime_error("No host-visible coherent memory type for test buffer");
	VkMemoryAllocateInfo allocateInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
	allocateInfo.allocationSize = requirements.size;
	allocateInfo.memoryTypeIndex = memoryType;
	if (vkAllocateMemory(context.device, &allocateInfo, nullptr, &result.memory) != VK_SUCCESS)
		throw std::runtime_error("Failed to allocate test buffer memory");
	if (vkBindBufferMemory(context.device, result.buffer, result.memory, 0) != VK_SUCCESS)
		throw std::runtime_error("Failed to bind test buffer memory");
	if (vkMapMemory(context.device, result.memory, 0, VK_WHOLE_SIZE, 0, &result.mapped) != VK_SUCCESS)
		throw std::runtime_error("Failed to map test buffer memory");
	return result;
}

TestImage CreateTestImage(TestContext& context, VkFormat format, VkExtent2D extent)
{
	TestImage result;
	result.device = context.device;
	VkImageCreateInfo imageInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
	imageInfo.imageType = VK_IMAGE_TYPE_2D;
	imageInfo.format = format;
	imageInfo.extent = VkExtent3D{extent.width, extent.height, 1};
	imageInfo.mipLevels = 1;
	imageInfo.arrayLayers = 1;
	imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
	imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
	imageInfo.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
	imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	if (vkCreateImage(context.device, &imageInfo, nullptr, &result.image) != VK_SUCCESS)
		throw std::runtime_error("Failed to create test image");
	VkMemoryRequirements requirements{};
	vkGetImageMemoryRequirements(context.device, result.image, &requirements);
	const std::uint32_t memoryType = FindMemoryType(context.memoryProperties,
		requirements.memoryTypeBits, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	if (memoryType == kInvalidIndex)
		throw std::runtime_error("No compatible memory type for test image");
	VkMemoryAllocateInfo allocateInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
	allocateInfo.allocationSize = requirements.size;
	allocateInfo.memoryTypeIndex = memoryType;
	if (vkAllocateMemory(context.device, &allocateInfo, nullptr, &result.memory) != VK_SUCCESS)
		throw std::runtime_error("Failed to allocate test image memory");
	if (vkBindImageMemory(context.device, result.image, result.memory, 0) != VK_SUCCESS)
		throw std::runtime_error("Failed to bind test image memory");
	return result;
}

void RecordTestBufferBarrier(VkCommandBuffer commandBuffer, VkBuffer buffer,
	VkPipelineStageFlags sourceStage, VkAccessFlags sourceAccess,
	VkPipelineStageFlags destinationStage, VkAccessFlags destinationAccess)
{
	VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
	barrier.srcAccessMask = sourceAccess;
	barrier.dstAccessMask = destinationAccess;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer = buffer;
	barrier.offset = 0;
	barrier.size = VK_WHOLE_SIZE;
	vkCmdPipelineBarrier(commandBuffer, sourceStage, destinationStage, 0, 0, nullptr, 1,
		&barrier, 0, nullptr);
}

void RecordImageBarrier(VkCommandBuffer commandBuffer, VkImage image,
	VkImageAspectFlags aspectMask, VkImageLayout oldLayout, VkImageLayout newLayout,
	VkPipelineStageFlags sourceStage, VkAccessFlags sourceAccess,
	VkPipelineStageFlags destinationStage, VkAccessFlags destinationAccess)
{
	VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
	barrier.srcAccessMask = sourceAccess;
	barrier.dstAccessMask = destinationAccess;
	barrier.oldLayout = oldLayout;
	barrier.newLayout = newLayout;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.image = image;
	barrier.subresourceRange.aspectMask = aspectMask;
	barrier.subresourceRange.baseMipLevel = 0;
	barrier.subresourceRange.levelCount = 1;
	barrier.subresourceRange.baseArrayLayer = 0;
	barrier.subresourceRange.layerCount = 1;
	vkCmdPipelineBarrier(commandBuffer, sourceStage, destinationStage, 0, 0, nullptr, 0,
		nullptr, 1, &barrier);
}

VkBufferImageCopy MakeBufferImageCopy(VkImageAspectFlags aspectMask, VkExtent2D extent)
{
	VkBufferImageCopy copy{};
	copy.bufferOffset = 0;
	copy.bufferRowLength = 0;
	copy.bufferImageHeight = 0;
	copy.imageSubresource.aspectMask = aspectMask;
	copy.imageSubresource.mipLevel = 0;
	copy.imageSubresource.baseArrayLayer = 0;
	copy.imageSubresource.layerCount = 1;
	copy.imageOffset = VkOffset3D{0, 0, 0};
	copy.imageExtent = VkExtent3D{extent.width, extent.height, 1};
	return copy;
}

void checkInvalidArguments()
{
	const VkDevice device = NonnullHandle<VkDevice>();
	const VkPhysicalDevice physicalDevice = NonnullHandle<VkPhysicalDevice>();
	const BackendSelection cpu{Backend::CPU, 0, DeviceUUID{}};
	const BackendSelection cpuInvalid{Backend::CPU, 1, DeviceUUID{}};
	const BackendSelection cudaInvalid{Backend::CUDA, -1, DeviceUUID{}};
	rejects<std::invalid_argument>([&]
	{
		ExternalBuffer buffer(VK_NULL_HANDLE, physicalDevice, cpu, 16, 1);
	});
	rejects<std::invalid_argument>([&]
	{
		ExternalBuffer buffer(device, VK_NULL_HANDLE, cpu, 16, 1);
	});
	rejects<std::invalid_argument>([&]
	{
		ExternalBuffer buffer(device, physicalDevice, cpu, 0, 1);
	});
	rejects<std::invalid_argument>([&]
	{
		ExternalBuffer buffer(device, physicalDevice, cpu, 16, 0);
	});
	rejects<std::invalid_argument>([&]
	{
		ExternalBuffer buffer(device, physicalDevice, cpuInvalid, 16, 1);
	});
	rejects<std::invalid_argument>([&]
	{
		ExternalBuffer buffer(device, physicalDevice, cudaInvalid, 16, 1);
	});
}

void checkCPUAllocationAndView(TestContext& context)
{
	DeviceUUID uuid{};
	for (std::uint8_t i = 0; i < uuid.size(); ++i)
		uuid[i] = static_cast<std::uint8_t>(i + 1);
	const BackendSelection selection{Backend::CPU, 0, uuid};
	constexpr std::uint64_t kByteSize = 256;
	constexpr std::uint64_t kGeneration = 7;
	{
		ExternalBuffer original(context.device, context.physicalDevice, selection, kByteSize,
			kGeneration, "CpuExternalBuffer");
		require(original.Selection().backend == Backend::CPU &&
			original.Selection().deviceIndex == 0 &&
			original.Selection().deviceUUID == uuid,
			"CPU external buffer must preserve its backend selection");
		require(original.Generation() == kGeneration && original.ByteSize() == kByteSize,
			"CPU external buffer metadata mismatch");
		const ExternalMemoryView view = original.View();
		require(view.kind == ExternalMemoryKind::HostPointer,
			"CPU external buffer view must expose a host pointer");
		require(view.nativeHandle != 0, "CPU external buffer mapped address must be nonzero");
		require(view.allocationSize >= kByteSize,
			"CPU external buffer allocation size must cover its byte size");
		auto* bytes = reinterpret_cast<std::uint8_t*>(
			static_cast<std::uintptr_t>(view.nativeHandle));
		for (std::uint64_t i = 0; i < kByteSize; ++i)
			bytes[i] = static_cast<std::uint8_t>((i * 5u + 1u) & 0xFFu);
		for (std::uint64_t i = 0; i < kByteSize; ++i)
		{
			require(bytes[i] == static_cast<std::uint8_t>((i * 5u + 1u) & 0xFFu),
				"CPU external buffer mapped memory must be host readable and writable");
		}

		ExternalBuffer moved(std::move(original));
		const ExternalMemoryView movedView = moved.View();
		require(movedView.kind == ExternalMemoryKind::HostPointer &&
			movedView.nativeHandle == view.nativeHandle &&
			movedView.allocationSize == view.allocationSize,
			"Moved-to external buffer must keep the original view");
		require(moved.Selection().deviceUUID == uuid &&
			moved.Generation() == kGeneration && moved.ByteSize() == kByteSize,
			"Moved-to external buffer must keep its metadata");
		const auto* movedBytes = reinterpret_cast<const std::uint8_t*>(
			static_cast<std::uintptr_t>(movedView.nativeHandle));
		for (std::uint64_t i = 0; i < kByteSize; ++i)
		{
			require(movedBytes[i] == static_cast<std::uint8_t>((i * 5u + 1u) & 0xFFu),
				"Moved-to external buffer must preserve mapped contents");
		}

		{
			ExternalBuffer replacement(context.device, context.physicalDevice, selection,
				kByteSize * 2, kGeneration + 1, "CpuReplacement");
			const ExternalMemoryView replacementView = replacement.View();
			require(replacementView.nativeHandle != view.nativeHandle,
				"Replacement external buffer must have distinct mapped memory");
			auto* replacementBytes = reinterpret_cast<std::uint8_t*>(
				static_cast<std::uintptr_t>(replacementView.nativeHandle));
			for (std::uint64_t i = 0; i < kByteSize * 2; ++i)
				replacementBytes[i] = static_cast<std::uint8_t>((i * 3u + 9u) & 0xFFu);
			moved = std::move(replacement);
			const ExternalMemoryView assignedView = moved.View();
			require(assignedView.kind == ExternalMemoryKind::HostPointer &&
				assignedView.nativeHandle == replacementView.nativeHandle &&
				assignedView.allocationSize == replacementView.allocationSize,
				"Move-assigned external buffer must take the replacement view");
			require(moved.Generation() == kGeneration + 1 && moved.ByteSize() == kByteSize * 2,
				"Move-assigned external buffer must take the replacement metadata");
			const auto* assignedBytes = reinterpret_cast<const std::uint8_t*>(
				static_cast<std::uintptr_t>(assignedView.nativeHandle));
			for (std::uint64_t i = 0; i < kByteSize * 2; ++i)
			{
				require(assignedBytes[i] == static_cast<std::uint8_t>((i * 3u + 9u) & 0xFFu),
					"Move-assigned external buffer must preserve replacement contents");
			}
		}
	}
}

void RunImageRoundTrip(TestContext& context, VkFormat format, VkImageAspectFlags aspectMask)
{
	constexpr std::uint32_t kWidth = 4;
	constexpr std::uint32_t kHeight = 4;
	constexpr std::uint64_t kByteSize = 64;
	const VkExtent2D extent{kWidth, kHeight};
	TestImage image = CreateTestImage(context, format, extent);
	TestBuffer upload = CreateHostVisibleBuffer(context, kByteSize,
		VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
	TestBuffer verify = CreateHostVisibleBuffer(context, kByteSize,
		VK_BUFFER_USAGE_TRANSFER_DST_BIT);
	std::uint8_t uploadPattern[kByteSize];
	std::uint8_t newPattern[kByteSize];
	for (std::uint64_t i = 0; i < kByteSize; ++i)
	{
		uploadPattern[i] = static_cast<std::uint8_t>((i * 13u + 7u) & 0xFFu);
		newPattern[i] = static_cast<std::uint8_t>(((i * 29u + 3u) ^ 0xA5u) & 0xFFu);
	}
	std::memcpy(upload.mapped, uploadPattern, kByteSize);
	std::memset(verify.mapped, 0, kByteSize);

	const BackendSelection selection{Backend::CPU, 0, DeviceUUID{}};
	ExternalBuffer buffer(context.device, context.physicalDevice, selection, kByteSize, 1,
		"ImageRoundTrip");
	require(buffer.ByteSize() == kByteSize, "Image round-trip buffer byte size mismatch");
	ExternalImageCopyRegion region;
	region.image = image.image;
	region.format = format;
	region.aspectMask = aspectMask;
	region.extent = extent;
	const VkBufferImageCopy copyRegion = MakeBufferImageCopy(aspectMask, extent);

	VkCommandBuffer commandBuffer = context.BeginOneTimeCommandBuffer();
	RecordTestBufferBarrier(commandBuffer, upload.buffer,
		VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_WRITE_BIT,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	RecordImageBarrier(commandBuffer, image.image, aspectMask,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
	vkCmdCopyBufferToImage(commandBuffer, upload.buffer, image.image,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copyRegion);
	RecordImageBarrier(commandBuffer, image.image, aspectMask,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	buffer.RecordImageToBuffer(commandBuffer, region);
	context.SubmitAndWait(commandBuffer);

	const ExternalMemoryView view = buffer.View();
	require(view.kind == ExternalMemoryKind::HostPointer,
		"Image round-trip CPU buffer view must expose a host pointer");
	const auto* mapped = reinterpret_cast<const std::uint8_t*>(
		static_cast<std::uintptr_t>(view.nativeHandle));
	require(mapped != nullptr, "Image round-trip CPU buffer view must be mapped");
	require(std::memcmp(mapped, uploadPattern, kByteSize) == 0,
		"RecordImageToBuffer bytes do not match the uploaded image");

	auto* writable = reinterpret_cast<std::uint8_t*>(
		static_cast<std::uintptr_t>(view.nativeHandle));
	std::memcpy(writable, newPattern, kByteSize);

	commandBuffer = context.BeginOneTimeCommandBuffer();
	RecordImageBarrier(commandBuffer, image.image, aspectMask,
		VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
	buffer.RecordBufferToImage(commandBuffer, region);
	RecordImageBarrier(commandBuffer, image.image, aspectMask,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	vkCmdCopyImageToBuffer(commandBuffer, image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		verify.buffer, 1, &copyRegion);
	RecordTestBufferBarrier(commandBuffer, verify.buffer,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	context.SubmitAndWait(commandBuffer);

	require(std::memcmp(verify.mapped, newPattern, kByteSize) == 0,
		"RecordBufferToImage bytes do not match the written buffer");
}

void checkImageBufferRoundTrip(TestContext& context)
{
	RunImageRoundTrip(context, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT);
	RunImageRoundTrip(context, VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT);
}

void checkBufferToBufferCopy(TestContext& context)
{
	constexpr std::uint64_t kByteSize = 64;
	constexpr std::uint64_t kSourceOffset = 32;
	constexpr std::uint64_t kSourceSize = 256;
	const BackendSelection selection{Backend::CPU, 0, DeviceUUID{}};
	ExternalBuffer buffer(context.device, context.physicalDevice, selection, kByteSize, 5,
		"BufferCopy");
	TestBuffer source = CreateHostVisibleBuffer(context, kSourceSize,
		VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
	std::uint8_t sourceBytes[kSourceSize];
	std::uint8_t copied[kByteSize];
	for (std::uint64_t i = 0; i < kSourceSize; ++i)
	{
		if (i < kSourceOffset)
			sourceBytes[i] = 0xAA;
		else if (i < kSourceOffset + kByteSize)
			sourceBytes[i] = static_cast<std::uint8_t>((i * 7u + 0x11u) & 0xFFu);
		else
			sourceBytes[i] = 0x55;
	}
	for (std::uint64_t i = 0; i < kByteSize; ++i)
		copied[i] = sourceBytes[kSourceOffset + i];
	std::memcpy(source.mapped, sourceBytes, kSourceSize);

	const ExternalMemoryView initialView = buffer.View();
	auto* initialBytes = reinterpret_cast<std::uint8_t*>(
		static_cast<std::uintptr_t>(initialView.nativeHandle));
	std::memset(initialBytes, 0xFF, kByteSize);

	VkCommandBuffer commandBuffer = context.BeginOneTimeCommandBuffer();
	RecordTestBufferBarrier(commandBuffer, source.buffer,
		VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_WRITE_BIT,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	buffer.RecordBufferToBuffer(commandBuffer, source.buffer, kSourceOffset, kByteSize);
	context.SubmitAndWait(commandBuffer);

	const ExternalMemoryView view = buffer.View();
	const auto* mapped = reinterpret_cast<const std::uint8_t*>(
		static_cast<std::uintptr_t>(view.nativeHandle));
	require(std::memcmp(mapped, copied, kByteSize) == 0,
		"RecordBufferToBuffer bytes do not match the source range");
}

void checkCopyValidation(TestContext& context)
{
	constexpr std::uint64_t kByteSize = 64;
	const BackendSelection selection{Backend::CPU, 0, DeviceUUID{}};
	ExternalBuffer buffer(context.device, context.physicalDevice, selection, kByteSize, 2,
		"CopyValidation");
	TestBuffer source = CreateHostVisibleBuffer(context, 256, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
	TestImage colorImage = CreateTestImage(context, VK_FORMAT_R8G8B8A8_UNORM, VkExtent2D{4, 4});
	TestImage depthImage = CreateTestImage(context, VK_FORMAT_D32_SFLOAT, VkExtent2D{4, 4});
	VkCommandBuffer commandBuffer = context.AllocateCommandBuffer();
	require(commandBuffer != VK_NULL_HANDLE, "Failed to allocate validation command buffer");

	ExternalImageCopyRegion region;
	region.image = colorImage.image;
	region.format = VK_FORMAT_R8G8B8A8_UNORM;
	region.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	region.extent = VkExtent2D{4, 4};

	rejects<std::invalid_argument>([&]
	{
		buffer.RecordImageToBuffer(VK_NULL_HANDLE, region);
	});
	rejects<std::invalid_argument>([&]
	{
		buffer.RecordBufferToImage(VK_NULL_HANDLE, region);
	});
	rejects<std::invalid_argument>([&]
	{
		buffer.RecordBufferToBuffer(VK_NULL_HANDLE, source.buffer, 0, kByteSize);
	});

	ExternalImageCopyRegion nullImage = region;
	nullImage.image = VK_NULL_HANDLE;
	rejects<std::invalid_argument>([&]
	{
		buffer.RecordImageToBuffer(commandBuffer, nullImage);
	});
	rejects<std::invalid_argument>([&]
	{
		buffer.RecordBufferToImage(commandBuffer, nullImage);
	});

	rejects<std::invalid_argument>([&]
	{
		buffer.RecordBufferToBuffer(commandBuffer, VK_NULL_HANDLE, 0, kByteSize);
	});

	ExternalImageCopyRegion zeroWidth = region;
	zeroWidth.extent.width = 0;
	rejects<std::invalid_argument>([&]
	{
		buffer.RecordImageToBuffer(commandBuffer, zeroWidth);
	});
	ExternalImageCopyRegion zeroHeight = region;
	zeroHeight.extent.height = 0;
	rejects<std::invalid_argument>([&]
	{
		buffer.RecordBufferToImage(commandBuffer, zeroHeight);
	});

	ExternalImageCopyRegion unsupportedFormat = region;
	unsupportedFormat.format = VK_FORMAT_R32G32B32_SFLOAT;
	rejects<std::invalid_argument>([&]
	{
		buffer.RecordImageToBuffer(commandBuffer, unsupportedFormat);
	});

	ExternalImageCopyRegion depthWithColorAspect;
	depthWithColorAspect.image = depthImage.image;
	depthWithColorAspect.format = VK_FORMAT_D32_SFLOAT;
	depthWithColorAspect.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	depthWithColorAspect.extent = VkExtent2D{4, 4};
	rejects<std::invalid_argument>([&]
	{
		buffer.RecordImageToBuffer(commandBuffer, depthWithColorAspect);
	});

	ExternalImageCopyRegion colorWithDepthAspect;
	colorWithDepthAspect.image = colorImage.image;
	colorWithDepthAspect.format = VK_FORMAT_R8G8B8A8_UNORM;
	colorWithDepthAspect.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
	colorWithDepthAspect.extent = VkExtent2D{4, 4};
	rejects<std::invalid_argument>([&]
	{
		buffer.RecordImageToBuffer(commandBuffer, colorWithDepthAspect);
	});

	ExternalImageCopyRegion mismatch = region;
	mismatch.extent = VkExtent2D{3, 3};
	rejects<std::invalid_argument>([&]
	{
		buffer.RecordImageToBuffer(commandBuffer, mismatch);
	});
	rejects<std::invalid_argument>([&]
	{
		buffer.RecordBufferToImage(commandBuffer, mismatch);
	});

	ExternalImageCopyRegion overflow = region;
	overflow.extent = VkExtent2D{std::numeric_limits<std::uint32_t>::max(),
		std::numeric_limits<std::uint32_t>::max()};
	rejects<std::overflow_error>([&]
	{
		buffer.RecordImageToBuffer(commandBuffer, overflow);
	});
	rejects<std::overflow_error>([&]
	{
		buffer.RecordBufferToImage(commandBuffer, overflow);
	});

	rejects<std::invalid_argument>([&]
	{
		buffer.RecordBufferToBuffer(commandBuffer, source.buffer, 0, kByteSize - 1);
	});
	rejects<std::invalid_argument>([&]
	{
		buffer.RecordBufferToBuffer(commandBuffer, source.buffer, 0, kByteSize + 1);
	});
	const VkDeviceSize overflowOffset = std::numeric_limits<VkDeviceSize>::max() - 16;
	rejects<std::overflow_error>([&]
	{
		buffer.RecordBufferToBuffer(commandBuffer, source.buffer, overflowOffset, kByteSize);
	});
	vkFreeCommandBuffers(context.device, context.commandPool, 1, &commandBuffer);
}

void checkCudaCapability(TestContext& context)
{
	const VulkanInteropPlan plan = QueryVulkanInterop(context.physicalDevice);
	const BackendSelection selection{Backend::CUDA, 0, DeviceUUID{}};
	if (plan.backend != Backend::CUDA || !plan.externalMemory ||
	    plan.externalHandleType == static_cast<VkExternalMemoryHandleTypeFlagBits>(0))
	{
		rejects<std::runtime_error>([&]
		{
			ExternalBuffer buffer(context.device, context.physicalDevice, selection, 256, 1);
		});
		std::cout << "CUDA external-memory export unsupported; rejection path passed\n";
		return;
	}

	std::vector<const char*> extensionNames;
	for (const std::string& extension : plan.deviceExtensions)
		extensionNames.push_back(extension.c_str());
	require(!extensionNames.empty(), "CUDA interop plan must request a device extension");
	const VkDevice interopDevice = CreateDeviceFor(context.physicalDevice,
		context.queueFamilyIndex, extensionNames);
	require(interopDevice != VK_NULL_HANDLE,
		"Failed to create Vulkan device with external-memory extensions");
	{
		ExternalBuffer buffer(interopDevice, context.physicalDevice, selection, 256, 3,
			"CudaExternalBuffer");
		const ExternalMemoryView view = buffer.View();
		require(view.kind == ExternalMemoryKind::OpaqueHandle,
			"CUDA external buffer view must be an opaque handle");
		require(view.nativeHandle != 0, "CUDA external buffer handle must be nonzero");
		require(view.allocationSize >= 256,
			"CUDA external buffer allocation size must cover its byte size");
		require(buffer.Selection().backend == Backend::CUDA &&
			buffer.Selection().deviceIndex == 0,
			"CUDA external buffer must preserve its backend selection");
		require(buffer.Generation() == 3 && buffer.ByteSize() == 256,
			"CUDA external buffer metadata mismatch");
	}
	vkDestroyDevice(interopDevice, nullptr);
}

void checkMetalImport(TestContext& context)
{
#if defined(__APPLE__)
	const VulkanInteropPlan plan = QueryVulkanInterop(context.physicalDevice);
	if (plan.backend != Backend::Metal || !plan.externalMemory || !plan.externalImport)
	{
		std::cout << "Metal import unsupported; hardware-dependent checks skipped\n";
		return;
	}
	VkPhysicalDeviceIDProperties IDs{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
	VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
	properties.pNext = &IDs;
	vkGetPhysicalDeviceProperties2(context.physicalDevice, &properties);
	DeviceUUID UUID{};
	std::memcpy(UUID.data(), IDs.deviceUUID, UUID.size());
	const BackendSelection selection{Backend::Metal, 0, UUID};
	ExternalBufferPool pool(context.device, context.physicalDevice);
	require(pool.Supports(selection), "Metal interop plan must enable pool support");
	std::vector<const char*> extensions;
	for (const auto& extension : plan.deviceExtensions)
		extensions.push_back(extension.c_str());
	require(context.EnableExtensions(extensions), "Failed to enable Metal external memory extension");

	ExternalBuffer exported(context.device, context.physicalDevice, selection, 4096, 1);
	const ExternalMemoryView view = exported.View();
	require(view.kind == ExternalMemoryKind::MetalBuffer && view.nativeHandle &&
		view.allocationSize >= 4096 && view.offset == 0 &&
		exported.ByteSize() == 4096 && exported.Offset() == 0,
		"Metal allocation view metadata mismatch");
	ExternalMemoryView imported = view;
	imported.offset = 256;
	auto rejectImport = [&](const ExternalMemoryView& invalid, std::uint64_t size,
		const BackendSelection& backend)
	{
		rejects<std::invalid_argument>([&]
		{
			ExternalBuffer buffer(context.device, context.physicalDevice, backend, invalid, size, 2);
		});
	};
	auto invalid = imported;
	invalid.kind = ExternalMemoryKind::OpaqueHandle;
	rejectImport(invalid, 512, selection);
	invalid = imported;
	invalid.nativeHandle = 0;
	rejectImport(invalid, 512, selection);
	invalid = imported;
	invalid.allocationSize = 0;
	rejectImport(invalid, 512, selection);
	rejectImport(imported, 0, selection);
	invalid = imported;
	invalid.offset = invalid.allocationSize - 511;
	rejectImport(invalid, 512, selection);
	invalid.offset = std::numeric_limits<std::uint64_t>::max() - 255;
	rejectImport(invalid, 512, selection);
	rejectImport(imported, 512, BackendSelection{Backend::CPU, 0, UUID});
	rejectImport(imported, 512, BackendSelection{Backend::Metal, -1, UUID});
	rejects<std::invalid_argument>([&]
	{
		ExternalBuffer buffer(context.device, context.physicalDevice, selection,
			imported, 512, 0);
	});
	rejects<std::invalid_argument>([&]
	{
		ExternalBuffer buffer(VK_NULL_HANDLE, context.physicalDevice, selection,
			imported, 512, 2);
	});
	rejects<std::invalid_argument>([&]
	{
		ExternalBuffer buffer(context.device, VK_NULL_HANDLE, selection,
			imported, 512, 2);
	});

	ExternalBuffer buffer(context.device, context.physicalDevice, selection, imported, 512, 2);
	require(buffer.View().kind == ExternalMemoryKind::MetalBuffer &&
		buffer.View().nativeHandle == view.nativeHandle &&
		buffer.View().offset == 256 && buffer.Offset() == 256 &&
		buffer.ByteSize() == 512, "Imported Metal view metadata mismatch");
	TestBuffer upload = CreateHostVisibleBuffer(context, 4096, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
	TestBuffer readback = CreateHostVisibleBuffer(context, 4096, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
	std::memset(upload.mapped, 0x33, 4096);
	VkCommandBuffer commandBuffer = context.BeginOneTimeCommandBuffer();
	RecordTestBufferBarrier(commandBuffer, upload.buffer, VK_PIPELINE_STAGE_HOST_BIT,
		VK_ACCESS_HOST_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	// Raw Vulkan commands operate on the full imported VkBuffer, not the Bridge view.
	VkBufferCopy initializeCopy{};
	initializeCopy.size = 4096;
	vkCmdCopyBuffer(commandBuffer, upload.buffer, ExternalBufferTestAccess::Buffer(buffer),
		1, &initializeCopy);
	context.SubmitAndWait(commandBuffer);
	auto readFullRange = [&]
	{
		VkCommandBuffer readCommand = context.BeginOneTimeCommandBuffer();
		RecordTestBufferBarrier(readCommand, ExternalBufferTestAccess::Buffer(buffer),
			VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
			VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
		VkBufferCopy readCopy{};
		readCopy.size = 4096;
		vkCmdCopyBuffer(readCommand, ExternalBufferTestAccess::Buffer(buffer),
			readback.buffer, 1, &readCopy);
		RecordTestBufferBarrier(readCommand, readback.buffer,
			VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		context.SubmitAndWait(readCommand);
	};
	readFullRange();
	const auto* fullBytes = static_cast<const std::uint8_t*>(readback.mapped);
	for (std::uint64_t i = 0; i < 4096; ++i)
		require(fullBytes[i] == 0x33, "Full imported Metal allocation was not initialized");
	std::memset(upload.mapped, 0x7B, 4096);
	commandBuffer = context.BeginOneTimeCommandBuffer();
	RecordTestBufferBarrier(commandBuffer, upload.buffer, VK_PIPELINE_STAGE_HOST_BIT,
		VK_ACCESS_HOST_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	buffer.RecordBufferToBuffer(commandBuffer, upload.buffer, 0, 512);
	rejects<std::invalid_argument>([&]
	{
		buffer.RecordBufferToBuffer(commandBuffer, upload.buffer, 0, 513);
	});
	context.SubmitAndWait(commandBuffer);
	readFullRange();
	for (std::uint64_t i = 0; i < 4096; ++i)
		require(fullBytes[i] == (i >= 256 && i < 768 ? 0x7B : 0x33),
			"Metal buffer copy changed bytes outside its offset view");
	commandBuffer = context.BeginOneTimeCommandBuffer();
	// Exercise image copies through the imported view using its own offset.
	TestImage image = CreateTestImage(context, VK_FORMAT_R8_UNORM, {512, 1});
	ExternalImageCopyRegion region{image.image, VK_FORMAT_R8_UNORM,
		VK_IMAGE_ASPECT_COLOR_BIT, {512, 1}};
	RecordImageBarrier(commandBuffer, image.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
	buffer.RecordBufferToImage(commandBuffer, region);
	RecordImageBarrier(commandBuffer, image.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	const VkBufferImageCopy copy = MakeBufferImageCopy(VK_IMAGE_ASPECT_COLOR_BIT, {512, 1});
	vkCmdCopyImageToBuffer(commandBuffer, image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		readback.buffer, 1, &copy);
	RecordTestBufferBarrier(commandBuffer, readback.buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
		VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	context.SubmitAndWait(commandBuffer);
	const auto* bytes = static_cast<const std::uint8_t*>(readback.mapped);
	for (std::uint64_t i = 0; i < 512; ++i)
		require(bytes[i] == 0x7B, "Imported Metal view copy missed its offset");
	// A second image round-trip writes a different pattern at the view offset.
	std::memset(upload.mapped, 0x69, 512);
	commandBuffer = context.BeginOneTimeCommandBuffer();
	RecordTestBufferBarrier(commandBuffer, upload.buffer, VK_PIPELINE_STAGE_HOST_BIT,
		VK_ACCESS_HOST_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	RecordImageBarrier(commandBuffer, image.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
	vkCmdCopyBufferToImage(commandBuffer, upload.buffer, image.image,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
	RecordImageBarrier(commandBuffer, image.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	buffer.RecordImageToBuffer(commandBuffer, region);
	context.SubmitAndWait(commandBuffer);
	commandBuffer = context.BeginOneTimeCommandBuffer();
	RecordImageBarrier(commandBuffer, image.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
	buffer.RecordBufferToImage(commandBuffer, region);
	RecordImageBarrier(commandBuffer, image.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	vkCmdCopyImageToBuffer(commandBuffer, image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		readback.buffer, 1, &copy);
	RecordTestBufferBarrier(commandBuffer, readback.buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
		VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	context.SubmitAndWait(commandBuffer);
	for (std::uint64_t i = 0; i < 512; ++i)
		require(bytes[i] == 0x69, "Imported Metal image copy missed its view offset");
	readFullRange();
	for (std::uint64_t i = 0; i < 4096; ++i)
		require(fullBytes[i] == (i >= 256 && i < 768 ? 0x69 : 0x33),
			"Metal image copy changed bytes outside its offset view");
	ExternalMemoryView unaligned = view;
	unaligned.offset = 1;
	ExternalBuffer byteAddressable(context.device, context.physicalDevice, selection,
		unaligned, 512, 4);
	commandBuffer = context.BeginOneTimeCommandBuffer();
	byteAddressable.RecordBufferToBuffer(commandBuffer, upload.buffer, 0, 512);
	context.SubmitAndWait(commandBuffer);
	TestImage rgba = CreateTestImage(context, VK_FORMAT_R8G8B8A8_UNORM, {128, 1});
	ExternalImageCopyRegion rgbaRegion{rgba.image, VK_FORMAT_R8G8B8A8_UNORM,
		VK_IMAGE_ASPECT_COLOR_BIT, {128, 1}};
	commandBuffer = context.BeginOneTimeCommandBuffer();
	rejects<std::invalid_argument>([&]
	{
		byteAddressable.RecordBufferToImage(commandBuffer, rgbaRegion);
	});
	rejects<std::invalid_argument>([&]
	{
		byteAddressable.RecordImageToBuffer(commandBuffer, rgbaRegion);
	});
	context.SubmitAndWait(commandBuffer);
#else
	(void)context;
#endif
}

void WriteMappedLease(const std::shared_ptr<ExternalBuffer>& buffer, std::uint8_t seed)
{
	require(buffer != nullptr, "Expected a pooled external buffer lease");
	const ExternalMemoryView view = buffer->View();
	require(view.kind == ExternalMemoryKind::HostPointer,
		"Pooled CPU external buffer must expose a host pointer");
	require(view.nativeHandle != 0, "Pooled CPU external buffer view must be nonzero");
	const std::uint64_t byteSize = buffer->ByteSize();
	auto* bytes = reinterpret_cast<std::uint8_t*>(
		static_cast<std::uintptr_t>(view.nativeHandle));
	for (std::uint64_t i = 0; i < byteSize; ++i)
		bytes[i] = static_cast<std::uint8_t>((i * 7u + seed) & 0xFFu);
	for (std::uint64_t i = 0; i < byteSize; ++i)
	{
		require(bytes[i] == static_cast<std::uint8_t>((i * 7u + seed) & 0xFFu),
			"Pooled CPU external buffer lease must remain mapped and usable");
	}
}

void checkPoolSupport(TestContext& context)
{
	const VulkanInteropPlan plan = QueryVulkanInterop(context.physicalDevice);
	const bool hasTransferExport = plan.externalMemory &&
		plan.externalHandleType != static_cast<VkExternalMemoryHandleTypeFlagBits>(0);
	ExternalBufferPool pool(context.device, context.physicalDevice);
	require(pool.Supports(BackendSelection{Backend::CPU, 0, DeviceUUID{}}),
		"CPU selection must be supported by the external buffer pool");
	require(pool.Supports(BackendSelection{Backend::CUDA, 0, DeviceUUID{}}) ==
		(hasTransferExport && plan.backend == Backend::CUDA),
		"CUDA support must match CUDA external-memory export capability");
	require(pool.Supports(BackendSelection{Backend::Metal, 0, DeviceUUID{}}) ==
		(hasTransferExport && plan.backend == Backend::Metal),
		"Metal support must match Metal external-memory export capability");
	require(!pool.Supports(BackendSelection{Backend::Metal, -1, DeviceUUID{}}),
		"Metal selection with negative device index must be unsupported");
	require(!pool.Supports(BackendSelection{Backend::CPU, 1, DeviceUUID{}}),
		"CPU selection with nonzero device index must be unsupported");
	require(!pool.Supports(BackendSelection{Backend::CUDA, -1, DeviceUUID{}}),
		"CUDA selection with negative device index must be unsupported");
	require(!pool.Supports(BackendSelection{static_cast<Backend>(99), 0, DeviceUUID{}}),
		"Unknown backend selection must be unsupported");
}

void checkPoolReuseAndGeneration(TestContext& context)
{
	DeviceUUID uuidA{};
	DeviceUUID uuidB{};
	for (std::uint8_t i = 0; i < uuidA.size(); ++i)
	{
		uuidA[i] = static_cast<std::uint8_t>(i + 1);
		uuidB[i] = static_cast<std::uint8_t>(0xF0u + i);
	}
	const BackendSelection selectionA{Backend::CPU, 0, uuidA};
	const BackendSelection selectionB{Backend::CPU, 0, uuidB};
	constexpr std::uint64_t kByteSize = 256;
	constexpr std::uint64_t kLargerByteSize = 512;
	ExternalBufferPool pool(context.device, context.physicalDevice);

	const std::shared_ptr<ExternalBuffer> first =
		pool.Acquire("alpha", kByteSize, selectionA, "PoolAlpha");
	require(first != nullptr, "Pool Acquire must return a buffer");
	require(first->Generation() != 0, "Pooled buffer generation must be nonzero");
	require(first->ByteSize() == kByteSize, "Pooled buffer byte size mismatch");
	const std::uint64_t firstGeneration = first->Generation();
	const ExternalMemoryView firstView = first->View();
	WriteMappedLease(first, 5);

	const std::shared_ptr<ExternalBuffer> reused = pool.Acquire("alpha", kByteSize, selectionA);
	require(reused == first, "Matching pool Acquire must reuse the existing lease");
	require(reused->Generation() == firstGeneration,
		"Matching pool Acquire must preserve the buffer generation");

	const std::shared_ptr<ExternalBuffer> resized =
		pool.Acquire("alpha", kLargerByteSize, selectionA);
	require(resized != first, "Different byte size must allocate a distinct pooled buffer");
	require(resized->Generation() > firstGeneration,
		"Replacement buffer must have a larger generation");
	require(resized->ByteSize() == kLargerByteSize,
		"Replacement buffer must have the requested byte size");
	require(first->Generation() == firstGeneration && first->ByteSize() == kByteSize,
		"Replaced buffer lease must keep its metadata");
	require(first->View().nativeHandle == firstView.nativeHandle,
		"Replaced buffer lease must keep its view");
	WriteMappedLease(first, 11);

	const std::shared_ptr<ExternalBuffer> differentKey =
		pool.Acquire("beta", kLargerByteSize, selectionA);
	require(differentKey != resized && differentKey != first,
		"Different key must allocate a distinct pooled buffer");
	require(differentKey->Generation() > resized->Generation(),
		"Different key must receive a larger generation");

	const std::shared_ptr<ExternalBuffer> otherSelectionBase =
		pool.Acquire("gamma", kByteSize, selectionA);
	const std::shared_ptr<ExternalBuffer> otherSelection =
		pool.Acquire("gamma", kByteSize, selectionB);
	require(otherSelection != otherSelectionBase,
		"Different selection must allocate a distinct pooled buffer");
	require(otherSelection->Generation() > otherSelectionBase->Generation(),
		"Different selection must receive a larger generation");
	require(otherSelection->Selection().deviceUUID == uuidB,
		"Pooled buffer must preserve the replaced selection");
	require(pool.Acquire("gamma", kByteSize, selectionB) == otherSelection,
		"Replaced selection must be reused on matching Acquire");
	const std::uint64_t maxGenerationBeforeClear = otherSelection->Generation();

	pool.Clear();
	require(first != nullptr && resized != nullptr && otherSelection != nullptr,
		"Cleared pool leases must remain valid");
	WriteMappedLease(resized, 23);
	const std::shared_ptr<ExternalBuffer> afterClear =
		pool.Acquire("alpha", kLargerByteSize, selectionA);
	require(afterClear != resized,
		"Acquire after Clear must allocate a fresh buffer even for a prior key");
	require(afterClear->Generation() > maxGenerationBeforeClear,
		"Generation counter must remain monotonic across Clear");
	require(afterClear->View().nativeHandle != resized->View().nativeHandle,
		"Acquire after Clear must allocate distinct mapped memory");
	WriteMappedLease(resized, 29);
	pool.Clear();
	pool.Clear();
}

void checkPoolRetiredRetention(TestContext& context)
{
	const BackendSelection CPUSelection{Backend::CPU, 0, DeviceUUID{}};
	ExternalBufferPool pool(context.device, context.physicalDevice);
	std::weak_ptr<ExternalBuffer> oldEntry;
	{
		const std::shared_ptr<ExternalBuffer> first =
			pool.Acquire("retired", 256, CPUSelection);
		require(first != nullptr, "Pool retired-entry setup must allocate a buffer");
		oldEntry = first;
	}
	require(!oldEntry.expired(),
		"Pooled entry must remain alive while referenced by the map");
	const std::shared_ptr<ExternalBuffer> replacement =
		pool.Acquire("retired", 512, CPUSelection);
	require(replacement != nullptr, "Replacement pool Acquire must return a buffer");
	require(replacement->ByteSize() == 512,
		"Replacement buffer must have the requested byte size");
	require(!oldEntry.expired(),
		"Replaced pool entry must be retained until Clear");
	pool.Clear();
	require(oldEntry.expired(), "Clear must release retired pool entries");
	require(replacement != nullptr && replacement->ByteSize() == 512,
		"Outstanding lease must remain valid after Clear");
}

void checkPoolInvalidAndUnsupported(TestContext& context)
{
	const VkDevice nonnullDevice = NonnullHandle<VkDevice>();
	const VkPhysicalDevice nonnullPhysicalDevice = NonnullHandle<VkPhysicalDevice>();
	rejects<std::invalid_argument>([&]
	{
		ExternalBufferPool pool(VK_NULL_HANDLE, nonnullPhysicalDevice);
	});
	rejects<std::invalid_argument>([&]
	{
		ExternalBufferPool pool(nonnullDevice, VK_NULL_HANDLE);
	});

	ExternalBufferPool pool(context.device, context.physicalDevice);
	const BackendSelection CPUSelection{Backend::CPU, 0, DeviceUUID{}};
	rejects<std::invalid_argument>([&]
	{
		(void)pool.Acquire("", 256, CPUSelection);
	});
	rejects<std::invalid_argument>([&]
	{
		(void)pool.Acquire("key", 0, CPUSelection);
	});
	rejects<std::invalid_argument>([&]
	{
		(void)pool.Acquire("key", 256, BackendSelection{Backend::CPU, 1, DeviceUUID{}});
	});
	rejects<std::invalid_argument>([&]
	{
		(void)pool.Acquire("key", 256, BackendSelection{Backend::CUDA, -1, DeviceUUID{}});
	});
	rejects<std::invalid_argument>([&]
	{
		(void)pool.Acquire("key", 256,
			BackendSelection{static_cast<Backend>(99), 0, DeviceUUID{}});
	});

	const VulkanInteropPlan plan = QueryVulkanInterop(context.physicalDevice);
	const bool supportsCUDA = plan.backend == Backend::CUDA && plan.externalMemory &&
		plan.externalHandleType != static_cast<VkExternalMemoryHandleTypeFlagBits>(0);
	const BackendSelection CUDASelection{Backend::CUDA, 0, DeviceUUID{}};
	if (!supportsCUDA)
	{
		const std::shared_ptr<ExternalBuffer> existing =
			pool.Acquire("shared", 256, CPUSelection);
		rejects<std::runtime_error>([&]
		{
			(void)pool.Acquire("shared", 256, CUDASelection);
		});
		require(pool.Acquire("shared", 256, CPUSelection) == existing,
			"Failed CUDA acquire must leave the existing pooled entry unchanged");
		std::cout << "CUDA external-memory export unsupported; pool rejection path passed\n";
		return;
	}

	std::vector<const char*> extensionNames;
	for (const std::string& extension : plan.deviceExtensions)
		extensionNames.push_back(extension.c_str());
	require(!extensionNames.empty(), "CUDA interop plan must request a device extension");
	const VkDevice interopDevice = CreateDeviceFor(context.physicalDevice,
		context.queueFamilyIndex, extensionNames);
	require(interopDevice != VK_NULL_HANDLE,
		"Failed to create Vulkan device with external-memory extensions");
	{
		ExternalBufferPool cudaPool(interopDevice, context.physicalDevice);
		require(cudaPool.Supports(CUDASelection),
			"Capable device must support CUDA pooled buffers");
		const std::shared_ptr<ExternalBuffer> buffer =
			cudaPool.Acquire("cuda", 256, CUDASelection, "PooledCudaExternalBuffer");
		require(buffer != nullptr, "CUDA pool Acquire must return a buffer");
		const ExternalMemoryView view = buffer->View();
		require(view.kind == ExternalMemoryKind::OpaqueHandle,
			"CUDA pooled buffer view must be an opaque handle");
		require(view.nativeHandle != 0, "CUDA pooled buffer handle must be nonzero");
		require(view.allocationSize >= 256,
			"CUDA pooled buffer allocation size must cover its byte size");
		require(buffer->Selection().backend == Backend::CUDA &&
			buffer->Selection().deviceIndex == 0,
			"CUDA pooled buffer must preserve its backend selection");
		require(buffer->Generation() != 0 && buffer->ByteSize() == 256,
			"CUDA pooled buffer metadata mismatch");
		const std::shared_ptr<ExternalBuffer> reused =
			cudaPool.Acquire("cuda", 256, CUDASelection);
		require(reused == buffer, "Matching CUDA pool Acquire must reuse the buffer");
		cudaPool.Clear();
	}
	vkDestroyDevice(interopDevice, nullptr);
}

void checkPoolDestruction(TestContext& context)
{
	const BackendSelection CPUSelection{Backend::CPU, 0, DeviceUUID{}};
	std::shared_ptr<ExternalBuffer> liveLease;
	{
		ExternalBufferPool pool(context.device, context.physicalDevice);
		liveLease = pool.Acquire("kept", 256, CPUSelection);
		(void)pool.Acquire("unused", 128, CPUSelection);
		require(liveLease != nullptr, "Pool destruction setup must allocate a lease");
	}
	require(liveLease->ByteSize() == 256,
		"Outstanding lease must survive pool destruction with live entries");
	WriteMappedLease(liveLease, 41);
	liveLease.reset();

	std::shared_ptr<ExternalBuffer> clearedLease;
	{
		ExternalBufferPool pool(context.device, context.physicalDevice);
		clearedLease = pool.Acquire("cleared", 512, CPUSelection);
		pool.Clear();
	}
	require(clearedLease != nullptr && clearedLease->ByteSize() == 512,
		"Outstanding lease must survive Clear and pool destruction");
	WriteMappedLease(clearedLease, 53);
	clearedLease.reset();

	{
		ExternalBufferPool pool(context.device, context.physicalDevice);
		(void)pool.Acquire("live", 256, CPUSelection);
	}
}

}  // namespace

int main()
{
	try
	{
		checkInvalidArguments();
		TestContext context;
		if (!context.Initialize())
		{
			std::cout << "No Vulkan device available; GPU external-buffer checks skipped\n";
			return 0;
		}
		checkCPUAllocationAndView(context);
		checkImageBufferRoundTrip(context);
		checkBufferToBufferCopy(context);
		checkCopyValidation(context);
		checkCudaCapability(context);
		checkPoolSupport(context);
		checkPoolReuseAndGeneration(context);
		checkPoolRetiredRetention(context);
		checkPoolInvalidAndUnsupported(context);
		checkPoolDestruction(context);
		checkMetalImport(context);
		context.RequireNoValidationErrors();
		std::cout << "Vulkan external buffer allocation, pool, copy and validation checks passed\n";
		return 0;
	}
	catch (const std::exception& error)
	{
		std::cerr << error.what() << '\n';
		return 1;
	}
}
