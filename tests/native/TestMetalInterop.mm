#include "neurus_bridge/ExternalBuffer.hpp"
#include "neurus_bridge/Import.hpp"
#include "neurus_bridge/VulkanInterop.hpp"
#include "platforms/VulkanExternalMemory.hpp"

#import <Metal/Metal.h>
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_metal.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>

using namespace neurus::bridge;

namespace neurus::bridge
{
struct ExternalBufferTestAccess
{
	static VkBuffer Buffer(const ExternalBuffer& buffer) { return buffer.m_buffer; }
	static VkDeviceMemory Memory(const ExternalBuffer& buffer) { return buffer.m_memory; }
};
}

namespace
{
void Require(bool condition, const char* message)
{
	if (!condition)
		throw std::runtime_error(message);
}

struct VulkanContext
{
	VkInstance instance = VK_NULL_HANDLE;
	VkDevice device = VK_NULL_HANDLE;
	VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
	VkQueue queue = VK_NULL_HANDLE;
	VkCommandPool pool = VK_NULL_HANDLE;
	std::uint32_t family = 0;

	~VulkanContext()
	{
		if (device)
		{
			vkDeviceWaitIdle(device);
			if (pool)
				vkDestroyCommandPool(device, pool, nullptr);
			vkDestroyDevice(device, nullptr);
		}
		if (instance)
			vkDestroyInstance(instance, nullptr);
	}

	bool Initialize(bool expectRejected = false)
	{
		// Only an advertised-extension miss is skippable. Loader, device and
		// queue failures must throw so a broken ICD cannot produce green tests.
		std::uint32_t count = 0;
		Require(vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr) == VK_SUCCESS,
			"Failed to enumerate Vulkan instance extensions");
		std::vector<VkExtensionProperties> extensions(count);
		Require(vkEnumerateInstanceExtensionProperties(nullptr, &count, extensions.data()) == VK_SUCCESS,
			"Failed to enumerate Vulkan instance extensions");
		bool portability = false;
		for (const auto& extension : extensions)
			portability |= std::strcmp(extension.extensionName,
				VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) == 0;
		const char* portabilityName = VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;
		VkApplicationInfo application{VK_STRUCTURE_TYPE_APPLICATION_INFO};
		application.apiVersion = VK_API_VERSION_1_1;
		VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
		info.pApplicationInfo = &application;
		info.flags = portability ? VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR : 0;
		info.enabledExtensionCount = portability ? 1 : 0;
		info.ppEnabledExtensionNames = portability ? &portabilityName : nullptr;
		Require(vkCreateInstance(&info, nullptr, &instance) == VK_SUCCESS,
			"Failed to create Vulkan instance");
		count = 0;
		Require(vkEnumeratePhysicalDevices(instance, &count, nullptr) == VK_SUCCESS && count != 0,
			"Failed to enumerate Vulkan physical devices");
		std::vector<VkPhysicalDevice> devices(count);
		Require(vkEnumeratePhysicalDevices(instance, &count, devices.data()) == VK_SUCCESS,
			"Failed to enumerate Vulkan devices");
		Require(count != 0, "Vulkan physical devices vanished during enumeration");
		bool advertisedMetal = false;
		for (auto candidate : devices)
		{
			const auto plan = QueryVulkanInterop(candidate);
			std::uint32_t extensionCount = 0;
			Require(vkEnumerateDeviceExtensionProperties(candidate, nullptr, &extensionCount, nullptr) ==
				VK_SUCCESS, "Failed to enumerate device extensions");
			std::vector<VkExtensionProperties> available(extensionCount);
			Require(vkEnumerateDeviceExtensionProperties(candidate, nullptr, &extensionCount,
				available.data()) == VK_SUCCESS, "Failed to enumerate device extensions");
			bool hasMetalExtension = false;
			for (const auto& extension : available)
				hasMetalExtension |= std::strcmp(extension.extensionName,
					VK_EXT_EXTERNAL_MEMORY_METAL_EXTENSION_NAME) == 0;
			if (!hasMetalExtension)
				continue;
			advertisedMetal = true;
			VkPhysicalDeviceExternalBufferInfo externalInfo{
				VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
			externalInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
			externalInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT;
			VkExternalBufferProperties externalProperties{
				VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
			vkGetPhysicalDeviceExternalBufferProperties(candidate, &externalInfo, &externalProperties);
			const auto features = externalProperties.externalMemoryProperties.externalMemoryFeatures;
			Require((features & (VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
				VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)) ==
				(VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
				VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT),
				"Metal extension advertised without import/export transfer capability");
			if (!expectRejected && (plan.backend != Backend::Metal || !plan.externalMemory ||
				!plan.externalImport))
				throw std::runtime_error("Metal extension exists but interop plan is unavailable");
			if (expectRejected)
				Require(plan.backend == Backend::Metal && !plan.externalMemory &&
					!plan.externalImport && plan.deviceExtensions.empty() &&
					plan.externalHandleType == static_cast<VkExternalMemoryHandleTypeFlagBits>(0),
					"Rejected Metal plan must retain backend but expose no interop capability");
			std::uint32_t families = 0;
			vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, nullptr);
			Require(families != 0, "Metal Vulkan device has no queue families");
			std::vector<VkQueueFamilyProperties> properties(families);
			vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, properties.data());
			for (std::uint32_t index = 0; index < families; ++index)
			{
				if (!properties[index].queueCount ||
					!(properties[index].queueFlags & (VK_QUEUE_TRANSFER_BIT | VK_QUEUE_GRAPHICS_BIT |
						VK_QUEUE_COMPUTE_BIT)))
					continue;
				std::vector<const char*> names;
				for (const auto& name : plan.deviceExtensions)
					names.push_back(name.c_str());
				if (expectRejected)
					names.push_back(VK_EXT_EXTERNAL_MEMORY_METAL_EXTENSION_NAME);
				for (const auto& extension : available)
					if (std::strcmp(extension.extensionName, "VK_KHR_portability_subset") == 0)
					{
						bool alreadyEnabled = false;
						for (const char* name : names)
							alreadyEnabled |= std::strcmp(name, "VK_KHR_portability_subset") == 0;
						if (!alreadyEnabled)
							names.push_back("VK_KHR_portability_subset");
					}
				float priority = 1.0f;
				VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
				queueInfo.queueFamilyIndex = index;
				queueInfo.queueCount = 1;
				queueInfo.pQueuePriorities = &priority;
				VkDeviceCreateInfo createInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
				createInfo.queueCreateInfoCount = 1;
				createInfo.pQueueCreateInfos = &queueInfo;
				createInfo.enabledExtensionCount = static_cast<std::uint32_t>(names.size());
				createInfo.ppEnabledExtensionNames = names.data();
				Require(vkCreateDevice(candidate, &createInfo, nullptr, &device) == VK_SUCCESS,
					"Failed to create Metal-enabled Vulkan device");
				physicalDevice = candidate;
				family = index;
				vkGetDeviceQueue(device, family, 0, &queue);
				VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
				poolInfo.queueFamilyIndex = family;
				Require(vkCreateCommandPool(device, &poolInfo, nullptr, &pool) == VK_SUCCESS,
					"Failed to create Vulkan command pool");
				return true;
			}
		}
		if (advertisedMetal)
			throw std::runtime_error("Metal Vulkan extension advertised but no transfer queue available");
		return false;
	}

	void Copy(ExternalBuffer& destination, VkBuffer source, VkDeviceSize size)
	{
		VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
		allocate.commandPool = pool;
		allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		allocate.commandBufferCount = 1;
		VkCommandBuffer command = VK_NULL_HANDLE;
		Require(vkAllocateCommandBuffers(device, &allocate, &command) == VK_SUCCESS,
			"Failed to allocate command buffer");
		VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
		Require(vkBeginCommandBuffer(command, &begin) == VK_SUCCESS, "Failed to begin command buffer");
		destination.RecordBufferToBuffer(command, source, 0, size);
		Require(vkEndCommandBuffer(command) == VK_SUCCESS, "Failed to end command buffer");
		VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
		submit.commandBufferCount = 1;
		submit.pCommandBuffers = &command;
		Require(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS,
			"Failed to submit command buffer");
		Require(vkQueueWaitIdle(queue) == VK_SUCCESS, "Failed to wait for Vulkan queue");
		vkFreeCommandBuffers(device, pool, 1, &command);
	}
};

struct StagingBuffer
{
	VkDevice device;
	VkBuffer buffer = VK_NULL_HANDLE;
	VkDeviceMemory memory = VK_NULL_HANDLE;
	void* mapped = nullptr;
	StagingBuffer(const StagingBuffer&) = delete;
	StagingBuffer& operator=(const StagingBuffer&) = delete;

	StagingBuffer(VulkanContext& context, VkDeviceSize size) : device(context.device)
	{
		try
		{
		VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
		info.size = size;
		info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
		info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
		Require(vkCreateBuffer(device, &info, nullptr, &buffer) == VK_SUCCESS,
			"Failed to create staging buffer");
		VkMemoryRequirements requirements{};
		vkGetBufferMemoryRequirements(device, buffer, &requirements);
		VkPhysicalDeviceMemoryProperties properties{};
		vkGetPhysicalDeviceMemoryProperties(context.physicalDevice, &properties);
		bool found = false;
		std::uint32_t type = 0;
		for (; type < properties.memoryTypeCount; ++type)
			if ((requirements.memoryTypeBits & (1u << type)) &&
				(properties.memoryTypes[type].propertyFlags &
					(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
					(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
			{
				found = true;
				break;
			}
		Require(found, "No coherent host-visible staging memory type");
		VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
		allocation.allocationSize = requirements.size;
		allocation.memoryTypeIndex = type;
		Require(vkAllocateMemory(device, &allocation, nullptr, &memory) == VK_SUCCESS,
			"Failed to allocate staging memory");
		Require(vkBindBufferMemory(device, buffer, memory, 0) == VK_SUCCESS,
			"Failed to bind staging buffer");
		Require(vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS,
			"Failed to map staging buffer");
		}
		catch (...)
		{
			Release();
			throw;
		}
	}
	~StagingBuffer() { Release(); }
	void Release() noexcept
	{
		if (mapped)
			vkUnmapMemory(device, memory);
		if (buffer)
			vkDestroyBuffer(device, buffer, nullptr);
		if (memory)
			vkFreeMemory(device, memory, nullptr);
	}
};

void ReadBuffer(VulkanContext& context, VkBuffer source, StagingBuffer& readback,
	VkDeviceSize size, bool externalWrite = false)
{
	VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
	allocate.commandPool = context.pool;
	allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	allocate.commandBufferCount = 1;
	VkCommandBuffer command = VK_NULL_HANDLE;
	Require(vkAllocateCommandBuffers(context.device, &allocate, &command) == VK_SUCCESS,
		"Failed to allocate readback command");
	VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	Require(vkBeginCommandBuffer(command, &begin) == VK_SUCCESS, "Failed to begin readback");
	if (externalWrite)
	{
		VkBufferMemoryBarrier before{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
		before.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT;
		before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
		before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.buffer = source;
		before.size = VK_WHOLE_SIZE;
		vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT |
			VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
			0, nullptr, 1, &before, 0, nullptr);
	}
	VkBufferCopy copy{};
	copy.size = size;
	vkCmdCopyBuffer(command, source, readback.buffer, 1, &copy);
	VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
	barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer = readback.buffer;
	barrier.size = VK_WHOLE_SIZE;
	vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
		0, 0, nullptr, 1, &barrier, 0, nullptr);
	Require(vkEndCommandBuffer(command) == VK_SUCCESS, "Failed to end readback");
	VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
	submit.commandBufferCount = 1;
	submit.pCommandBuffers = &command;
	Require(vkQueueSubmit(context.queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS,
		"Failed to submit readback");
	Require(vkQueueWaitIdle(context.queue) == VK_SUCCESS, "Failed to wait for readback");
	vkFreeCommandBuffers(context.device, context.pool, 1, &command);
}

void MetalBlit(id<MTLDevice> device, id<MTLBuffer> source, NSUInteger sourceOffset,
	id<MTLBuffer> destination, NSUInteger destinationOffset, NSUInteger size)
{
	id<MTLCommandQueue> queue = [device newCommandQueue];
	Require(queue != nil, "Failed to create Metal queue");
	id<MTLCommandBuffer> command = [queue commandBuffer];
	Require(command != nil, "Failed to create Metal command buffer");
	id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
	Require(blit != nil, "Failed to create Metal blit encoder");
	[blit copyFromBuffer:source sourceOffset:sourceOffset toBuffer:destination
		destinationOffset:destinationOffset size:size];
	[blit endEncoding];
	[command commit];
	[command waitUntilCompleted];
	Require(command.status == MTLCommandBufferStatusCompleted, "Metal blit failed");
}

void CheckMappedBytes(VulkanContext& context, const ExternalBuffer& buffer,
	const std::uint8_t* expected, std::size_t size, const char* message)
{
	// Invalidation is valid for both coherent and noncoherent mapped memory.
	void* mapped = nullptr;
	const VkDeviceMemory memory = ExternalBufferTestAccess::Memory(buffer);
	Require(vkMapMemory(context.device, memory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS,
		"Failed to map Vulkan external memory");
	VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
	range.memory = memory;
	range.size = VK_WHOLE_SIZE;
	const VkResult invalidation = vkInvalidateMappedMemoryRanges(context.device, 1, &range);
	const bool visible = invalidation == VK_SUCCESS &&
		std::memcmp(mapped, expected, size) == 0;
	vkUnmapMemory(context.device, memory);
	Require(invalidation == VK_SUCCESS, "Failed to invalidate mapped Vulkan external memory");
	Require(visible, message);
}

void CheckConfigurationRejected(VulkanContext& context)
{
	constexpr char kMessage[] =
		"Metal/Vulkan external memory requires MVK_CONFIG_USE_MTLHEAP=0 before Vulkan initialization.";
	const auto plan = QueryVulkanInterop(context.physicalDevice);
	Require(plan.backend == Backend::Metal && !plan.externalMemory && !plan.externalImport &&
		plan.deviceExtensions.empty() &&
		plan.externalHandleType == static_cast<VkExternalMemoryHandleTypeFlagBits>(0),
		"Metal plan must reject heap-enabled interop without losing backend identity");
	auto expectError = [&](auto operation)
	{
		try { operation(); }
		catch (const std::runtime_error& error)
		{
			Require(std::strcmp(error.what(), kMessage) == 0,
				"Metal config rejection message mismatch");
			return;
		}
		throw std::runtime_error("Metal operation accepted heap-enabled external memory");
	};
	expectError([&]
	{
		(void)platform::ExportVulkanMemoryHandle(context.device, VK_NULL_HANDLE,
			VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT);
	});
	expectError([&]
	{
		(void)platform::ImportVulkanMemoryHandle(context.device, context.physicalDevice,
			VK_NULL_HANDLE, VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT, 0, 0);
	});
	const BackendSelection selection{Backend::Metal, 0, DeviceUUID{}};
	expectError([&]
	{
		ExternalBuffer exported(context.device, context.physicalDevice, selection, 4096, 1);
	});
	const ExternalMemoryView borrowed{ExternalMemoryKind::MetalBuffer, 1, 4096};
	expectError([&]
	{
		ExternalBuffer imported(context.device, context.physicalDevice, selection, borrowed, 4096, 1);
	});
}

void Run(VulkanContext& context)
{
	VkPhysicalDeviceIDProperties IDs{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
	VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
	properties.pNext = &IDs;
	vkGetPhysicalDeviceProperties2(context.physicalDevice, &properties);
	VulkanDeviceIdentity identity{};
	std::memcpy(identity.uuid.data(), IDs.deviceUUID, identity.uuid.size());
	std::memcpy(identity.luid.data(), IDs.deviceLUID, identity.luid.size());
	identity.luidValid = IDs.deviceLUIDValid == VK_TRUE;
	const auto selected = SelectBackend(BackendPreference::Metal, identity);
	Require(selected.has_value(), "Metal device selection failed for Vulkan physical device");
	const auto selection = *selected;
	constexpr std::size_t kSize = 4096;
	constexpr std::size_t kOffset = 256;
	StagingBuffer staging(context, kSize);
	for (std::size_t i = 0; i < kSize; ++i)
		static_cast<std::uint8_t*>(staging.mapped)[i] = static_cast<std::uint8_t>(i ^ 0xA5);
	ExternalBuffer exported(context.device, context.physicalDevice, selection, kSize, 1);
	const auto view = exported.View();
	Require(view.kind == ExternalMemoryKind::MetalBuffer && view.nativeHandle &&
		view.allocationSize >= kSize && view.offset == 0, "Invalid exported Metal buffer view");
	auto tensor = ImportExternalMemory(selection, view, {{kSize}, DType::UInt8});
	std::unique_ptr<DLManagedTensor, void (*)(DLManagedTensor*)> dlpack(
		tensor.ExportDLPack(), [](DLManagedTensor* value) { value->deleter(value); });
	Require(dlpack->dl_tensor.device.device_type == kDLMetal &&
		dlpack->dl_tensor.byte_offset == 0, "Incorrect Metal DLPack metadata");
	Require(dlpack->dl_tensor.data == reinterpret_cast<void*>(view.nativeHandle),
		"DLPack data pointer does not match exported MTLBuffer");
	context.Copy(exported, staging.buffer, kSize);
	id<MTLBuffer> metal = (__bridge id<MTLBuffer>)dlpack->dl_tensor.data;
	CheckMappedBytes(context, exported, static_cast<const std::uint8_t*>(staging.mapped),
		kSize, "Vulkan transfer is not visible in mapped exported memory");
	std::cout << "Vulkan transfer -> mapped export: visible\n";
	Require(metal.storageMode == MTLStorageModeShared, "Exported MTLBuffer is not shared storage");
	const bool exportVisible = std::memcmp(metal.contents, staging.mapped, kSize) == 0;
	Require(exportVisible, "Vulkan writes are not visible in exported MTLBuffer contents");

	id<MTLDevice> metalDevice = metal.device;
	id<MTLBuffer> metalReadback = [metalDevice newBufferWithLength:kSize
		options:MTLResourceStorageModeShared];
	Require(metalReadback != nil, "Failed to allocate Metal GPU readback buffer");
	MetalBlit(metalDevice, metal, 0, metalReadback, 0, kSize);
	Require(std::memcmp(metalReadback.contents, staging.mapped, kSize) == 0,
		"Metal GPU blit did not observe Vulkan-written exported buffer");
	id<MTLBuffer> metalUpload = [metalDevice newBufferWithLength:kSize
		options:MTLResourceStorageModeShared];
	Require(metalUpload != nil, "Failed to allocate Metal GPU upload buffer");
	std::memset(metalUpload.contents, 0x5A, kSize);
	MetalBlit(metalDevice, metalUpload, 0, metal, 0, kSize);
	StagingBuffer exportedReadback(context, kSize);
	ReadBuffer(context, ExternalBufferTestAccess::Buffer(exported), exportedReadback, kSize, true);
	for (std::size_t i = 0; i < kSize; ++i)
		Require(static_cast<const std::uint8_t*>(exportedReadback.mapped)[i] == 0x5A,
			"Vulkan readback did not observe Metal GPU blit into exported buffer");
	Require(std::memcmp(metal.contents, metalUpload.contents, kSize) == 0,
		"Metal GPU blit did not update exported MTLBuffer");

	id<MTLBuffer> importedMetal = [metalDevice newBufferWithLength:kSize
		options:MTLResourceStorageModeShared];
	Require(importedMetal != nil, "Failed to allocate Metal import buffer");
	std::memset(metalUpload.contents, 0x3C, kSize);
	MetalBlit(metalDevice, metalUpload, 0, importedMetal, 0, kSize);
	const ExternalMemoryView importedView{ExternalMemoryKind::MetalBuffer,
		reinterpret_cast<std::uint64_t>((__bridge void*)importedMetal), kSize, kOffset};
	{
		ExternalMemoryView overstated = importedView;
		overstated.allocationSize = kSize * 2;
		bool rejected = false;
		try { ExternalBuffer invalid(context.device, context.physicalDevice, selection,
			overstated, kSize - 2 * kOffset, 3); }
		catch (const std::invalid_argument&) { rejected = true; }
		Require(rejected, "Vulkan import accepted overstated Metal buffer allocation size");
	}
	{
		ExternalBuffer imported(context.device, context.physicalDevice, selection, importedView,
			kSize - 2 * kOffset, 2);
		Require(imported.Offset() == kOffset, "Imported view lost its offset");
		auto importedTensor = ImportExternalMemory(selection, importedView,
			{{kSize - 2 * kOffset}, DType::UInt8});
		auto* capsule = importedTensor.ExportDLPack();
		Require(capsule->dl_tensor.byte_offset == kOffset, "Metal DLPack lost its offset");
		capsule->deleter(capsule);
		StagingBuffer readback(context, kSize);
		ReadBuffer(context, ExternalBufferTestAccess::Buffer(imported), readback, kSize, true);
		for (std::size_t i = 0; i < kSize; ++i)
			Require(static_cast<const std::uint8_t*>(readback.mapped)[i] == 0x3C,
				"Metal GPU blit is not visible across the entire imported Vulkan buffer");
		std::cout << "Metal -> Vulkan readback: visible\n";
		std::array<std::uint8_t, kSize> expectedMetalBytes{};
		expectedMetalBytes.fill(0x3C);
		CheckMappedBytes(context, imported, expectedMetalBytes.data(), expectedMetalBytes.size(),
			"Metal GPU blit is not visible across the entire mapped Vulkan import");
		std::cout << "Metal -> mapped Vulkan import: visible\n";
		context.Copy(imported, staging.buffer, kSize - 2 * kOffset);
	}
	const auto* bytes = static_cast<const std::uint8_t*>(importedMetal.contents);
	bool importCopyVisible = true;
	for (std::size_t i = 0; i < kSize; ++i)
		importCopyVisible &= bytes[i] == (i >= kOffset && i < kSize - kOffset
			? static_cast<const std::uint8_t*>(staging.mapped)[i - kOffset] : 0x3C);
	Require(bytes[0] == 0x3C && bytes[kSize - 1] == 0x3C,
		"Vulkan copy changed bytes outside imported Metal view");
	Require(importCopyVisible, "Vulkan copy to imported Metal buffer changed wrong bytes");
	MetalBlit(metalDevice, importedMetal, 0, metalReadback, 0, kSize);
	Require(std::memcmp(metalReadback.contents, importedMetal.contents, kSize) == 0,
		"Metal GPU readback did not observe Vulkan copy to imported buffer");
	bool synchronizationRejected = false;
	try { Synchronize(selection); }
	catch (const std::runtime_error&) { synchronizationRejected = true; }
	Require(synchronizationRejected, "Metal Synchronize must fail explicitly");

	bool testedWrongDevice = false;
	for (id<MTLDevice> other in MTLCopyAllDevices())
	{
		if (other.registryID == metalDevice.registryID)
			continue;
		__attribute__((objc_precise_lifetime)) id<MTLBuffer> wrong = [other newBufferWithLength:kSize
			options:MTLResourceStorageModeShared];
		Require(wrong != nil, "Failed to allocate wrong-device Metal buffer");
		const ExternalMemoryView wrongView{ExternalMemoryKind::MetalBuffer,
			reinterpret_cast<std::uint64_t>((__bridge void*)wrong), kSize};
		bool rejected = false;
		try { (void)ImportExternalMemory(selection, wrongView, {{kSize}, DType::UInt8}); }
		catch (const std::invalid_argument&) { rejected = true; }
		Require(rejected, "Metal import accepted a buffer from another device");
		rejected = false;
		try { ExternalBuffer invalid(context.device, context.physicalDevice, selection,
			wrongView, kSize, 3); }
		catch (const std::invalid_argument&) { rejected = true; }
		Require(rejected, "Vulkan import accepted Metal buffer from another device");
		testedWrongDevice = true;
		break;
	}
	if (!testedWrongDevice)
		std::cout << "Wrong-device reverse import check skipped: no second Metal device\n";
	std::cout << "Vulkan <-> Metal GPU blits: visible\n";
}
}

int main(int argc, char** argv)
{
	@autoreleasepool
	{
		try
		{
			const bool expectRejected = argc == 2 &&
				std::strcmp(argv[1], "--expect-config-rejected") == 0;
			Require(argc == 1 || expectRejected, "Unknown Metal interop test argument");
			VulkanContext context;
			if (!context.Initialize(expectRejected))
			{
				std::cout << "SKIP: Vulkan Metal external-memory extension unavailable\n";
				return 77;
			}
			if (expectRejected)
			{
				CheckConfigurationRejected(context);
				std::cout << "Metal heap-enabled configuration rejected explicitly\n";
				return 0;
			}
			Run(context);
			std::cout << "Metal/Vulkan round-trip passed\n";
			return 0;
		}
		catch (const std::exception& error)
		{
			std::cerr << error.what() << '\n';
			return 1;
		}
	}
}
