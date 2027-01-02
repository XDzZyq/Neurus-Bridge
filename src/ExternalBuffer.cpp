#include "neurus_bridge/ExternalBuffer.hpp"

#include "ExternalBufferSupport.hpp"
#include "neurus_bridge/VulkanInterop.hpp"
#include "platforms/NativeHandle.hpp"
#include "platforms/Metal.hpp"
#include "platforms/VulkanExternalMemory.hpp"

#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

namespace neurus::bridge
{

namespace
{

constexpr const char* kMetalConfigurationError =
	"Metal/Vulkan external memory requires MVK_CONFIG_USE_MTLHEAP=0 before Vulkan initialization.";

std::uint32_t SelectMemoryType(VkPhysicalDevice physicalDevice, std::uint32_t typeBits,
	VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred)
{
	VkPhysicalDeviceMemoryProperties properties{};
	vkGetPhysicalDeviceMemoryProperties(physicalDevice, &properties);
	if (!typeBits)
		throw std::runtime_error("Vulkan buffer has no compatible memory types");
	const std::uint32_t invalid = std::numeric_limits<std::uint32_t>::max();
	std::uint32_t fallback = invalid;
	for (std::uint32_t index = 0; index < properties.memoryTypeCount; ++index)
	{
		if ((typeBits & (1u << index)) == 0)
			continue;
		const VkMemoryPropertyFlags flags = properties.memoryTypes[index].propertyFlags;
		if ((flags & required) != required)
			continue;
		if (preferred != 0 && (flags & preferred) == preferred)
			return index;
		if (fallback == invalid)
			fallback = index;
	}
	if (fallback == invalid)
		throw std::runtime_error("Vulkan buffer has no compatible memory type");
	return fallback;
}

void ReleaseResources(VkDevice device, VkBuffer& buffer, VkDeviceMemory& memory,
	void*& mapped, bool& isMapped, std::uint64_t& exportedHandle) noexcept
{
	if (isMapped && device != VK_NULL_HANDLE && memory != VK_NULL_HANDLE)
		vkUnmapMemory(device, memory);
	isMapped = false;
	mapped = nullptr;
	platform::CloseNativeHandle(exportedHandle);
	exportedHandle = 0;
	if (device != VK_NULL_HANDLE && buffer != VK_NULL_HANDLE)
		vkDestroyBuffer(device, buffer, nullptr);
	buffer = VK_NULL_HANDLE;
	if (device != VK_NULL_HANDLE && memory != VK_NULL_HANDLE)
		vkFreeMemory(device, memory, nullptr);
	memory = VK_NULL_HANDLE;
}

std::uint32_t BytesPerPixel(VkFormat format)
{
	switch (format)
	{
	case VK_FORMAT_R16G16B16A16_SFLOAT: return 8;
	case VK_FORMAT_R8G8B8A8_UNORM:
	case VK_FORMAT_R8G8B8A8_SRGB: return 4;
	case VK_FORMAT_R8_UNORM: return 1;
	case VK_FORMAT_R32_UINT:
	case VK_FORMAT_R32_SFLOAT:
	case VK_FORMAT_D32_SFLOAT: return 4;
	default: return 0;
	}
}

void ValidateImageCopyRegion(VkCommandBuffer commandBuffer,
	const ExternalImageCopyRegion& region, std::uint64_t byteSize, std::uint64_t offset)
{
	if (!commandBuffer)
		throw std::invalid_argument("External buffer copy requires a command buffer");
	if (!region.image)
		throw std::invalid_argument("External buffer image copy requires an image");
	if (!region.extent.width || !region.extent.height)
		throw std::invalid_argument("External buffer image copy requires a nonzero extent");
	const std::uint32_t bytesPerPixel = BytesPerPixel(region.format);
	if (!bytesPerPixel)
		throw std::invalid_argument("Unsupported image format for external buffer copy");
	if (offset % bytesPerPixel != 0)
		throw std::invalid_argument("External buffer image copy offset must align to the format texel size");
	const VkImageAspectFlags expectedAspect = region.format == VK_FORMAT_D32_SFLOAT
		? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
	if (region.aspectMask != expectedAspect)
		throw std::invalid_argument("Image aspect mask does not match the external buffer format");
	const std::uint64_t width = region.extent.width;
	const std::uint64_t height = region.extent.height;
	const std::uint64_t maxValue = std::numeric_limits<std::uint64_t>::max();
	if (width > maxValue / height)
		throw std::overflow_error("Image extent overflows the external buffer byte count");
	const std::uint64_t pixels = width * height;
	if (pixels > maxValue / bytesPerPixel)
		throw std::overflow_error("Image extent overflows the external buffer byte count");
	if (pixels * bytesPerPixel != byteSize)
		throw std::invalid_argument("Image extent does not match the external buffer byte size");
}

void RecordBufferBarrier(VkCommandBuffer commandBuffer, VkBuffer buffer,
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
	vkCmdPipelineBarrier(commandBuffer, sourceStage, destinationStage, 0, 0, nullptr, 1, &barrier,
		0, nullptr);
}

void RecordBeforeBufferWrite(VkCommandBuffer commandBuffer, VkBuffer buffer)
{
	RecordBufferBarrier(commandBuffer, buffer,
		VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
		VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT |
			VK_ACCESS_HOST_READ_BIT | VK_ACCESS_HOST_WRITE_BIT,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
}

void RecordAfterBufferWrite(VkCommandBuffer commandBuffer, VkBuffer buffer)
{
	RecordBufferBarrier(commandBuffer, buffer,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
		VK_ACCESS_HOST_READ_BIT | VK_ACCESS_MEMORY_READ_BIT);
}

void RecordBeforeBufferRead(VkCommandBuffer commandBuffer, VkBuffer buffer)
{
	RecordBufferBarrier(commandBuffer, buffer,
		VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
		VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
}

VkBufferImageCopy MakeBufferImageCopy(const ExternalImageCopyRegion& region, std::uint64_t offset)
{
	VkBufferImageCopy copy{};
	copy.bufferOffset = offset;
	copy.bufferRowLength = 0;
	copy.bufferImageHeight = 0;
	copy.imageSubresource.aspectMask = region.aspectMask;
	copy.imageSubresource.mipLevel = 0;
	copy.imageSubresource.baseArrayLayer = 0;
	copy.imageSubresource.layerCount = 1;
	copy.imageOffset = VkOffset3D{0, 0, 0};
	copy.imageExtent = VkExtent3D{region.extent.width, region.extent.height, 1};
	return copy;
}

}  // namespace

ExternalBuffer::ExternalBuffer(VkDevice device, VkPhysicalDevice physicalDevice,
	const BackendSelection& selection, std::uint64_t byteSize, std::uint64_t generation,
	const char* debugName)
	: m_device(device)
	, m_byteSize(byteSize)
	, m_generation(generation)
	, m_selection(selection)
{
	if (!m_device)
		throw std::invalid_argument("External buffer requires a Vulkan device");
	if (!physicalDevice)
		throw std::invalid_argument("External buffer requires a Vulkan physical device");
	if (!m_byteSize)
		throw std::invalid_argument("External buffer requires a nonzero byte size");
	if (!m_generation)
		throw std::invalid_argument("External buffer requires a nonzero generation");
	ValidateBackendSelection(m_selection);

	const bool cudaPath = m_selection.backend == Backend::CUDA;
	const bool metalPath = m_selection.backend == Backend::Metal;
	if (metalPath && !platform::VulkanExternalMemoryConfigurationReady())
		throw std::runtime_error(kMetalConfigurationError);
	const bool externalPath = cudaPath || metalPath;
	VkExternalMemoryHandleTypeFlagBits handleType = detail::kNoExternalHandleType;
	VkExternalMemoryBufferCreateInfo externalBufferInfo{
		VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
	if (externalPath)
	{
		const VulkanInteropPlan plan = QueryVulkanInterop(physicalDevice);
		if (plan.backend != m_selection.backend || !detail::HasTransferExport(plan))
			throw std::runtime_error(
				"Vulkan external-memory export is unavailable for the selected backend");
		handleType = plan.externalHandleType;
		externalBufferInfo.handleTypes =
			static_cast<VkExternalMemoryHandleTypeFlags>(handleType);
	}

	VkBuffer buffer = VK_NULL_HANDLE;
	VkDeviceMemory memory = VK_NULL_HANDLE;
	void* mapped = nullptr;
	bool isMapped = false;
	std::uint64_t exportedHandle = 0;
	std::uint64_t allocationSize = 0;

	try
	{
		VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
		bufferInfo.size = static_cast<VkDeviceSize>(m_byteSize);
		bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
		bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
		if (externalPath)
			bufferInfo.pNext = &externalBufferInfo;
		if (vkCreateBuffer(m_device, &bufferInfo, nullptr, &buffer) != VK_SUCCESS)
			throw std::runtime_error("Failed to create external transport buffer");

		VkMemoryRequirements requirements{};
		vkGetBufferMemoryRequirements(m_device, buffer, &requirements);
		allocationSize = static_cast<std::uint64_t>(requirements.size);

		VkMemoryDedicatedAllocateInfo dedicatedInfo{
			VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
		VkExportMemoryAllocateInfo exportInfo{
			VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
		VkMemoryAllocateInfo allocateInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
		allocateInfo.allocationSize = requirements.size;
		if (!externalPath)
		{
			allocateInfo.memoryTypeIndex = SelectMemoryType(physicalDevice,
				requirements.memoryTypeBits,
				VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
				VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
		}
		else
		{
			// MTLBuffer.contents is available only for shared (host-visible) storage.
			allocateInfo.memoryTypeIndex = metalPath
				? SelectMemoryType(physicalDevice, requirements.memoryTypeBits,
					VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
				: SelectMemoryType(physicalDevice, requirements.memoryTypeBits,
					VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
			dedicatedInfo.buffer = buffer;
			exportInfo.handleTypes =
				static_cast<VkExternalMemoryHandleTypeFlags>(handleType);
			exportInfo.pNext = &dedicatedInfo;
			allocateInfo.pNext = &exportInfo;
		}
		if (vkAllocateMemory(m_device, &allocateInfo, nullptr, &memory) != VK_SUCCESS)
			throw std::runtime_error("Failed to allocate external transport memory");
		if (vkBindBufferMemory(m_device, buffer, memory, 0) != VK_SUCCESS)
			throw std::runtime_error("Failed to bind external transport buffer memory");
		if (!externalPath)
		{
			if (vkMapMemory(m_device, memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
				throw std::runtime_error("Failed to map external transport buffer memory");
			isMapped = true;
		}
		else
		{
			exportedHandle = platform::ExportVulkanMemoryHandle(m_device, memory, handleType);
			if (metalPath)
			{
				const platform::MetalBufferInfo info = platform::RetainMetalBuffer(exportedHandle);
				platform::ReleaseMetalBuffer(exportedHandle);
				if (!info.length || info.length < m_byteSize)
					throw std::runtime_error("Exported Metal buffer has invalid length");
				allocationSize = info.length;
			}
		}
	}
	catch (...)
	{
		ReleaseResources(m_device, buffer, memory, mapped, isMapped, exportedHandle);
		throw;
	}

	m_buffer = buffer;
	m_memory = memory;
	m_mapped = mapped;
	m_isMapped = isMapped;
	m_allocationSize = allocationSize;
	m_exportedHandle = exportedHandle;
	if (metalPath)
	{
		m_view = ExternalMemoryView{ExternalMemoryKind::MetalBuffer,
			m_exportedHandle, m_allocationSize, 0};
	}
	else if (cudaPath)
	{
		m_view = ExternalMemoryView{
			ExternalMemoryKind::OpaqueHandle, m_exportedHandle, m_allocationSize};
	}
	else
	{
		m_view = ExternalMemoryView{ExternalMemoryKind::HostPointer,
			static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(m_mapped)),
			m_allocationSize};
	}

	if (debugName && debugName[0] != '\0')
	{
		const auto setObjectName = reinterpret_cast<PFN_vkSetDebugUtilsObjectNameEXT>(
			vkGetDeviceProcAddr(m_device, "vkSetDebugUtilsObjectNameEXT"));
		if (setObjectName)
		{
			VkDebugUtilsObjectNameInfoEXT nameInfo{
				VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT};
			nameInfo.objectType = VK_OBJECT_TYPE_BUFFER;
			nameInfo.objectHandle =
				static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(m_buffer));
			nameInfo.pObjectName = debugName;
			setObjectName(m_device, &nameInfo);
		}
	}
}

ExternalBuffer::ExternalBuffer(VkDevice device, VkPhysicalDevice physicalDevice,
	const BackendSelection& selection, const ExternalMemoryView& imported,
	std::uint64_t byteSize, std::uint64_t generation, const char* debugName)
	: m_device(device)
	, m_byteSize(byteSize)
	, m_offset(imported.offset)
	, m_generation(generation)
	, m_view(imported)
	, m_selection(selection)
{
	if (!device || !physicalDevice || !generation || selection.backend != Backend::Metal ||
		selection.deviceIndex < 0 || imported.kind != ExternalMemoryKind::MetalBuffer ||
		!imported.nativeHandle || !imported.allocationSize || !byteSize ||
		imported.offset > std::numeric_limits<std::uint64_t>::max() - byteSize ||
		imported.offset + byteSize > imported.allocationSize)
		throw std::invalid_argument("Invalid Metal external buffer import");
	ValidateBackendSelection(selection);
	if (!platform::VulkanExternalMemoryConfigurationReady())
		throw std::runtime_error(kMetalConfigurationError);
	const VulkanInteropPlan plan = QueryVulkanInterop(physicalDevice);
	const platform::VulkanExternalMemoryPlatform capability =
		platform::VulkanExternalMemoryForPlatform();
	if (plan.backend != Backend::Metal || !plan.externalMemory || !plan.externalImport ||
		plan.externalHandleType != capability.handleType || capability.backend != Backend::Metal)
		throw std::runtime_error("Vulkan Metal external-memory import is unavailable");
	// The caller's declared size and selection are not trustworthy. Hold the
	// Objective-C object alive through the Vulkan import and release on every path.
	const auto registryIDs = platform::ListMetalDeviceRegistryIDs();
	if (static_cast<std::size_t>(selection.deviceIndex) >= registryIDs.size())
		throw std::invalid_argument("Selected Metal device index is unavailable");
	const auto metadata = platform::RetainMetalBuffer(imported.nativeHandle);
	const auto release = [](std::uint64_t* handle)
	{
		platform::ReleaseMetalBuffer(*handle);
	};
	std::uint64_t retainedHandle = imported.nativeHandle;
	const std::unique_ptr<std::uint64_t, decltype(release)> retained(&retainedHandle, release);
	if (metadata.length < imported.allocationSize)
		throw std::invalid_argument("Metal buffer allocation size exceeds native buffer length");
	if (metadata.deviceRegistryID != registryIDs[selection.deviceIndex])
		throw std::invalid_argument("Metal buffer device does not match selected device");
	VkBuffer buffer = VK_NULL_HANDLE;
	VkDeviceMemory memory = VK_NULL_HANDLE;
	void* mapped = nullptr;
	bool isMapped = false;
	std::uint64_t exportedHandle = 0;
	try
	{
		VkExternalMemoryBufferCreateInfo externalInfo{
			VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
		externalInfo.handleTypes = capability.handleType;
		VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
		bufferInfo.pNext = &externalInfo;
		bufferInfo.size = imported.allocationSize;
		bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
		bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
		if (vkCreateBuffer(device, &bufferInfo, nullptr, &buffer) != VK_SUCCESS)
			throw std::runtime_error("Failed to create imported Metal transport buffer");
		memory = platform::ImportVulkanMemoryHandle(device, physicalDevice, buffer,
			capability.handleType, imported.nativeHandle, imported.allocationSize);
		if (vkBindBufferMemory(device, buffer, memory, 0) != VK_SUCCESS)
			throw std::runtime_error("Failed to bind imported Metal transport buffer");
	}
	catch (...)
	{
		ReleaseResources(device, buffer, memory, mapped, isMapped, exportedHandle);
		throw;
	}
	m_buffer = buffer;
	m_memory = memory;
	m_allocationSize = imported.allocationSize;
	(void)debugName;
}

ExternalBuffer::~ExternalBuffer()
{
	ReleaseResources(m_device, m_buffer, m_memory, m_mapped, m_isMapped, m_exportedHandle);
}

ExternalBuffer::ExternalBuffer(ExternalBuffer&& other) noexcept
	: m_device(std::exchange(other.m_device, VK_NULL_HANDLE))
	, m_buffer(std::exchange(other.m_buffer, VK_NULL_HANDLE))
	, m_memory(std::exchange(other.m_memory, VK_NULL_HANDLE))
	, m_mapped(std::exchange(other.m_mapped, nullptr))
	, m_isMapped(std::exchange(other.m_isMapped, false))
	, m_allocationSize(std::exchange(other.m_allocationSize, 0))
	, m_byteSize(std::exchange(other.m_byteSize, 0))
	, m_offset(std::exchange(other.m_offset, 0))
	, m_generation(std::exchange(other.m_generation, 0))
	, m_exportedHandle(std::exchange(other.m_exportedHandle, 0))
	, m_view(std::exchange(other.m_view, ExternalMemoryView{}))
	, m_selection(std::exchange(other.m_selection, BackendSelection{}))
{
}

ExternalBuffer& ExternalBuffer::operator=(ExternalBuffer&& other) noexcept
{
	if (this != &other)
	{
		ReleaseResources(m_device, m_buffer, m_memory, m_mapped, m_isMapped, m_exportedHandle);
		m_device = std::exchange(other.m_device, VK_NULL_HANDLE);
		m_buffer = std::exchange(other.m_buffer, VK_NULL_HANDLE);
		m_memory = std::exchange(other.m_memory, VK_NULL_HANDLE);
		m_mapped = std::exchange(other.m_mapped, nullptr);
		m_isMapped = std::exchange(other.m_isMapped, false);
		m_allocationSize = std::exchange(other.m_allocationSize, 0);
		m_byteSize = std::exchange(other.m_byteSize, 0);
		m_offset = std::exchange(other.m_offset, 0);
		m_generation = std::exchange(other.m_generation, 0);
		m_exportedHandle = std::exchange(other.m_exportedHandle, 0);
		m_view = std::exchange(other.m_view, ExternalMemoryView{});
		m_selection = std::exchange(other.m_selection, BackendSelection{});
	}
	return *this;
}

ExternalMemoryView ExternalBuffer::View() const
{
	return m_view;
}

const BackendSelection& ExternalBuffer::Selection() const
{
	return m_selection;
}

std::uint64_t ExternalBuffer::Generation() const
{
	return m_generation;
}

std::uint64_t ExternalBuffer::ByteSize() const
{
	return m_byteSize;
}

std::uint64_t ExternalBuffer::Offset() const
{
	return m_offset;
}

void ExternalBuffer::RecordImageToBuffer(VkCommandBuffer commandBuffer,
	const ExternalImageCopyRegion& source)
{
	if (!m_buffer)
		throw std::invalid_argument("External buffer is not allocated");
	ValidateImageCopyRegion(commandBuffer, source, m_byteSize, m_offset);
	RecordBeforeBufferWrite(commandBuffer, m_buffer);
	const VkBufferImageCopy copy = MakeBufferImageCopy(source, m_offset);
	vkCmdCopyImageToBuffer(commandBuffer, source.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		m_buffer, 1, &copy);
	RecordAfterBufferWrite(commandBuffer, m_buffer);
}

void ExternalBuffer::RecordBufferToImage(VkCommandBuffer commandBuffer,
	const ExternalImageCopyRegion& destination)
{
	if (!m_buffer)
		throw std::invalid_argument("External buffer is not allocated");
	ValidateImageCopyRegion(commandBuffer, destination, m_byteSize, m_offset);
	RecordBeforeBufferRead(commandBuffer, m_buffer);
	const VkBufferImageCopy copy = MakeBufferImageCopy(destination, m_offset);
	vkCmdCopyBufferToImage(commandBuffer, m_buffer, destination.image,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
}

void ExternalBuffer::RecordBufferToBuffer(VkCommandBuffer commandBuffer,
	VkBuffer sourceBuffer, VkDeviceSize sourceOffset, VkDeviceSize byteCount)
{
	if (!m_buffer)
		throw std::invalid_argument("External buffer is not allocated");
	if (!commandBuffer)
		throw std::invalid_argument("External buffer copy requires a command buffer");
	if (!sourceBuffer)
		throw std::invalid_argument("External buffer copy requires a source buffer");
	if (byteCount != m_byteSize)
		throw std::invalid_argument("Buffer copy size must equal the external buffer byte size");
	if (sourceOffset > std::numeric_limits<VkDeviceSize>::max() - byteCount)
		throw std::overflow_error("Source buffer range overflows the address space");
	RecordBeforeBufferWrite(commandBuffer, m_buffer);
	VkBufferCopy copy{};
	copy.srcOffset = sourceOffset;
	copy.dstOffset = m_offset;
	copy.size = byteCount;
	vkCmdCopyBuffer(commandBuffer, sourceBuffer, m_buffer, 1, &copy);
	RecordAfterBufferWrite(commandBuffer, m_buffer);
}

}  // namespace neurus::bridge
