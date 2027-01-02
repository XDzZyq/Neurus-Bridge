#pragma once

#include "neurus_bridge/Backend.hpp"
#include "neurus_bridge/ExternalMemory.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>

namespace neurus::bridge
{

struct ExternalImageCopyRegion
{
	VkImage image = VK_NULL_HANDLE;
	VkFormat format = VK_FORMAT_UNDEFINED;
	VkImageAspectFlags aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	VkExtent2D extent{};
};

/// Owns a backend-selected Vulkan transport allocation for one external buffer.
///
/// CPU selections allocate mapped coherent host memory exposed as HostPointer;
/// CUDA selections allocate dedicated device-local exportable memory exposed as
/// an OpaqueHandle whose native handle is owned and closed by this class. Metal
/// allocations export a MetalBuffer view; imported Metal views borrow the handle.
/// Copy methods record tightly packed copies and internal-buffer barriers into a
/// caller-provided command buffer without submitting or waiting.
class ExternalBuffer
{
public:
	ExternalBuffer(VkDevice device, VkPhysicalDevice physicalDevice,
	               const BackendSelection& selection,
	               std::uint64_t byteSize, std::uint64_t generation,
	               const char* debugName = nullptr);
	ExternalBuffer(VkDevice device, VkPhysicalDevice physicalDevice,
	               const BackendSelection& selection, const ExternalMemoryView& imported,
	               std::uint64_t byteSize, std::uint64_t generation,
	               const char* debugName = nullptr);
	~ExternalBuffer();

	ExternalBuffer(const ExternalBuffer&) = delete;
	ExternalBuffer& operator=(const ExternalBuffer&) = delete;
	ExternalBuffer(ExternalBuffer&&) noexcept;
	ExternalBuffer& operator=(ExternalBuffer&&) noexcept;

	ExternalMemoryView View() const;
	const BackendSelection& Selection() const;
	std::uint64_t Generation() const;
	std::uint64_t ByteSize() const;
	std::uint64_t Offset() const;

	void RecordImageToBuffer(VkCommandBuffer commandBuffer,
	                         const ExternalImageCopyRegion& source);
	void RecordBufferToImage(VkCommandBuffer commandBuffer,
	                         const ExternalImageCopyRegion& destination);
	void RecordBufferToBuffer(VkCommandBuffer commandBuffer,
	                          VkBuffer sourceBuffer, VkDeviceSize sourceOffset,
	                          VkDeviceSize byteCount);

private:
	// Test-only access for independent raw Vulkan full-range readback.
	friend struct ExternalBufferTestAccess;
	VkDevice m_device = VK_NULL_HANDLE;
	VkBuffer m_buffer = VK_NULL_HANDLE;
	VkDeviceMemory m_memory = VK_NULL_HANDLE;
	void* m_mapped = nullptr;
	bool m_isMapped = false;
	std::uint64_t m_allocationSize = 0;
	std::uint64_t m_byteSize = 0;
	std::uint64_t m_offset = 0;
	std::uint64_t m_generation = 0;
	std::uint64_t m_exportedHandle = 0;
	ExternalMemoryView m_view{};
	BackendSelection m_selection{};
};

}  // namespace neurus::bridge
