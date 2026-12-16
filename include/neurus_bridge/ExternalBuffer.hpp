#pragma once

#include "neurus_bridge/ExternalMemory.hpp"
#include "neurus_bridge/VulkanInterop.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>

namespace neurus::bridge
{

/// Owns the native export handle for a Vulkan allocation created by the host.
///
/// The handle is generated lazily from the provided device and memory handles
/// and may be backed by any accelerator transport selected by Neurus-Bridge.
/// The destructor closes it through the matching platform backend.
class ExternalBuffer
{
public:
	ExternalBuffer(VkDevice device, VkDeviceMemory memory, std::uint64_t allocationSize,
	               VkExternalMemoryHandleTypeFlagBits handleType);
	~ExternalBuffer();

	ExternalBuffer(const ExternalBuffer&) = delete;
	ExternalBuffer& operator=(const ExternalBuffer&) = delete;
	ExternalBuffer(ExternalBuffer&& other) noexcept;
	ExternalBuffer& operator=(ExternalBuffer&& other) noexcept;

	std::uint64_t Handle() const;
	ExternalMemoryView View() const;
	std::uint64_t AllocationSize() const { return m_allocationSize; }
	VkExternalMemoryHandleTypeFlagBits HandleType() const { return m_handleType; }

private:
	VkDevice m_device = VK_NULL_HANDLE;
	VkDeviceMemory m_memory = VK_NULL_HANDLE;
	std::uint64_t m_allocationSize = 0;
	VkExternalMemoryHandleTypeFlagBits m_handleType = {};
	mutable std::uint64_t m_exportedHandle = 0;
};

}  // namespace neurus::bridge
