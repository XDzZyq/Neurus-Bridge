#include "neurus_bridge/ExternalBuffer.hpp"

#include "platforms/NativeHandle.hpp"
#include "platforms/VulkanExternalMemory.hpp"

#include <stdexcept>
#include <utility>

namespace neurus::bridge
{

ExternalBuffer::ExternalBuffer(VkDevice device, VkDeviceMemory memory,
                               std::uint64_t allocationSize,
                               VkExternalMemoryHandleTypeFlagBits handleType)
	: m_device(device)
	, m_memory(memory)
	, m_allocationSize(allocationSize)
	, m_handleType(handleType)
{
	if (!m_device || !m_memory || !m_allocationSize)
		throw std::invalid_argument("ExternalBuffer requires a device, memory and nonzero size");
}

ExternalBuffer::~ExternalBuffer()
{
	platform::CloseNativeHandle(m_exportedHandle);
}

ExternalBuffer::ExternalBuffer(ExternalBuffer&& other) noexcept
	: m_device(std::exchange(other.m_device, VK_NULL_HANDLE))
	, m_memory(std::exchange(other.m_memory, VK_NULL_HANDLE))
	, m_allocationSize(std::exchange(other.m_allocationSize, 0))
	, m_handleType(other.m_handleType)
	, m_exportedHandle(std::exchange(other.m_exportedHandle, 0))
{
}

ExternalBuffer& ExternalBuffer::operator=(ExternalBuffer&& other) noexcept
{
	if (this != &other)
	{
		platform::CloseNativeHandle(m_exportedHandle);
		m_device = std::exchange(other.m_device, VK_NULL_HANDLE);
		m_memory = std::exchange(other.m_memory, VK_NULL_HANDLE);
		m_allocationSize = std::exchange(other.m_allocationSize, 0);
		m_handleType = other.m_handleType;
		m_exportedHandle = std::exchange(other.m_exportedHandle, 0);
	}
	return *this;
}

std::uint64_t ExternalBuffer::Handle() const
{
	if (!m_exportedHandle)
		m_exportedHandle = platform::ExportVulkanMemoryHandle(m_device, m_memory, m_handleType);
	return m_exportedHandle;
}

ExternalMemoryView ExternalBuffer::View() const
{
	return {ExternalMemoryKind::OpaqueHandle, Handle(), m_allocationSize};
}

}  // namespace neurus::bridge
