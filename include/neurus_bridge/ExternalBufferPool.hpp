#pragma once

#include "neurus_bridge/Backend.hpp"
#include "neurus_bridge/ExternalBuffer.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace neurus::bridge
{

/// Owns keyed external transport buffers shared through reference-counted leases.
///
/// A matching key, byte size and backend selection reuses the pooled buffer and
/// generation. Mismatches allocate a new buffer with a monotonic nonzero
/// generation before replacing the entry; replaced allocations are retained in
/// retired storage until Clear(). Outstanding shared_ptr leases remain valid
/// after replacement and Clear().
class ExternalBufferPool
{
public:
	ExternalBufferPool(VkDevice device, VkPhysicalDevice physicalDevice);
	~ExternalBufferPool();
	ExternalBufferPool(const ExternalBufferPool&) = delete;
	ExternalBufferPool& operator=(const ExternalBufferPool&) = delete;

	bool Supports(const BackendSelection& selection) const;
	std::shared_ptr<ExternalBuffer> Acquire(
		std::string_view key, std::uint64_t byteSize,
		const BackendSelection& selection, const char* debugName = nullptr);
	void Clear();

private:
	VkDevice m_device = VK_NULL_HANDLE;
	VkPhysicalDevice m_physicalDevice = VK_NULL_HANDLE;
	std::unordered_map<std::string, std::shared_ptr<ExternalBuffer>> m_entries;
	std::vector<std::shared_ptr<ExternalBuffer>> m_retired;
	std::uint64_t m_nextGeneration = 0;
};

}  // namespace neurus::bridge
