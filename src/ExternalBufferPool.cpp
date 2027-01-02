#include "neurus_bridge/ExternalBufferPool.hpp"

#include "ExternalBufferSupport.hpp"
#include "neurus_bridge/VulkanInterop.hpp"

#include <limits>
#include <stdexcept>

namespace neurus::bridge
{

ExternalBufferPool::ExternalBufferPool(VkDevice device, VkPhysicalDevice physicalDevice)
	: m_device(device)
	, m_physicalDevice(physicalDevice)
{
	if (!m_device)
		throw std::invalid_argument("External buffer pool requires a Vulkan device");
	if (!m_physicalDevice)
		throw std::invalid_argument("External buffer pool requires a Vulkan physical device");
}

ExternalBufferPool::~ExternalBufferPool() = default;

bool ExternalBufferPool::Supports(const BackendSelection& selection) const
{
	switch (selection.backend)
	{
	case Backend::CPU:
		return selection.deviceIndex == 0;
	case Backend::CUDA:
	case Backend::Metal:
		if (selection.deviceIndex < 0)
			return false;
		const VulkanInteropPlan plan = QueryVulkanInterop(m_physicalDevice);
		return plan.backend == selection.backend && detail::HasTransferExport(plan);
	}
	return false;
}

std::shared_ptr<ExternalBuffer> ExternalBufferPool::Acquire(
	std::string_view key, std::uint64_t byteSize,
	const BackendSelection& selection, const char* debugName)
{
	if (key.empty())
		throw std::invalid_argument("External buffer pool key must not be empty");
	if (!byteSize)
		throw std::invalid_argument("External buffer pool requires a nonzero byte size");
	ValidateBackendSelection(selection);
	if (selection.backend != Backend::CPU && !Supports(selection))
		throw std::runtime_error(
			"Vulkan external-memory export is unavailable for the selected accelerator backend");

	const std::string keyString(key);
	const auto entry = m_entries.find(keyString);
	if (entry != m_entries.end() && entry->second->ByteSize() == byteSize &&
	    entry->second->Selection() == selection)
		return entry->second;

	if (m_nextGeneration == std::numeric_limits<std::uint64_t>::max())
		throw std::overflow_error("External buffer pool generation counter exhausted");
	const std::uint64_t generation = m_nextGeneration + 1;
	auto buffer = std::make_shared<ExternalBuffer>(m_device, m_physicalDevice, selection,
		byteSize, generation, debugName);
	if (entry != m_entries.end())
	{
		m_retired.push_back(entry->second);
		entry->second = buffer;
	}
	else
	{
		m_entries.emplace(keyString, buffer);
	}
	m_nextGeneration = generation;
	return buffer;
}

void ExternalBufferPool::Clear()
{
	m_entries.clear();
	m_retired.clear();
}

}  // namespace neurus::bridge
