#pragma once

#include "neurus_bridge/TensorSpec.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace neurus::bridge
{

/// Backend-neutral DLPack view of host-owned external memory. Exporting keeps
/// the optional lease alive; the deleter releases only the wrapper and lease,
/// never the referenced allocation.
class ExternalTensor
{
public:
	ExternalTensor(void* data, int dlDeviceType, int device, TensorSpec spec,
		std::string backend, std::shared_ptr<void> lease = {}, std::uint64_t byteOffset = 0);
	const TensorSpec& Spec() const;
	std::size_t ByteSize() const;
	std::uint64_t ByteOffset() const;
	int Device() const;
	const std::string& Backend() const;
	void* Data() const;
	DLManagedTensor* ExportDLPack() const;
	DLManagedTensorVersioned* ExportDLPackVersioned() const;
	static ExternalTensor FromHostPointer(std::uintptr_t pointer, std::size_t allocationSize,
		TensorSpec spec);

private:
	struct Storage;
	std::shared_ptr<Storage> m_storage;
};

}  // namespace neurus::bridge
