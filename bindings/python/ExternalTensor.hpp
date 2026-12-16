#pragma once

#include "neurus_bridge/TensorSpec.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace neurus::bridge {

/// Backend view of a dedicated Vulkan allocation exported by Neurus-Bridge.
/// The caller retains ownership of the native handle for the import's lifetime.
class ExternalTensor
{
public:
	ExternalTensor(std::uintptr_t handle, std::size_t allocationSize, TensorSpec spec, int device,
	               std::string backend = "cuda");

	const TensorSpec& Spec() const;
	std::size_t ByteSize() const;
	int Device() const;
	const std::string& Backend() const;
	void* Data() const;
	DLManagedTensor* ExportDLPack() const;
	DLManagedTensorVersioned* ExportDLPackVersioned() const;

private:
	struct Storage;
	std::shared_ptr<Storage> m_storage;
};

/// Match the Vulkan physical-device UUID to the available provider device.
int FindExternalDevice(const std::array<std::uint8_t, 16>& uuid);
void SynchronizeExternalDevice(int device);

} // namespace neurus::bridge
