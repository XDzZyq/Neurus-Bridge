#pragma once

#include "neurus_bridge/TensorSpec.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace neurus::bridge {

/// CUDA view of a dedicated Vulkan allocation exported as an opaque Win32 handle.
/// The caller retains ownership of the OS handle for the import's lifetime.
class CudaBuffer
{
public:
	CudaBuffer(std::uintptr_t handle, std::size_t allocationSize, TensorSpec spec, int device);

	const TensorSpec& Spec() const;
	std::size_t ByteSize() const;
	int Device() const;
	void* Data() const;
	DLManagedTensor* ExportDLPack() const;
	DLManagedTensorVersioned* ExportDLPackVersioned() const;

private:
	struct Storage;
	std::shared_ptr<Storage> m_storage;
};

/// Match the Vulkan physical-device UUID to a CUDA device, or return -1.
int FindCudaDevice(const std::array<std::uint8_t, 16>& uuid);

} // namespace neurus::bridge
