#pragma once

#include "neurus_bridge/Backend.hpp"
#include "neurus_bridge/ExternalTensor.hpp"

#include <cstddef>
#include <cstdint>

namespace neurus::bridge
{

std::optional<BackendSelection> FindMetalBackend(const VulkanDeviceIdentity& identity);
ExternalTensor ImportMetalExternalMemory(std::uintptr_t handle, std::size_t allocationSize,
	std::size_t offset, TensorSpec spec, int device);
std::uint64_t MetalBufferLength(std::uint64_t handle);
void SynchronizeMetalDevice(int device);

}  // namespace neurus::bridge
