#pragma once

#include "neurus_bridge/Backend.hpp"
#include "neurus_bridge/ExternalTensor.hpp"

#include <cstddef>
#include <cstdint>

namespace neurus::bridge
{

std::optional<BackendSelection> FindCudaBackend(const DeviceUuid& deviceUuid);
ExternalTensor ImportCudaExternalMemory(std::uintptr_t handle, std::size_t allocationSize,
	TensorSpec spec, int device);
void SynchronizeCudaDevice(int device);

}  // namespace neurus::bridge
