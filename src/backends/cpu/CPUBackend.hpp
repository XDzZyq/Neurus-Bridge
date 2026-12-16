#pragma once

#include "neurus_bridge/Backend.hpp"
#include "neurus_bridge/ExternalTensor.hpp"
#include "neurus_bridge/TensorSpec.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace neurus::bridge::backends::cpu
{

inline constexpr Backend kBackend = Backend::CPU;
inline constexpr int kDeviceIndex = 0;

/// CPU presents one synthetic device; the Vulkan UUID is irrelevant.
inline std::optional<int> FindDeviceIndex(const DeviceUUID&) noexcept
{
	return kDeviceIndex;
}

ExternalTensor ImportExternalMemory(std::uintptr_t pointer, std::size_t allocationSize,
	TensorSpec spec);

inline void Synchronize(int) noexcept
{
}

}  // namespace neurus::bridge::backends::cpu
