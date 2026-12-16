#pragma once

#include "neurus_bridge/Backend.hpp"

#include <optional>

namespace neurus::bridge::backends::cuda
{

/// Probe the CUDA driver for a device whose UUID matches @p deviceUuid.
/// Returns the CUDA device ordinal, or nullopt when the driver or device is absent.
std::optional<int> FindDeviceIndex(const DeviceUuid& deviceUuid);

}  // namespace neurus::bridge::backends::cuda
