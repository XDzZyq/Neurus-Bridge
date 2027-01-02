#pragma once

#include <array>
#include <cstdint>
#include <optional>

namespace neurus::bridge::backends::metal
{

/// Match a big-endian Vulkan LUID to a Metal registry ID; return its Metal device index.
std::optional<int> FindDeviceIndex(const std::array<std::uint8_t, 8>& luid);

}  // namespace neurus::bridge::backends::metal
