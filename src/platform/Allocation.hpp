#pragma once

#include <cstddef>

namespace neurus::bridge::platform {

// CMake selects the matching implementation. All allocations are 256-byte aligned.
void* AllocateAligned(std::size_t bytes);
void FreeAligned(void* pointer) noexcept;

} // namespace neurus::bridge::platform
