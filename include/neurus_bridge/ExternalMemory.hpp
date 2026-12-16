#pragma once

#include <cstdint>

namespace neurus::bridge
{

/// Vulkan-free view of a host-owned external-memory allocation and its handle.
struct ExternalMemoryView
{
	std::uint64_t nativeHandle = 0;
	std::uint64_t allocationSize = 0;
};

}  // namespace neurus::bridge
