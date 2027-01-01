#pragma once

#include <cstdint>

namespace neurus::bridge
{

/// Storage kind of an external-memory allocation. OpaqueHandle is an
/// accelerator-exported OS handle (CUDA opaque fd or Win32 handle); HostPointer
/// is mapped host-visible memory passed as a raw address.
enum class ExternalMemoryKind
{
	OpaqueHandle,
	HostPointer,
};

/// Vulkan-free view of a Bridge- or host-owned external-memory allocation and
/// its handle.
struct ExternalMemoryView
{
	ExternalMemoryKind kind = ExternalMemoryKind::OpaqueHandle;
	std::uint64_t nativeHandle = 0;
	std::uint64_t allocationSize = 0;
};

}  // namespace neurus::bridge
