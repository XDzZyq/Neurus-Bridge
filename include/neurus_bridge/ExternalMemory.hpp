#pragma once

#include <cstdint>

namespace neurus::bridge
{

/// Storage kind of an external-memory allocation. OpaqueHandle is an
/// accelerator-exported OS handle (CUDA opaque fd or Win32 handle); HostPointer
/// is mapped host-visible memory passed as a raw address; MetalBuffer is a
/// borrowed native MTLBuffer pointer. Nonzero MetalBuffer handles must point to
/// live Objective-C MTLBuffer objects; protocol checks cannot safely validate
/// arbitrary integer addresses.
enum class ExternalMemoryKind
{
	OpaqueHandle,
	HostPointer,
	MetalBuffer,
};

/// Vulkan-free view of a Bridge- or host-owned external-memory allocation and
/// its handle.
struct ExternalMemoryView
{
	ExternalMemoryKind kind = ExternalMemoryKind::OpaqueHandle;
	std::uint64_t nativeHandle = 0;
	std::uint64_t allocationSize = 0;
	std::uint64_t offset = 0;
};

}  // namespace neurus::bridge
