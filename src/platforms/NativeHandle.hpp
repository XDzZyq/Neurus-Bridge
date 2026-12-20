#pragma once

#include <cstdint>

namespace neurus::bridge::platform
{

enum class NativeHandleKind
{
	PosixFd,
	Win32Handle,
};

NativeHandleKind CurrentNativeHandleKind() noexcept;

struct PreparedCUDAHandle
{
	std::uint64_t value = 0;
	bool owned = false;
};

/// Prepare a host native handle for CUDA import. POSIX duplicates the fd
/// (CUDA consumes it); Win32 returns the original borrowed handle.
PreparedCUDAHandle PrepareCUDAImportHandle(std::uint64_t nativeHandle);

/// Close a prepared handle after a failed import when the platform owned it.
void ClosePreparedImportHandle(std::uint64_t preparedHandle) noexcept;

/// Close a host-owned native handle (Vulkan-exported handle/fd lifetime).
void CloseNativeHandle(std::uint64_t nativeHandle) noexcept;

}  // namespace neurus::bridge::platform
