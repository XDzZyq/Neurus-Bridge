#include "platforms/NativeHandle.hpp"

#include <stdexcept>

namespace neurus::bridge::platform
{

NativeHandleKind CurrentNativeHandleKind() noexcept
{
	return NativeHandleKind::PosixFd;
}

PreparedCUDAHandle PrepareCUDAImportHandle(std::uint64_t)
{
	throw std::runtime_error("CUDA external-memory import is unavailable on this platform");
}

void ClosePreparedImportHandle(std::uint64_t) noexcept
{
}

void CloseNativeHandle(std::uint64_t) noexcept
{
}

}  // namespace neurus::bridge::platform
