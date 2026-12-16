#include "platforms/NativeHandle.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <climits>
#include <stdexcept>

namespace neurus::bridge::platform
{

NativeHandleKind CurrentNativeHandleKind() noexcept
{
	return NativeHandleKind::PosixFd;
}

PreparedCudaHandle PrepareCudaImportHandle(std::uint64_t nativeHandle)
{
	if (!nativeHandle || nativeHandle > static_cast<std::uint64_t>(INT_MAX))
		throw std::invalid_argument("Invalid CUDA external-memory handle");
	const int fd = ::dup(static_cast<int>(nativeHandle));
	if (fd < 0)
		throw std::runtime_error("CUDA external-memory import requires a valid file descriptor");
	return {static_cast<std::uint64_t>(fd), true};
}

void ClosePreparedImportHandle(std::uint64_t preparedHandle) noexcept
{
	if (!preparedHandle || preparedHandle > static_cast<std::uint64_t>(INT_MAX))
		return;
	const int fd = static_cast<int>(preparedHandle);
	if (fcntl(fd, F_GETFD) != -1)
		::close(fd);
}

void CloseNativeHandle(std::uint64_t nativeHandle) noexcept
{
	if (!nativeHandle)
		return;
	const int fd = static_cast<int>(nativeHandle);
	if (fd >= 0)
		::close(fd);
}

}  // namespace neurus::bridge::platform
