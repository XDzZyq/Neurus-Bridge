#include "platforms/NativeHandle.hpp"

#include <Windows.h>

#include <stdexcept>

namespace neurus::bridge::platform
{

NativeHandleKind CurrentNativeHandleKind() noexcept
{
	return NativeHandleKind::Win32Handle;
}

PreparedCUDAHandle PrepareCUDAImportHandle(std::uint64_t nativeHandle)
{
	if (!nativeHandle)
		throw std::invalid_argument("Invalid CUDA external-memory handle");
	return {nativeHandle, false};
}

void ClosePreparedImportHandle(std::uint64_t) noexcept
{
}

void CloseNativeHandle(std::uint64_t nativeHandle) noexcept
{
	if (!nativeHandle)
		return;
	const HANDLE native = reinterpret_cast<HANDLE>(nativeHandle);
	DWORD flags = 0;
	if (GetHandleInformation(native, &flags))
		CloseHandle(native);
}

}  // namespace neurus::bridge::platform
