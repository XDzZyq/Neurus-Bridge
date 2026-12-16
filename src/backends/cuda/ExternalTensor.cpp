#include "neurus_bridge/CUDA.hpp"

#include "backends/cuda/CUDAProbe.hpp"
#include "platforms/NativeHandle.hpp"

#include <cuda_runtime_api.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace neurus::bridge
{

namespace
{

void CheckCUDA(cudaError_t result, const char* operation)
{
	if (result != cudaSuccess)
	{
		throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result) +
		                         " (CUDA " + std::to_string(static_cast<int>(result)) + ")");
	}
}

struct CUDAImportLease
{
	CUDAImportLease(int deviceId, cudaExternalMemory_t externalMemory, void* mappedData)
		: device(deviceId), external(externalMemory), data(mappedData)
	{
	}

	~CUDAImportLease()
	{
		cudaSetDevice(device);
		if (data)
			cudaFree(data);
		if (external)
			cudaDestroyExternalMemory(external);
	}

	CUDAImportLease(const CUDAImportLease&) = delete;
	CUDAImportLease& operator=(const CUDAImportLease&) = delete;

	int device;
	cudaExternalMemory_t external;
	void* data;
};

}  // namespace

ExternalTensor ImportCUDAExternalMemory(std::uintptr_t handle, std::size_t allocationSize,
	TensorSpec spec, int device)
{
	if (!handle || !allocationSize || device < 0)
		throw std::invalid_argument("Invalid CUDA external-memory tensor");
	const std::size_t required = spec.ByteSize();
	if (!required || required > allocationSize)
		throw std::invalid_argument("Invalid CUDA external-memory tensor");
	CheckCUDA(cudaSetDevice(device), "cudaSetDevice");
	const platform::PreparedCUDAHandle prepared =
		platform::PrepareCUDAImportHandle(static_cast<std::uint64_t>(handle));
	cudaExternalMemoryHandleDesc import{};
	switch (platform::CurrentNativeHandleKind())
	{
	case platform::NativeHandleKind::Win32Handle:
		import.type = cudaExternalMemoryHandleTypeOpaqueWin32;
		import.handle.win32.handle =
			reinterpret_cast<void*>(static_cast<std::uintptr_t>(prepared.value));
		break;
	case platform::NativeHandleKind::PosixFd:
		import.type = cudaExternalMemoryHandleTypeOpaqueFd;
		import.handle.fd = static_cast<int>(prepared.value);
		break;
	}
	import.size = allocationSize;
	import.flags = cudaExternalMemoryDedicated;
	cudaExternalMemory_t external = nullptr;
	try
	{
		CheckCUDA(cudaImportExternalMemory(&external, &import), "cudaImportExternalMemory");
	}
	catch (...)
	{
		if (prepared.owned)
			platform::ClosePreparedImportHandle(prepared.value);
		throw;
	}
	void* data = nullptr;
	cudaExternalMemoryBufferDesc mapping{};
	mapping.offset = 0;
	mapping.size = allocationSize;
	try
	{
		CheckCUDA(cudaExternalMemoryGetMappedBuffer(&data, external, &mapping),
		          "cudaExternalMemoryGetMappedBuffer");
	}
	catch (...)
	{
		cudaDestroyExternalMemory(external);
		throw;
	}
	auto lease = std::make_shared<CUDAImportLease>(device, external, data);
	return ExternalTensor(data, kDLCUDA, device, std::move(spec), "cuda", std::move(lease));
}

std::optional<BackendSelection> FindCUDABackend(const DeviceUUID& deviceUUID)
{
	const auto deviceIndex = backends::cuda::FindDeviceIndex(deviceUUID);
	if (!deviceIndex)
		return std::nullopt;
	return BackendSelection{Backend::CUDA, *deviceIndex, deviceUUID};
}

void SynchronizeCUDADevice(int device)
{
	if (device < 0)
		throw std::invalid_argument("CUDA device index must be nonnegative");
	CheckCUDA(cudaSetDevice(device), "cudaSetDevice");
	CheckCUDA(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}

}  // namespace neurus::bridge
