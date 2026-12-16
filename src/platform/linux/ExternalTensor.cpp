#include "neurus_bridge/Cuda.hpp"

#include <cuda_runtime_api.h>

#include <fcntl.h>
#include <unistd.h>

#include <climits>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace neurus::bridge
{

namespace
{

void CheckCuda(cudaError_t result, const char* operation)
{
	if (result != cudaSuccess)
	{
		throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result) +
		                         " (CUDA " + std::to_string(static_cast<int>(result)) + ")");
	}
}

struct CudaImportLease
{
	CudaImportLease(int deviceId, cudaExternalMemory_t externalMemory, void* mappedData)
		: device(deviceId), external(externalMemory), data(mappedData)
	{
	}

	~CudaImportLease()
	{
		cudaSetDevice(device);
		if (data)
			cudaFree(data);
		if (external)
			cudaDestroyExternalMemory(external);
	}

	CudaImportLease(const CudaImportLease&) = delete;
	CudaImportLease& operator=(const CudaImportLease&) = delete;

	int device;
	cudaExternalMemory_t external;
	void* data;
};

}  // namespace

ExternalTensor ImportCudaExternalMemory(std::uintptr_t handle, std::size_t allocationSize,
	TensorSpec spec, int device)
{
	if (!handle || handle > static_cast<std::uintptr_t>(INT_MAX) || !allocationSize ||
	    device < 0)
		throw std::invalid_argument("Invalid CUDA external-memory tensor");
	const std::size_t required = spec.ByteSize();
	if (!required || required > allocationSize)
		throw std::invalid_argument("Invalid CUDA external-memory tensor");
	CheckCuda(cudaSetDevice(device), "cudaSetDevice");
	const int fd = ::dup(static_cast<int>(handle));
	if (fd < 0)
		throw std::runtime_error("CUDA external-memory import requires a valid file descriptor");
	cudaExternalMemoryHandleDesc import{};
	import.type = cudaExternalMemoryHandleTypeOpaqueFd;
	import.handle.fd = fd;
	import.size = allocationSize;
	import.flags = cudaExternalMemoryDedicated;
	cudaExternalMemory_t external = nullptr;
	try
	{
		CheckCuda(cudaImportExternalMemory(&external, &import), "cudaImportExternalMemory");
	}
	catch (...)
	{
		if (fcntl(fd, F_GETFD) != -1)
			::close(fd);
		throw;
	}
	void* data = nullptr;
	cudaExternalMemoryBufferDesc mapping{};
	mapping.offset = 0;
	mapping.size = allocationSize;
	try
	{
		CheckCuda(cudaExternalMemoryGetMappedBuffer(&data, external, &mapping),
		          "cudaExternalMemoryGetMappedBuffer");
	}
	catch (...)
	{
		cudaDestroyExternalMemory(external);
		throw;
	}
	auto lease = std::make_shared<CudaImportLease>(device, external, data);
	return ExternalTensor(data, kDLCUDA, device, std::move(spec), "cuda", std::move(lease));
}

std::optional<BackendSelection> FindCudaBackend(const DeviceUuid& deviceUuid)
{
	int count = 0;
	if (cudaGetDeviceCount(&count) != cudaSuccess)
		return std::nullopt;
	for (int device = 0; device < count; ++device)
	{
		cudaDeviceProp properties{};
		if (cudaGetDeviceProperties(&properties, device) == cudaSuccess &&
		    std::memcmp(properties.uuid.bytes, deviceUuid.data(), deviceUuid.size()) == 0)
			return BackendSelection{Backend::Cuda, device, deviceUuid};
	}
	return std::nullopt;
}

void SynchronizeCudaDevice(int device)
{
	if (device < 0)
		throw std::invalid_argument("CUDA device index must be nonnegative");
	CheckCuda(cudaSetDevice(device), "cudaSetDevice");
	CheckCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}

}  // namespace neurus::bridge
