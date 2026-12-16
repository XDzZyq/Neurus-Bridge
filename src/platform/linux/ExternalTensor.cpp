#include "bindings/python/ExternalTensor.hpp"

#include <cuda_runtime_api.h>

#include <fcntl.h>
#include <unistd.h>

#include <climits>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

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

} // namespace

struct ExternalTensor::Storage
{
	Storage(std::uintptr_t handle, std::size_t bytes, TensorSpec description, int deviceId,
	        std::string backendName)
		: spec(std::move(description)), allocationSize(bytes), device(deviceId),
		  backend(std::move(backendName))
	{
		if (!handle || handle > static_cast<std::uintptr_t>(INT_MAX) || !allocationSize ||
		    !spec.ByteSize() || spec.ByteSize() > allocationSize || device < 0)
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
	}

	~Storage()
	{
		cudaSetDevice(device);
		if (data) cudaFree(data);
		if (external) cudaDestroyExternalMemory(external);
	}

	TensorSpec spec;
	std::size_t allocationSize;
	int device;
	std::string backend;
	cudaExternalMemory_t external = nullptr;
	void* data = nullptr;
};

namespace {

template<class Managed>
struct Export
{
	explicit Export(ExternalTensor buffer)
		: lease(std::move(buffer)), shape(lease.Spec().shape), strides(lease.Spec().Strides())
	{
		managed.manager_ctx = this;
		managed.deleter = [](Managed* value) { delete static_cast<Export*>(value->manager_ctx); };
		managed.dl_tensor = {
			lease.Data(), {kDLCUDA, lease.Device()},
			static_cast<int32_t>(shape.size()), ToDLPack(lease.Spec().dtype),
			shape.data(), strides.data(), 0};
	}

	ExternalTensor lease;
	std::vector<int64_t> shape;
	std::vector<int64_t> strides;
	Managed managed{};
};

} // namespace

ExternalTensor::ExternalTensor(std::uintptr_t handle, std::size_t allocationSize,
                               TensorSpec spec, int device, std::string backend)
	: m_storage(std::make_shared<Storage>(handle, allocationSize, std::move(spec), device,
	                                      std::move(backend)))
{
}

const TensorSpec& ExternalTensor::Spec() const { return m_storage->spec; }
std::size_t ExternalTensor::ByteSize() const { return m_storage->spec.ByteSize(); }
int ExternalTensor::Device() const { return m_storage->device; }
const std::string& ExternalTensor::Backend() const { return m_storage->backend; }
void* ExternalTensor::Data() const { return m_storage->data; }

DLManagedTensor* ExternalTensor::ExportDLPack() const
{
	return &(new Export<DLManagedTensor>(*this))->managed;
}

DLManagedTensorVersioned* ExternalTensor::ExportDLPackVersioned() const
{
	auto* result = new Export<DLManagedTensorVersioned>(*this);
	result->managed.version = {1, 0};
	return &result->managed;
}

int FindExternalDevice(const std::array<std::uint8_t, 16>& uuid)
{
	int count = 0;
	if (cudaGetDeviceCount(&count) != cudaSuccess) return -1;
	for (int device = 0; device < count; ++device)
	{
		cudaDeviceProp properties{};
		if (cudaGetDeviceProperties(&properties, device) == cudaSuccess &&
		    std::memcmp(properties.uuid.bytes, uuid.data(), uuid.size()) == 0)
			return device;
	}
	return -1;
}

void SynchronizeExternalDevice(int device)
{
	CheckCuda(cudaSetDevice(device), "cudaSetDevice");
	CheckCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}

} // namespace neurus::bridge
