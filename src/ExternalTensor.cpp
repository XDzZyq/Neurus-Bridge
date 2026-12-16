#include "neurus_bridge/ExternalTensor.hpp"

#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace neurus::bridge
{

struct ExternalTensor::Storage
{
	Storage(void* pointer, int deviceType, int deviceId, TensorSpec description,
		std::string backendName, std::shared_ptr<void> storageLease)
		: spec(std::move(description))
		, deviceType(deviceType)
		, device(deviceId)
		, backend(std::move(backendName))
		, lease(std::move(storageLease))
		, data(pointer)
	{
		if (!data)
			throw std::invalid_argument("External tensor requires a nonzero data pointer");
		if (device < 0)
			throw std::invalid_argument("External tensor device index must be nonnegative");
		if (backend.empty())
			throw std::invalid_argument("External tensor backend name must not be empty");
		if (deviceType == kDLCPU && device != 0)
			throw std::invalid_argument("CPU external tensor device index must be 0");
		spec.Strides();
	}

	TensorSpec spec;
	int deviceType;
	int device;
	std::string backend;
	std::shared_ptr<void> lease;
	void* data;
};

namespace
{

template<class Managed>
struct Export
{
	Export(ExternalTensor tensor, int deviceType)
		: lease(std::move(tensor))
		, shape(lease.Spec().shape)
		, strides(lease.Spec().Strides())
	{
		managed.manager_ctx = this;
		managed.deleter = [](Managed* value) { delete static_cast<Export*>(value->manager_ctx); };
		managed.dl_tensor = {lease.Data(), {static_cast<DLDeviceType>(deviceType), lease.Device()},
			static_cast<int32_t>(shape.size()), ToDLPack(lease.Spec().dtype),
			shape.data(), strides.data(), 0};
	}

	ExternalTensor lease;
	std::vector<int64_t> shape;
	std::vector<int64_t> strides;
	Managed managed{};
};

}  // namespace

ExternalTensor::ExternalTensor(void* data, int dlDeviceType, int device, TensorSpec spec,
	std::string backend, std::shared_ptr<void> lease)
	: m_storage(std::make_shared<Storage>(data, dlDeviceType, device, std::move(spec),
		std::move(backend), std::move(lease)))
{
}

const TensorSpec& ExternalTensor::Spec() const { return m_storage->spec; }
std::size_t ExternalTensor::ByteSize() const { return m_storage->spec.ByteSize(); }
int ExternalTensor::Device() const { return m_storage->device; }
const std::string& ExternalTensor::Backend() const { return m_storage->backend; }
void* ExternalTensor::Data() const { return m_storage->data; }

DLManagedTensor* ExternalTensor::ExportDLPack() const
{
	return &(new Export<DLManagedTensor>(*this, m_storage->deviceType))->managed;
}

DLManagedTensorVersioned* ExternalTensor::ExportDLPackVersioned() const
{
	auto* result = new Export<DLManagedTensorVersioned>(*this, m_storage->deviceType);
	result->managed.version = {1, 0};
	result->managed.flags = 0;
	return &result->managed;
}

ExternalTensor ExternalTensor::FromHostPointer(std::uintptr_t pointer,
	std::size_t allocationSize, TensorSpec spec)
{
	if (!pointer)
		throw std::invalid_argument("Host external-memory tensor requires a nonzero pointer");
	if (!allocationSize)
		throw std::invalid_argument("Host external-memory tensor requires a nonzero allocation size");
	const std::size_t required = spec.ByteSize();
	if (allocationSize < required)
		throw std::invalid_argument("Host external-memory allocation is smaller than the tensor");
	if (pointer > std::numeric_limits<std::uintptr_t>::max() - allocationSize)
		throw std::overflow_error("Host external-memory range overflows the address space");
	return ExternalTensor(reinterpret_cast<void*>(pointer), kDLCPU, 0, std::move(spec), "cpu");
}

}  // namespace neurus::bridge
