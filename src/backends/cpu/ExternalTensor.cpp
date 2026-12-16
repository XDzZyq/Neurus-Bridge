#include "backends/cpu/CPUBackend.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace neurus::bridge::backends::cpu
{

ExternalTensor ImportExternalMemory(std::uintptr_t pointer, std::size_t allocationSize,
	TensorSpec spec)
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
	return ExternalTensor(reinterpret_cast<void*>(pointer), kDLCPU, kDeviceIndex,
		std::move(spec), "cpu");
}

}  // namespace neurus::bridge::backends::cpu

namespace neurus::bridge
{

ExternalTensor ExternalTensor::FromHostPointer(std::uintptr_t pointer,
	std::size_t allocationSize, TensorSpec spec)
{
	return backends::cpu::ImportExternalMemory(pointer, allocationSize, std::move(spec));
}

}  // namespace neurus::bridge
