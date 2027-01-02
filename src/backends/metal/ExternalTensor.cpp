#include "neurus_bridge/Metal.hpp"

#include "backends/metal/MetalProbe.hpp"
#include "platforms/Metal.hpp"

#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

namespace neurus::bridge
{

std::optional<BackendSelection> FindMetalBackend(const VulkanDeviceIdentity& identity)
{
	if (!identity.luidValid)
		return std::nullopt;
	const auto index = backends::metal::FindDeviceIndex(identity.luid);
	if (!index)
		return std::nullopt;
	return BackendSelection{Backend::Metal, *index, identity.uuid};
}

ExternalTensor ImportMetalExternalMemory(std::uintptr_t handle, std::size_t allocationSize,
	std::size_t offset, TensorSpec spec, int device)
{
	if (!handle || !allocationSize || device < 0)
		throw std::invalid_argument("Invalid Metal external-memory tensor");
	std::size_t required;
	try
	{
		required = spec.ByteSize();
	}
	catch (const std::overflow_error&)
	{
		throw std::invalid_argument("Metal external-memory tensor size overflows");
	}
	if (!required || offset > std::numeric_limits<std::size_t>::max() - required ||
		offset + required > allocationSize)
		throw std::invalid_argument("Metal external-memory range exceeds allocation");
	const auto info = platform::RetainMetalBuffer(static_cast<std::uint64_t>(handle));
	std::unique_ptr<void, void (*)(void*)> retained(reinterpret_cast<void*>(handle), [](void* pointer)
	{
		platform::ReleaseMetalBuffer(reinterpret_cast<std::uintptr_t>(pointer));
	});
	std::shared_ptr<void> lease(std::move(retained));
	const auto registryIDs = platform::ListMetalDeviceRegistryIDs();
	if (static_cast<std::size_t>(device) >= registryIDs.size() ||
		registryIDs[device] != info.deviceRegistryID)
		throw std::invalid_argument("Metal buffer device does not match selected device");
	if (offset + required > info.length)
		throw std::invalid_argument("Metal external-memory range exceeds buffer length");
	return ExternalTensor(reinterpret_cast<void*>(handle), kDLMetal, device, std::move(spec),
		"metal", std::move(lease), offset);
}

std::uint64_t MetalBufferLength(std::uint64_t handle)
{
	const auto info = platform::RetainMetalBuffer(handle);
	platform::ReleaseMetalBuffer(handle);
	return info.length;
}

void SynchronizeMetalDevice(int device)
{
	(void)device;
	throw std::runtime_error("Metal synchronization is owned by the MPS host; "
		"torch.mps.synchronize() must run before Vulkan access");
}

}  // namespace neurus::bridge
