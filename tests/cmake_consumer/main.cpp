#include <neurus_bridge/Backend.hpp>
#include <neurus_bridge/ExternalTensor.hpp>
#include <neurus_bridge/NeurusBridge.hpp>
#ifdef NEURUS_BRIDGE_CONSUMER_CUDA
#include <neurus_bridge/CUDA.hpp>
#endif
#ifdef NEURUS_BRIDGE_CONSUMER_VULKAN
#include <neurus_bridge/ExternalBuffer.hpp>
#include <neurus_bridge/ExternalBufferPool.hpp>
#endif
#ifdef NEURUS_BRIDGE_CONSUMER_METAL
#include <neurus_bridge/Metal.hpp>
#endif

#include <array>
#include <cstdint>
#include <optional>

int main()
{
	using namespace neurus::bridge;
	NeurusBridge bridge;
	const auto buffer = bridge.Allocate({{2, 3}, DType::Float32});
	DeviceUUID uuid{};
	const auto selection = ResolveBackend(BackendPreference::CPU, uuid, std::nullopt);
	const auto selected = SelectBackend(BackendPreference::CPU, uuid);
	if (buffer.ByteSize() != 24 || !selection || selection->backend != Backend::CPU ||
		selection->deviceIndex != 0 || !selected || selected->backend != Backend::CPU)
		return 1;
	const auto preference = TryParseBackendPreference("cpu");
	if (!preference || *preference != BackendPreference::CPU ||
		TryParseBackendPreference("unknown").has_value())
		return 1;
	const BackendSelection expectedCPU{Backend::CPU, 0, uuid};
	ValidateBackendSelection(expectedCPU);
	if (!selection || !(*selection == expectedCPU))
		return 1;
	std::array<float, 6> host{};
	auto tensor = ExternalTensor::FromHostPointer(
		reinterpret_cast<std::uintptr_t>(host.data()), sizeof(host),
		{{2, 3}, DType::Float32});
	if (tensor.Data() != host.data() || tensor.ByteSize() != 24)
		return 1;
#ifdef NEURUS_BRIDGE_CONSUMER_CUDA
	(void)FindCUDABackend(uuid);
#endif
#ifdef NEURUS_BRIDGE_CONSUMER_VULKAN
	ExternalImageCopyRegion region;
	if (region.image != VK_NULL_HANDLE || region.extent.width != 0 ||
		region.extent.height != 0 || region.format != VK_FORMAT_UNDEFINED ||
		region.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT)
		return 1;
	static_assert(sizeof(ExternalBufferPool) > 0);
#endif
#ifdef NEURUS_BRIDGE_CONSUMER_METAL
	static_assert(sizeof(VulkanDeviceIdentity) > 0);
	(void)FindMetalBackend(VulkanDeviceIdentity{});
#endif
	return 0;
}
