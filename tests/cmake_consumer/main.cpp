#include <neurus_bridge/Backend.hpp>
#include <neurus_bridge/ExternalTensor.hpp>
#include <neurus_bridge/NeurusBridge.hpp>
#ifdef NEURUS_BRIDGE_CONSUMER_CUDA
#include <neurus_bridge/Cuda.hpp>
#endif

#include <array>
#include <cstdint>
#include <optional>

int main()
{
	using namespace neurus::bridge;
	NeurusBridge bridge;
	const auto buffer = bridge.Allocate({{2, 3}, DType::Float32});
	DeviceUuid uuid{};
	const auto selection = ResolveBackend(BackendPreference::Cpu, uuid, std::nullopt);
	const auto selected = SelectBackend(BackendPreference::Cpu, uuid);
	if (buffer.ByteSize() != 24 || !selection || selection->backend != Backend::Cpu ||
		selection->deviceIndex != -1 || !selected || selected->backend != Backend::Cpu)
		return 1;
	std::array<float, 6> host{};
	auto tensor = ExternalTensor::FromHostPointer(
		reinterpret_cast<std::uintptr_t>(host.data()), sizeof(host),
		{{2, 3}, DType::Float32});
	if (tensor.Data() != host.data() || tensor.ByteSize() != 24)
		return 1;
#ifdef NEURUS_BRIDGE_CONSUMER_CUDA
	(void)FindCudaBackend(uuid);
#endif
	return 0;
}
