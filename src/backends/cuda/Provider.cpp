#include "backends/BackendProvider.hpp"
#include "neurus_bridge/CUDA.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace neurus::bridge::backends::cuda
{
namespace
{
	class CUDAProvider final : public BackendProvider
	{
	public:
		Backend Kind() const noexcept override { return Backend::CUDA; }
		std::string_view Name() const noexcept override { return "cuda"; }
		int ExternalMemoryPriority() const noexcept override { return 1; }
		std::optional<BackendSelection> FindDevice(const VulkanDeviceIdentity& identity) const override
		{
			return FindCUDABackend(identity.uuid);
		}
		ExternalTensor Import(const ExternalMemoryView& view, TensorSpec spec, int device) const override
		{
			if (view.kind != ExternalMemoryKind::OpaqueHandle)
				throw std::invalid_argument("CUDA external-memory import requires kind='opaque'");
			if (view.offset != 0)
				throw std::invalid_argument("CUDA external-memory import requires zero offset");
			return ImportCUDAExternalMemory(static_cast<std::uintptr_t>(view.nativeHandle),
				static_cast<std::size_t>(view.allocationSize), std::move(spec), device);
		}
		void Synchronize(int device) const override { SynchronizeCUDADevice(device); }
	};

	const CUDAProvider provider;
	const bool registered = RegisterBackendProvider(provider);
}
}  // namespace neurus::bridge::backends::cuda
