#include "backends/BackendProvider.hpp"
#include "neurus_bridge/Metal.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace neurus::bridge::backends::metal
{
namespace
{
	class MetalProvider final : public BackendProvider
	{
	public:
		Backend Kind() const noexcept override { return Backend::Metal; }
		std::string_view Name() const noexcept override { return "metal"; }
		int ExternalMemoryPriority() const noexcept override { return 2; }
		std::optional<BackendSelection> FindDevice(const VulkanDeviceIdentity& identity) const override
		{
			return FindMetalBackend(identity);
		}
		ExternalTensor Import(const ExternalMemoryView& view, TensorSpec spec, int device) const override
		{
			if (view.kind != ExternalMemoryKind::MetalBuffer)
				throw std::invalid_argument("Metal external-memory import requires kind='metal'");
			return ImportMetalExternalMemory(static_cast<std::uintptr_t>(view.nativeHandle),
				static_cast<std::size_t>(view.allocationSize), static_cast<std::size_t>(view.offset),
				std::move(spec), device);
		}
		void Synchronize(int device) const override { SynchronizeMetalDevice(device); }
	};

	const MetalProvider provider;
	const bool registered = RegisterBackendProvider(provider);
}
}  // namespace neurus::bridge::backends::metal
