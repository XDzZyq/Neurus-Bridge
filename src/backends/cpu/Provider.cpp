#include "backends/BackendProvider.hpp"
#include "backends/cpu/CPUBackend.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace neurus::bridge::backends::cpu
{
namespace
{
	class CPUProvider final : public BackendProvider
	{
	public:
		Backend Kind() const noexcept override { return Backend::CPU; }
		std::string_view Name() const noexcept override { return "cpu"; }
		int ExternalMemoryPriority() const noexcept override { return 0; }
		std::optional<BackendSelection> FindDevice(const VulkanDeviceIdentity& identity) const override
		{
			return BackendSelection{Backend::CPU, 0, identity.uuid};
		}
		ExternalTensor Import(const ExternalMemoryView& view, TensorSpec spec, int) const override
		{
			if (view.kind != ExternalMemoryKind::HostPointer)
				throw std::invalid_argument("CPU external-memory import requires kind='host'");
			if (view.offset != 0)
				throw std::invalid_argument("CPU external-memory import requires zero offset");
			return cpu::ImportExternalMemory(static_cast<std::uintptr_t>(view.nativeHandle),
				static_cast<std::size_t>(view.allocationSize), std::move(spec));
		}
		void Synchronize(int) const override {}
	};

}

void EnsureCPUProvider()
{
	static const CPUProvider provider;
	static const bool registered = RegisterBackendProvider(provider);
	(void)registered;
}
}  // namespace neurus::bridge::backends::cpu
