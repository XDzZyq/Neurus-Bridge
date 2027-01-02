#include "backends/BackendProvider.hpp"

#include <array>
#include <atomic>
#include <cstddef>

namespace neurus::bridge::backends
{
namespace cpu
{
	void EnsureCPUProvider();
}
namespace
{
	using Providers = std::array<std::atomic<const BackendProvider*>, 3>;

	Providers& Registry()
	{
		static Providers providers{};
		return providers;
	}

	std::size_t Index(Backend backend) noexcept
	{
		return static_cast<std::size_t>(backend);
	}
}

bool RegisterBackendProvider(const BackendProvider& provider)
{
	const auto index = Index(provider.Kind());
	if (index >= Registry().size())
		return false;
	const BackendProvider* empty = nullptr;
	return Registry()[index].compare_exchange_strong(empty, &provider);
}

const BackendProvider* FindBackendProvider(Backend backend) noexcept
{
	cpu::EnsureCPUProvider();
	const auto index = Index(backend);
	return index < Registry().size() ? Registry()[index].load() : nullptr;
}

std::string_view ExternalMemoryBackendName() noexcept
{
	cpu::EnsureCPUProvider();
	const BackendProvider* best = nullptr;
	for (const auto& entry : Registry())
	{
		const auto* provider = entry.load();
		if (provider && (!best || provider->ExternalMemoryPriority() > best->ExternalMemoryPriority()))
			best = provider;
	}
	return best ? best->Name() : std::string_view{};
}

}  // namespace neurus::bridge::backends
