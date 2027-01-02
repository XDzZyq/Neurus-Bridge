#include "backends/metal/MetalProbe.hpp"

#include "platforms/Metal.hpp"

#include <cstdint>
#include <limits>

namespace neurus::bridge::backends::metal
{

std::optional<int> FindDeviceIndex(const std::array<std::uint8_t, 8>& luid)
{
	std::uint64_t registryID = 0;
	for (const auto byte : luid)
		registryID = (registryID << 8) | byte;

	const auto registryIDs = platform::ListMetalDeviceRegistryIDs();
	for (std::size_t index = 0; index < registryIDs.size() &&
		index <= static_cast<std::size_t>(std::numeric_limits<int>::max()); ++index)
	{
		if (registryIDs[index] == registryID)
			return static_cast<int>(index);
	}
	return std::nullopt;
}

}  // namespace neurus::bridge::backends::metal
