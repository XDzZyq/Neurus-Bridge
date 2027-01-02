#include "platforms/Metal.hpp"

#include <stdexcept>

namespace neurus::bridge::platform
{

std::vector<std::uint64_t> ListMetalDeviceRegistryIDs()
{
	return {};
}

MetalBufferInfo RetainMetalBuffer(std::uint64_t)
{
	throw std::runtime_error("Metal is unavailable on this platform");
}

void ReleaseMetalBuffer(std::uint64_t) noexcept
{
}

}  // namespace neurus::bridge::platform
