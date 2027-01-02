#pragma once

#include <cstdint>
#include <vector>

namespace neurus::bridge::platform
{

struct MetalBufferInfo
{
	std::uint64_t length = 0;
	std::uint64_t deviceRegistryID = 0;
};

std::vector<std::uint64_t> ListMetalDeviceRegistryIDs();
MetalBufferInfo RetainMetalBuffer(std::uint64_t pointer);
void ReleaseMetalBuffer(std::uint64_t pointer) noexcept;

}  // namespace neurus::bridge::platform
