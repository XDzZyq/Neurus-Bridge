#include "platform/CudaProbe.hpp"

#include <optional>

namespace neurus::bridge::platform
{

std::optional<int> FindCudaDeviceIndex(const DeviceUuid&)
{
	return std::nullopt;
}

}  // namespace neurus::bridge::platform
