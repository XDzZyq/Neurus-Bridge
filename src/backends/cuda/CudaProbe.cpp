#include "backends/cuda/CudaProbe.hpp"

#include "platforms/DynamicLibrary.hpp"

#include <cstring>
#include <optional>

namespace neurus::bridge::backends::cuda
{

namespace
{

using CuResult = int;
using CuDevice = int;

struct CuUuid
{
	unsigned char bytes[16]{};
};

constexpr CuResult kCudaSuccess = 0;

using CuInitFn = CuResult (*)(unsigned int);
using CuDeviceGetCountFn = CuResult (*)(int*);
using CuDeviceGetFn = CuResult (*)(CuDevice*, int);
using CuDeviceGetUuidFn = CuResult (*)(CuUuid*, CuDevice);

template<class Function>
Function Resolve(const platform::DynamicLibrary& library, const char* name)
{
	return reinterpret_cast<Function>(library.Symbol(name));
}

}  // namespace

std::optional<int> FindDeviceIndex(const DeviceUuid& deviceUuid)
{
	const char* libraryName = platform::CudaDriverLibraryName();
	if (!libraryName)
		return std::nullopt;
	const auto library = platform::DynamicLibrary::Open(libraryName);
	if (!library)
		return std::nullopt;
	const auto init = Resolve<CuInitFn>(library, "cuInit");
	const auto deviceCount = Resolve<CuDeviceGetCountFn>(library, "cuDeviceGetCount");
	const auto deviceGet = Resolve<CuDeviceGetFn>(library, "cuDeviceGet");
	auto deviceGetUuid = Resolve<CuDeviceGetUuidFn>(library, "cuDeviceGetUuid_v2");
	if (!deviceGetUuid)
		deviceGetUuid = Resolve<CuDeviceGetUuidFn>(library, "cuDeviceGetUuid");
	if (!init || !deviceCount || !deviceGet || !deviceGetUuid)
		return std::nullopt;
	if (init(0) != kCudaSuccess)
		return std::nullopt;

	int count = 0;
	if (deviceCount(&count) != kCudaSuccess || count <= 0)
		return std::nullopt;

	for (int index = 0; index < count; ++index)
	{
		CuDevice device = 0;
		if (deviceGet(&device, index) != kCudaSuccess)
			continue;
		CuUuid uuid{};
		if (deviceGetUuid(&uuid, device) != kCudaSuccess)
			continue;
		if (std::memcmp(uuid.bytes, deviceUuid.data(), deviceUuid.size()) == 0)
			return index;
	}
	return std::nullopt;
}

}  // namespace neurus::bridge::backends::cuda
