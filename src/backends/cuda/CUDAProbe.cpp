#include "backends/cuda/CUDAProbe.hpp"

#include "platforms/DynamicLibrary.hpp"

#include <cstring>
#include <optional>

namespace neurus::bridge::backends::cuda
{

namespace
{

using CUResult = int;
using CUDevice = int;

struct CUUUID
{
	unsigned char bytes[16]{};
};

constexpr CUResult kCUDASuccess = 0;

using CUInitFn = CUResult (*)(unsigned int);
using CUDeviceGetCountFn = CUResult (*)(int*);
using CUDeviceGetFn = CUResult (*)(CUDevice*, int);
using CUDeviceGetUUIDFn = CUResult (*)(CUUUID*, CUDevice);

template<class Function>
Function Resolve(const platform::DynamicLibrary& library, const char* name)
{
	return reinterpret_cast<Function>(library.Symbol(name));
}

}  // namespace

std::optional<int> FindDeviceIndex(const DeviceUUID& deviceUUID)
{
	const char* libraryName = platform::CUDADriverLibraryName();
	if (!libraryName)
		return std::nullopt;
	const auto library = platform::DynamicLibrary::Open(libraryName);
	if (!library)
		return std::nullopt;
	const auto init = Resolve<CUInitFn>(library, "cuInit");
	const auto deviceCount = Resolve<CUDeviceGetCountFn>(library, "cuDeviceGetCount");
	const auto deviceGet = Resolve<CUDeviceGetFn>(library, "cuDeviceGet");
	auto deviceGetUUID = Resolve<CUDeviceGetUUIDFn>(library, "cuDeviceGetUuid_v2");
	if (!deviceGetUUID)
		deviceGetUUID = Resolve<CUDeviceGetUUIDFn>(library, "cuDeviceGetUuid");
	if (!init || !deviceCount || !deviceGet || !deviceGetUUID)
		return std::nullopt;
	if (init(0) != kCUDASuccess)
		return std::nullopt;

	int count = 0;
	if (deviceCount(&count) != kCUDASuccess || count <= 0)
		return std::nullopt;

	for (int index = 0; index < count; ++index)
	{
		CUDevice device = 0;
		if (deviceGet(&device, index) != kCUDASuccess)
			continue;
		CUUUID uuid{};
		if (deviceGetUUID(&uuid, device) != kCUDASuccess)
			continue;
		if (std::memcmp(uuid.bytes, deviceUUID.data(), deviceUUID.size()) == 0)
			return index;
	}
	return std::nullopt;
}

}  // namespace neurus::bridge::backends::cuda
