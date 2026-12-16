#include "platform/CudaProbe.hpp"

#include <windows.h>

#include <cstring>
#include <optional>

namespace neurus::bridge::platform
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

struct DriverLibrary
{
	HMODULE module = nullptr;
	CuInitFn init = nullptr;
	CuDeviceGetCountFn deviceCount = nullptr;
	CuDeviceGetFn deviceGet = nullptr;
	CuDeviceGetUuidFn deviceGetUuid = nullptr;

	~DriverLibrary()
	{
		if (module)
			FreeLibrary(module);
	}

	DriverLibrary() = default;
	DriverLibrary(const DriverLibrary&) = delete;
	DriverLibrary& operator=(const DriverLibrary&) = delete;

	template<class Function>
	static Function Symbol(HMODULE handle, const char* name)
	{
		return reinterpret_cast<Function>(GetProcAddress(handle, name));
	}

	bool Load()
	{
		module = LoadLibraryW(L"nvcuda.dll");
		if (!module)
			return false;
		init = Symbol<CuInitFn>(module, "cuInit");
		deviceCount = Symbol<CuDeviceGetCountFn>(module, "cuDeviceGetCount");
		deviceGet = Symbol<CuDeviceGetFn>(module, "cuDeviceGet");
		deviceGetUuid = Symbol<CuDeviceGetUuidFn>(module, "cuDeviceGetUuid_v2");
		if (!deviceGetUuid)
			deviceGetUuid = Symbol<CuDeviceGetUuidFn>(module, "cuDeviceGetUuid");
		return init && deviceCount && deviceGet && deviceGetUuid;
	}
};

}  // namespace

std::optional<int> FindCudaDeviceIndex(const DeviceUuid& deviceUuid)
{
	DriverLibrary driver;
	if (!driver.Load())
		return std::nullopt;
	if (driver.init(0) != kCudaSuccess)
		return std::nullopt;

	int count = 0;
	if (driver.deviceCount(&count) != kCudaSuccess || count <= 0)
		return std::nullopt;

	for (int index = 0; index < count; ++index)
	{
		CuDevice device = 0;
		if (driver.deviceGet(&device, index) != kCudaSuccess)
			continue;
		CuUuid uuid{};
		if (driver.deviceGetUuid(&uuid, device) != kCudaSuccess)
			continue;
		if (std::memcmp(uuid.bytes, deviceUuid.data(), deviceUuid.size()) == 0)
			return index;
	}
	return std::nullopt;
}

}  // namespace neurus::bridge::platform
