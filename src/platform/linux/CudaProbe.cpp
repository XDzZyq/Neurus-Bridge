#include "platform/CudaProbe.hpp"

#include <dlfcn.h>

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
	void* handle = nullptr;
	CuInitFn init = nullptr;
	CuDeviceGetCountFn deviceCount = nullptr;
	CuDeviceGetFn deviceGet = nullptr;
	CuDeviceGetUuidFn deviceGetUuid = nullptr;

	~DriverLibrary()
	{
		if (handle)
			dlclose(handle);
	}

	DriverLibrary() = default;
	DriverLibrary(const DriverLibrary&) = delete;
	DriverLibrary& operator=(const DriverLibrary&) = delete;

	bool Load()
	{
		handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
		if (!handle)
			return false;
		init = reinterpret_cast<CuInitFn>(dlsym(handle, "cuInit"));
		deviceCount = reinterpret_cast<CuDeviceGetCountFn>(dlsym(handle, "cuDeviceGetCount"));
		deviceGet = reinterpret_cast<CuDeviceGetFn>(dlsym(handle, "cuDeviceGet"));
		deviceGetUuid = reinterpret_cast<CuDeviceGetUuidFn>(dlsym(handle, "cuDeviceGetUuid_v2"));
		if (!deviceGetUuid)
			deviceGetUuid = reinterpret_cast<CuDeviceGetUuidFn>(dlsym(handle, "cuDeviceGetUuid"));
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
