#include "neurus_bridge/Backend.hpp"

#include "backends/cpu/CPUBackend.hpp"
#include "backends/cuda/CUDAProbe.hpp"

#include <stdexcept>
#include <string>

namespace neurus::bridge
{

BackendPreference ParseBackendPreference(std::string_view value)
{
	if (value == "auto" || value.empty())
		return BackendPreference::Automatic;
	if (value == "cpu")
		return BackendPreference::CPU;
	if (value == "cuda")
		return BackendPreference::CUDA;
	throw std::invalid_argument("Unknown neural backend preference: " + std::string(value));
}

std::string_view BackendPreferenceName(BackendPreference preference)
{
	switch (preference)
	{
	case BackendPreference::Automatic: return "auto";
	case BackendPreference::CPU: return "cpu";
	case BackendPreference::CUDA: return "cuda";
	}
	throw std::invalid_argument("Unknown neural backend preference");
}

Backend ParseBackend(std::string_view value)
{
	if (value == "cpu")
		return Backend::CPU;
	if (value == "cuda")
		return Backend::CUDA;
	throw std::invalid_argument("Unknown neural backend: " + std::string(value));
}

std::string_view BackendName(Backend backend)
{
	switch (backend)
	{
	case Backend::CPU: return "cpu";
	case Backend::CUDA: return "cuda";
	}
	throw std::invalid_argument("Unknown neural backend");
}

std::optional<BackendSelection> ResolveBackend(BackendPreference preference,
	const DeviceUUID& deviceUUID,
	const std::optional<BackendSelection>& cudaSelection)
{
	switch (preference)
	{
	case BackendPreference::CPU:
		return BackendSelection{backends::cpu::kBackend,
			backends::cpu::FindDeviceIndex(deviceUUID).value_or(backends::cpu::kDeviceIndex),
			deviceUUID};
	case BackendPreference::Automatic:
		if (cudaSelection)
			return cudaSelection;
		return BackendSelection{backends::cpu::kBackend,
			backends::cpu::FindDeviceIndex(deviceUUID).value_or(backends::cpu::kDeviceIndex),
			deviceUUID};
	case BackendPreference::CUDA:
		return cudaSelection;
	}
	throw std::invalid_argument("Unknown neural backend preference");
}

std::optional<BackendSelection> SelectBackend(BackendPreference preference,
	const DeviceUUID& deviceUUID)
{
	std::optional<BackendSelection> cudaSelection;
	if (preference != BackendPreference::CPU)
	{
		if (const auto deviceIndex = backends::cuda::FindDeviceIndex(deviceUUID))
		{
			cudaSelection = BackendSelection{Backend::CUDA, *deviceIndex, deviceUUID};
		}
	}
	return ResolveBackend(preference, deviceUUID, cudaSelection);
}

}  // namespace neurus::bridge
