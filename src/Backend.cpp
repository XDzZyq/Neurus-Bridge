#include "neurus_bridge/Backend.hpp"

#include "backends/cpu/CpuBackend.hpp"
#include "backends/cuda/CudaProbe.hpp"

#include <stdexcept>
#include <string>

namespace neurus::bridge
{

BackendPreference ParseBackendPreference(std::string_view value)
{
	if (value == "auto" || value.empty())
		return BackendPreference::Automatic;
	if (value == "cpu")
		return BackendPreference::Cpu;
	if (value == "cuda")
		return BackendPreference::Cuda;
	throw std::invalid_argument("Unknown neural backend preference: " + std::string(value));
}

std::string_view BackendPreferenceName(BackendPreference preference)
{
	switch (preference)
	{
	case BackendPreference::Automatic: return "auto";
	case BackendPreference::Cpu: return "cpu";
	case BackendPreference::Cuda: return "cuda";
	}
	throw std::invalid_argument("Unknown neural backend preference");
}

Backend ParseBackend(std::string_view value)
{
	if (value == "cpu")
		return Backend::Cpu;
	if (value == "cuda")
		return Backend::Cuda;
	throw std::invalid_argument("Unknown neural backend: " + std::string(value));
}

std::string_view BackendName(Backend backend)
{
	switch (backend)
	{
	case Backend::Cpu: return "cpu";
	case Backend::Cuda: return "cuda";
	}
	throw std::invalid_argument("Unknown neural backend");
}

std::optional<BackendSelection> ResolveBackend(BackendPreference preference,
	const DeviceUuid& deviceUuid,
	const std::optional<BackendSelection>& cudaSelection)
{
	switch (preference)
	{
	case BackendPreference::Cpu:
		return BackendSelection{backends::cpu::kBackend,
			backends::cpu::FindDeviceIndex(deviceUuid).value_or(backends::cpu::kDeviceIndex),
			deviceUuid};
	case BackendPreference::Automatic:
		if (cudaSelection)
			return cudaSelection;
		return BackendSelection{backends::cpu::kBackend,
			backends::cpu::FindDeviceIndex(deviceUuid).value_or(backends::cpu::kDeviceIndex),
			deviceUuid};
	case BackendPreference::Cuda:
		return cudaSelection;
	}
	throw std::invalid_argument("Unknown neural backend preference");
}

std::optional<BackendSelection> SelectBackend(BackendPreference preference,
	const DeviceUuid& deviceUuid)
{
	std::optional<BackendSelection> cudaSelection;
	if (preference != BackendPreference::Cpu)
	{
		if (const auto deviceIndex = backends::cuda::FindDeviceIndex(deviceUuid))
		{
			cudaSelection = BackendSelection{Backend::Cuda, *deviceIndex, deviceUuid};
		}
	}
	return ResolveBackend(preference, deviceUuid, cudaSelection);
}

}  // namespace neurus::bridge
