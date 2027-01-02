#include "neurus_bridge/Backend.hpp"

#include "backends/cpu/CPUBackend.hpp"
#include "backends/cuda/CUDAProbe.hpp"
#include "backends/metal/MetalProbe.hpp"

#include <stdexcept>
#include <string>

namespace neurus::bridge
{

std::optional<BackendPreference> TryParseBackendPreference(std::string_view value)
{
	if (value == "auto" || value.empty())
		return BackendPreference::Automatic;
	if (value == "cpu")
		return BackendPreference::CPU;
	if (value == "cuda")
		return BackendPreference::CUDA;
	if (value == "metal")
		return BackendPreference::Metal;
	return std::nullopt;
}

BackendPreference ParseBackendPreference(std::string_view value)
{
	if (const auto preference = TryParseBackendPreference(value))
		return *preference;
	throw std::invalid_argument("Unknown neural backend preference: " + std::string(value));
}

std::string_view BackendPreferenceName(BackendPreference preference)
{
	switch (preference)
	{
	case BackendPreference::Automatic: return "auto";
	case BackendPreference::CPU: return "cpu";
	case BackendPreference::CUDA: return "cuda";
	case BackendPreference::Metal: return "metal";
	}
	throw std::invalid_argument("Unknown neural backend preference");
}

Backend ParseBackend(std::string_view value)
{
	if (value == "cpu")
		return Backend::CPU;
	if (value == "cuda")
		return Backend::CUDA;
	if (value == "metal")
		return Backend::Metal;
	throw std::invalid_argument("Unknown neural backend: " + std::string(value));
}

std::string_view BackendName(Backend backend)
{
	switch (backend)
	{
	case Backend::CPU: return "cpu";
	case Backend::CUDA: return "cuda";
	case Backend::Metal: return "metal";
	}
	throw std::invalid_argument("Unknown neural backend");
}

void ValidateBackendSelection(const BackendSelection& selection)
{
	switch (selection.backend)
	{
	case Backend::CPU:
		if (selection.deviceIndex != 0)
			throw std::invalid_argument("CPU backend selection requires device index 0");
		return;
	case Backend::CUDA:
		if (selection.deviceIndex < 0)
			throw std::invalid_argument("CUDA backend selection requires a nonnegative device index");
		return;
	case Backend::Metal:
		if (selection.deviceIndex < 0)
			throw std::invalid_argument("Metal backend selection requires a nonnegative device index");
		return;
	}
	throw std::invalid_argument("Unknown backend selection");
}

std::optional<BackendSelection> ResolveBackend(BackendPreference preference,
	const DeviceUUID& deviceUUID,
	const std::optional<BackendSelection>& cudaSelection,
	const std::optional<BackendSelection>& metalSelection)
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
		if (metalSelection)
			return metalSelection;
		return BackendSelection{backends::cpu::kBackend,
			backends::cpu::FindDeviceIndex(deviceUUID).value_or(backends::cpu::kDeviceIndex),
			deviceUUID};
	case BackendPreference::CUDA:
		return cudaSelection;
	case BackendPreference::Metal:
		return metalSelection;
	}
	throw std::invalid_argument("Unknown neural backend preference");
}

std::optional<BackendSelection> ResolveBackend(BackendPreference preference,
	const DeviceUUID& deviceUUID,
	const std::optional<BackendSelection>& cudaSelection)
{
	return ResolveBackend(preference, deviceUUID, cudaSelection, std::nullopt);
}

std::optional<BackendSelection> SelectBackend(BackendPreference preference,
	const VulkanDeviceIdentity& identity)
{
	std::optional<BackendSelection> cudaSelection;
	if (preference == BackendPreference::CUDA || preference == BackendPreference::Automatic)
	{
		if (const auto deviceIndex = backends::cuda::FindDeviceIndex(identity.uuid))
		{
			cudaSelection = BackendSelection{Backend::CUDA, *deviceIndex, identity.uuid};
		}
	}
	std::optional<BackendSelection> metalSelection;
	if (preference != BackendPreference::CPU && identity.luidValid)
	{
		if (const auto deviceIndex = backends::metal::FindDeviceIndex(identity.luid))
			metalSelection = BackendSelection{Backend::Metal, *deviceIndex, identity.uuid};
	}
	return ResolveBackend(preference, identity.uuid, cudaSelection, metalSelection);
}

std::optional<BackendSelection> SelectBackend(BackendPreference preference,
	const DeviceUUID& deviceUUID)
{
	return SelectBackend(preference, VulkanDeviceIdentity{deviceUUID, {}, false});
}

}  // namespace neurus::bridge
