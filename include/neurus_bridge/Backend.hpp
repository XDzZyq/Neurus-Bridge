#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace neurus::bridge
{

using DeviceUuid = std::array<std::uint8_t, 16>;

/// User preference for a direct Vulkan/accelerator memory backend.
enum class BackendPreference
{
	Automatic,
	Cpu,
	Cuda,
};

/// Concrete execution/interop backend selected by Neurus-Bridge.
enum class Backend
{
	Cpu,
	Cuda,
};

/// Resolved backend for a Vulkan device. CPU selections use deviceIndex = -1.
struct BackendSelection
{
	Backend backend = Backend::Cpu;
	int deviceIndex = -1;
	DeviceUuid deviceUuid{};
};

BackendPreference ParseBackendPreference(std::string_view value);
std::string_view BackendPreferenceName(BackendPreference preference);
Backend ParseBackend(std::string_view value);
std::string_view BackendName(Backend backend);

/// Pure backend resolution. CPU is always available; CUDA is available only
/// when @p cudaSelection describes a matching CUDA device.
std::optional<BackendSelection> ResolveBackend(BackendPreference preference,
	const DeviceUuid& deviceUuid,
	const std::optional<BackendSelection>& cudaSelection);

/// Stateless backend selection service. Probes the CUDA driver for a device
/// matching @p deviceUuid when the preference permits CUDA; returns nullopt
/// only when a forced CUDA preference is unavailable.
std::optional<BackendSelection> SelectBackend(BackendPreference preference,
	const DeviceUuid& deviceUuid);

}  // namespace neurus::bridge
