#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace neurus::bridge
{

using DeviceUUID = std::array<std::uint8_t, 16>;

/// User preference for a direct Vulkan/accelerator memory backend.
enum class BackendPreference
{
	Automatic,
	CPU,
	CUDA,
	// Preserve value 2 as an unknown value for existing selection validation.
	Metal = 3,
};

/// Concrete execution/interop backend selected by Neurus-Bridge.
enum class Backend
{
	CPU,
	CUDA,
	// Preserve value 2 as an unknown value for existing selection validation.
	Metal = 3,
};

/// Resolved backend for a Vulkan device. CPU selections use deviceIndex = 0.
struct BackendSelection
{
	Backend backend = Backend::CPU;
	int deviceIndex = 0;
	DeviceUUID deviceUUID{};

	bool operator==(const BackendSelection&) const = default;
};

BackendPreference ParseBackendPreference(std::string_view value);

/// Non-throwing preference parser; empty string parses as Automatic like ParseBackendPreference().
std::optional<BackendPreference> TryParseBackendPreference(std::string_view value);

std::string_view BackendPreferenceName(BackendPreference preference);
Backend ParseBackend(std::string_view value);
std::string_view BackendName(Backend backend);

/// Validates backend and deviceIndex (CPU requires 0, CUDA and Metal require >=0, unknown rejects);
/// throws std::invalid_argument.
void ValidateBackendSelection(const BackendSelection& selection);

/// Pure backend resolution. CPU is always available; CUDA is available only
/// when @p cudaSelection describes a matching CUDA device.
std::optional<BackendSelection> ResolveBackend(BackendPreference preference,
	const DeviceUUID& deviceUUID,
	const std::optional<BackendSelection>& cudaSelection);

/// Stateless backend selection service. Probes the CUDA driver for a device
/// matching @p deviceUUID when the preference permits CUDA; returns nullopt
/// only when a forced CUDA preference is unavailable.
std::optional<BackendSelection> SelectBackend(BackendPreference preference,
	const DeviceUUID& deviceUUID);

}  // namespace neurus::bridge
