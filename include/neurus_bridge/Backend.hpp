#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace neurus::bridge
{

using DeviceUUID = std::array<std::uint8_t, 16>;

/// Vulkan physical device identity; the LUID is usable only when luidValid is true.
struct VulkanDeviceIdentity
{
	DeviceUUID uuid{};
	std::array<std::uint8_t, 8> luid{};
	bool luidValid = false;
};

/// User preference for a direct Vulkan/accelerator memory backend.
enum class BackendPreference
{
	Automatic,
	CPU,
	CUDA,
	Metal,
};

/// Concrete execution/interop backend selected by Neurus-Bridge.
enum class Backend
{
	CPU,
	CUDA,
	Metal,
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

/// Pure backend resolution. Automatic prefers CUDA, then Metal, then CPU.
std::optional<BackendSelection> ResolveBackend(BackendPreference preference,
	const DeviceUUID& deviceUUID,
	const std::optional<BackendSelection>& cudaSelection,
	const std::optional<BackendSelection>& metalSelection);

/// Compatibility overload without a Metal selection.
std::optional<BackendSelection> ResolveBackend(BackendPreference preference,
	const DeviceUUID& deviceUUID,
	const std::optional<BackendSelection>& cudaSelection);

/// Stateless backend selection using CUDA UUID and valid Metal LUID probes.
std::optional<BackendSelection> SelectBackend(BackendPreference preference,
	const VulkanDeviceIdentity& identity);

/// Compatibility overload using UUID alone (Metal identity unavailable).
std::optional<BackendSelection> SelectBackend(BackendPreference preference,
	const DeviceUUID& deviceUUID);

}  // namespace neurus::bridge
