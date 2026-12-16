#pragma once

#include <string_view>

namespace neurus::bridge
{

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

BackendPreference ParseBackendPreference(std::string_view value);
std::string_view BackendPreferenceName(BackendPreference preference);
Backend ParseBackend(std::string_view value);
std::string_view BackendName(Backend backend);

}  // namespace neurus::bridge
