#include "neurus_bridge/Backend.hpp"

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

}  // namespace neurus::bridge
