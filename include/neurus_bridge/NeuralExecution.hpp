#pragma once

#include "neurus_bridge/Backend.hpp"
#include "neurus_bridge/ExternalMemory.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace neurus::bridge
{

/// Backend-neutral execution boundary between a Vulkan renderer and a Python
/// neural pass. The host owns Python and Vulkan submissions; Neurus-Bridge
/// selects the accelerator backend and transfers external-memory buffers.
class NeuralExecution
{
public:
	virtual ~NeuralExecution() = default;

	virtual std::vector<std::uint8_t> RunNeuralImage(
		const std::string& source, std::span<const std::uint8_t> rgba16f,
		std::uint32_t width, std::uint32_t height) = 0;

	/// Whether @p preference can share external memory with the Vulkan device
	/// identified by @p deviceUuid.
	virtual bool SupportsBackend(BackendPreference preference,
		const std::array<std::uint8_t, 16>& deviceUuid) = 0;

	/// Execute @p source using external input/output buffers selected by the
	/// backend requested through @p preference.
	virtual void RunNeuralImageExternal(
		const std::string& source, const ExternalMemoryView& input,
		const ExternalMemoryView& output, std::uint32_t width, std::uint32_t height,
		BackendPreference preference, const std::array<std::uint8_t, 16>& deviceUuid) = 0;
};

}  // namespace neurus::bridge
