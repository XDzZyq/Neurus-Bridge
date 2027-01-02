#pragma once

#include "neurus_bridge/Backend.hpp"
#include "neurus_bridge/ExternalMemory.hpp"
#include "neurus_bridge/ExternalTensor.hpp"
#include "neurus_bridge/TensorSpec.hpp"

namespace neurus::bridge
{

/// @brief Imports one Bridge- or host-owned external-memory view for @p selection.
/// @throws std::invalid_argument for an invalid selection, backend/kind mismatch or invalid view/spec.
/// @throws std::runtime_error when the selected accelerator backend is unavailable.
ExternalTensor ImportExternalMemory(const BackendSelection& selection,
	const ExternalMemoryView& view, TensorSpec spec);

/// @brief Waits for queued accelerator work for @p selection; no-op on CPU.
/// @throws std::invalid_argument for an invalid backend selection.
/// @throws std::runtime_error when the selected backend is unavailable or Metal synchronization is requested.
void Synchronize(const BackendSelection& selection);

}  // namespace neurus::bridge
