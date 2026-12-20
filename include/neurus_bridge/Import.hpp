#pragma once

#include "neurus_bridge/Backend.hpp"
#include "neurus_bridge/CUDA.hpp"
#include "neurus_bridge/ExternalMemory.hpp"
#include "neurus_bridge/ExternalTensor.hpp"
#include "neurus_bridge/TensorSpec.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace neurus::bridge
{

/// @brief Imports one Bridge- or host-owned external-memory view for @p selection.
/// @throws std::invalid_argument for an invalid backend selection, backend/kind mismatch
///         or invalid view/spec
/// @throws std::runtime_error when a selected CUDA backend is unavailable
inline ExternalTensor ImportExternalMemory(const BackendSelection& selection,
	const ExternalMemoryView& view, TensorSpec spec)
{
	ValidateBackendSelection(selection);
	switch (selection.backend)
	{
	case Backend::CPU:
		if (view.kind != ExternalMemoryKind::HostPointer)
			throw std::invalid_argument("CPU external-memory import requires kind='host'");
		return ExternalTensor::FromHostPointer(static_cast<std::uintptr_t>(view.nativeHandle),
			static_cast<std::size_t>(view.allocationSize), std::move(spec));
	case Backend::CUDA:
		if (view.kind != ExternalMemoryKind::OpaqueHandle)
			throw std::invalid_argument("CUDA external-memory import requires kind='opaque'");
#ifdef NEURUS_BRIDGE_WITH_CUDA
		return ImportCUDAExternalMemory(static_cast<std::uintptr_t>(view.nativeHandle),
			static_cast<std::size_t>(view.allocationSize), std::move(spec), selection.deviceIndex);
#else
		throw std::runtime_error("CUDA backend is not available in this build");
#endif
	}
	throw std::runtime_error("Unknown external-memory backend");
}

/// @brief Waits for queued accelerator work for @p selection; no-op on CPU.
/// @throws std::invalid_argument for an invalid backend selection
/// @throws std::runtime_error when a selected CUDA backend is unavailable
inline void Synchronize(const BackendSelection& selection)
{
	ValidateBackendSelection(selection);
	switch (selection.backend)
	{
	case Backend::CPU:
		return;
	case Backend::CUDA:
#ifdef NEURUS_BRIDGE_WITH_CUDA
		SynchronizeCUDADevice(selection.deviceIndex);
		return;
#else
		throw std::runtime_error("CUDA backend is not available in this build");
#endif
	}
	throw std::runtime_error("Unknown external-memory backend");
}

}  // namespace neurus::bridge
