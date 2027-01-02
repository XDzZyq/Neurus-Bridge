#pragma once

#include "neurus_bridge/Backend.hpp"
#include "neurus_bridge/CUDA.hpp"
#include "neurus_bridge/ExternalMemory.hpp"
#include "neurus_bridge/ExternalTensor.hpp"
#include "neurus_bridge/Metal.hpp"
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
/// @throws std::runtime_error when a selected CUDA or Metal backend is unavailable
inline ExternalTensor ImportExternalMemory(const BackendSelection& selection,
	const ExternalMemoryView& view, TensorSpec spec)
{
	ValidateBackendSelection(selection);
	switch (selection.backend)
	{
	case Backend::CPU:
		if (view.kind != ExternalMemoryKind::HostPointer)
			throw std::invalid_argument("CPU external-memory import requires kind='host'");
		if (view.offset != 0)
			throw std::invalid_argument("CPU external-memory import requires zero offset");
		return ExternalTensor::FromHostPointer(static_cast<std::uintptr_t>(view.nativeHandle),
			static_cast<std::size_t>(view.allocationSize), std::move(spec));
	case Backend::CUDA:
		if (view.kind != ExternalMemoryKind::OpaqueHandle)
			throw std::invalid_argument("CUDA external-memory import requires kind='opaque'");
		if (view.offset != 0)
			throw std::invalid_argument("CUDA external-memory import requires zero offset");
#ifdef NEURUS_BRIDGE_WITH_CUDA
		return ImportCUDAExternalMemory(static_cast<std::uintptr_t>(view.nativeHandle),
			static_cast<std::size_t>(view.allocationSize), std::move(spec), selection.deviceIndex);
#else
		throw std::runtime_error("CUDA backend is not available in this build");
#endif
	case Backend::Metal:
		if (view.kind != ExternalMemoryKind::MetalBuffer)
			throw std::invalid_argument("Metal external-memory import requires kind='metal'");
#ifdef NEURUS_BRIDGE_WITH_METAL
		return ImportMetalExternalMemory(static_cast<std::uintptr_t>(view.nativeHandle),
			static_cast<std::size_t>(view.allocationSize), static_cast<std::size_t>(view.offset),
			std::move(spec), selection.deviceIndex);
#else
		throw std::runtime_error("Metal backend is not available in this build");
#endif
	}
	throw std::runtime_error("Unknown external-memory backend");
}

/// @brief Waits for queued accelerator work for @p selection; no-op on CPU.
/// @throws std::invalid_argument for an invalid backend selection
/// @throws std::runtime_error when CUDA is unavailable or Metal synchronization is requested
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
	case Backend::Metal:
		throw std::runtime_error("Metal synchronization is owned by the MPS host; "
			"torch.mps.synchronize() must run before Vulkan access");
	}
	throw std::runtime_error("Unknown external-memory backend");
}

}  // namespace neurus::bridge
