#pragma once

#include "neurus_bridge/Backend.hpp"
#include "neurus_bridge/VulkanInterop.hpp"

#include <stdexcept>

namespace neurus::bridge::detail
{

inline constexpr VkExternalMemoryHandleTypeFlagBits kNoExternalHandleType =
	static_cast<VkExternalMemoryHandleTypeFlagBits>(0);

inline bool HasTransferExport(const VulkanInteropPlan& plan)
{
	return plan.externalMemory && plan.externalHandleType != kNoExternalHandleType;
}

inline void ValidateBackendSelection(const BackendSelection& selection)
{
	switch (selection.backend)
	{
	case Backend::CPU:
		if (selection.deviceIndex != 0)
			throw std::invalid_argument("CPU external buffer requires device index 0");
		return;
	case Backend::CUDA:
		if (selection.deviceIndex < 0)
			throw std::invalid_argument("CUDA external buffer requires a nonnegative device index");
		return;
	}
	throw std::invalid_argument("Unknown external buffer backend");
}

}  // namespace neurus::bridge::detail
