#pragma once

#include "neurus_bridge/VulkanInterop.hpp"

namespace neurus::bridge::detail
{

inline constexpr VkExternalMemoryHandleTypeFlagBits kNoExternalHandleType =
	static_cast<VkExternalMemoryHandleTypeFlagBits>(0);

inline bool HasTransferExport(const VulkanInteropPlan& plan)
{
	return plan.externalMemory && plan.externalHandleType != kNoExternalHandleType;
}

}  // namespace neurus::bridge::detail
