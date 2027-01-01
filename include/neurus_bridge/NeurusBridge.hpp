#pragma once

#include "neurus_bridge/TensorBuffer.hpp"

namespace neurus::bridge {

/// Independent CPU-storage entry point. Does not initialize Python or a GPU.
/// Vulkan external transport and accelerator backends live in the optional
/// NeurusBridge::Vulkan and NeurusBridge::CUDA targets.
class NeurusBridge
{
public:
	TensorBuffer Allocate(TensorSpec spec) const;
};

} // namespace neurus::bridge
