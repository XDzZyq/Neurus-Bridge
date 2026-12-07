#pragma once

#include "neurus_bridge/TensorBuffer.hpp"

namespace neurus::bridge {

/// Independent CPU-storage entry point. Does not initialize Python or a GPU.
/// Vulkan image conversion and accelerator backends are not implemented yet.
class NeurusBridge
{
public:
	TensorBuffer Allocate(TensorSpec spec) const;
};

} // namespace neurus::bridge
