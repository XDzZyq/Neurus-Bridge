#include "neurus_bridge/NeurusBridge.hpp"

#include <utility>

namespace neurus::bridge {

TensorBuffer NeurusBridge::Allocate(TensorSpec spec) const
{
	return TensorBuffer(std::move(spec));
}

} // namespace neurus::bridge
