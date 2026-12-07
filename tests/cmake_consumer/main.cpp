#include <neurus_bridge/NeurusBridge.hpp>

int main()
{
	neurus::bridge::NeurusBridge bridge;
	const auto buffer = bridge.Allocate({{2, 3}, neurus::bridge::DType::Float32});
	return buffer.ByteSize() == 24 ? 0 : 1;
}
