#pragma once

#include <dlpack/dlpack.h>

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace neurus::bridge {

enum class DType { Float16, Float32, Float64, BFloat16, Int32, Int64, UInt8, UInt32, Bool };

DType ParseDType(std::string_view name);
std::string_view DTypeName(DType dtype);
DLDataType ToDLPack(DType dtype);

/// Dense row-major storage. Dimensions are concrete and strides are in elements.
struct TensorSpec
{
	std::vector<int64_t> shape;
	DType dtype = DType::Float32;

	std::size_t ByteSize() const;
	std::vector<int64_t> Strides() const;
};

} // namespace neurus::bridge
