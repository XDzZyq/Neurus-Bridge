#include "neurus_bridge/TensorSpec.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace neurus::bridge {

namespace {
constexpr DType kTypes[] = {DType::Float16, DType::Float32, DType::Float64, DType::BFloat16,
	DType::Int32, DType::Int64, DType::UInt8, DType::UInt32, DType::Bool};
}

DType ParseDType(std::string_view name)
{
	for (const auto dtype : kTypes)
		if (DTypeName(dtype) == name)
			return dtype;
	throw std::invalid_argument("Unsupported dtype: " + std::string(name));
}

std::string_view DTypeName(DType dtype)
{
	switch (dtype)
	{
	case DType::Float16: return "float16";
	case DType::Float32: return "float32";
	case DType::Float64: return "float64";
	case DType::BFloat16: return "bfloat16";
	case DType::Int32: return "int32";
	case DType::Int64: return "int64";
	case DType::UInt8: return "uint8";
	case DType::UInt32: return "uint32";
	case DType::Bool: return "bool";
	}
	throw std::invalid_argument("Invalid dtype");
}

DLDataType ToDLPack(DType dtype)
{
	switch (dtype)
	{
	case DType::Float16: return {kDLFloat, 16, 1};
	case DType::Float32: return {kDLFloat, 32, 1};
	case DType::Float64: return {kDLFloat, 64, 1};
	case DType::BFloat16: return {kDLBfloat, 16, 1};
	case DType::Int32: return {kDLInt, 32, 1};
	case DType::Int64: return {kDLInt, 64, 1};
	case DType::UInt8: return {kDLUInt, 8, 1};
	case DType::UInt32: return {kDLUInt, 32, 1};
	case DType::Bool: return {kDLBool, 8, 1};
	}
	throw std::invalid_argument("Invalid dtype");
}

std::vector<int64_t> TensorSpec::Strides() const
{
	if (shape.size() > 32)
		throw std::invalid_argument("Tensor rank must not exceed 32");
	for (const auto dimension : shape)
		if (dimension < 0)
			throw std::invalid_argument("Tensor dimensions must be nonnegative");
	std::vector<int64_t> strides(shape.size());
	int64_t stride = 1;
	for (std::size_t i = shape.size(); i > 0; --i)
	{
		strides[i - 1] = stride;
		const auto dimension = std::max<int64_t>(shape[i - 1], 1);
		if (stride > std::numeric_limits<int64_t>::max() / dimension)
			throw std::overflow_error("Tensor shape exceeds the supported address range");
		stride *= dimension;
	}
	return strides;
}

std::size_t TensorSpec::ByteSize() const
{
	const auto strides = Strides();
	const std::size_t itemSize = ToDLPack(dtype).bits / 8;
	if (std::find(shape.begin(), shape.end(), 0) != shape.end())
		return 0;
	const auto count = shape.empty() ? uint64_t{1} : static_cast<uint64_t>(strides[0] * shape[0]);
	if (count > std::numeric_limits<std::size_t>::max() / itemSize)
		throw std::overflow_error("Tensor allocation size overflows size_t");
	return static_cast<std::size_t>(count) * itemSize;
}

} // namespace neurus::bridge
