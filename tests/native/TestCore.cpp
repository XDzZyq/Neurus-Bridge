#include "neurus_bridge/Backend.hpp"
#include "neurus_bridge/NeurusBridge.hpp"

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace neurus::bridge;

namespace {

void require(bool condition, const char* message)
{
	if (!condition)
		throw std::runtime_error(message);
}

template<class Exception, class Function>
void rejects(Function function)
{
	try { function(); }
	catch (const Exception&) { return; }
	throw std::runtime_error("Expected exception was not raised");
}

void checkStorage()
{
	NeurusBridge bridge;
	auto buffer = bridge.Allocate({{2, 3}, DType::Float32});
	require(buffer.ByteSize() == 24, "Incorrect allocation size");
	require(reinterpret_cast<std::uintptr_t>(buffer.Data()) % 256 == 0, "Unaligned DLPack storage");
	static_cast<float*>(buffer.Data())[5] = 7.0f;
	auto copy = buffer.Clone();
	require(copy.Data() != buffer.Data(), "Clone aliases source");
	require(static_cast<float*>(copy.Data())[5] == 7.0f, "Clone lost data");
	auto* legacy = buffer.ExportDLPack();
	require(legacy->dl_tensor.data == buffer.Data(), "Export copied storage");
	require(legacy->dl_tensor.strides[0] == 3, "Incorrect row stride");
	legacy->deleter(legacy);
	auto* versioned = buffer.ExportDLPackVersioned();
	require(versioned->version.major == 1 && versioned->flags == 0, "Incorrect versioned export");
	versioned->deleter(versioned);
}

void checkLifetime()
{
	DLManagedTensor* lease = nullptr;
	{
		TensorBuffer buffer({{1}, DType::Int64});
		static_cast<int64_t*>(buffer.Data())[0] = 1234;
		lease = buffer.ExportDLPack();
	}
	require(static_cast<int64_t*>(lease->dl_tensor.data)[0] == 1234, "Export lost its owner");
	lease->deleter(lease);
}

void checkBackendNames()
{
	require(ParseBackendPreference("auto") == BackendPreference::Automatic, "auto preference");
	require(ParseBackendPreference("cpu") == BackendPreference::Cpu, "cpu preference");
	require(ParseBackendPreference("cuda") == BackendPreference::Cuda, "cuda preference");
	require(BackendPreferenceName(BackendPreference::Automatic) == "auto", "auto name");
	require(BackendPreferenceName(BackendPreference::Cpu) == "cpu", "cpu name");
	require(BackendPreferenceName(BackendPreference::Cuda) == "cuda", "cuda name");
	require(ParseBackend("cpu") == Backend::Cpu, "cpu backend");
	require(ParseBackend("cuda") == Backend::Cuda, "cuda backend");
	require(BackendName(Backend::Cpu) == "cpu", "cpu backend name");
	require(BackendName(Backend::Cuda) == "cuda", "cuda backend name");
	rejects<std::invalid_argument>([] { ParseBackendPreference("unknown"); });
	rejects<std::invalid_argument>([] { ParseBackend("unknown"); });
}

void checkMetadata()
{
	rejects<std::invalid_argument>([] { TensorBuffer buffer({{-1}, DType::Float32}); });
	rejects<std::invalid_argument>([] { ParseDType("complex128"); });
	rejects<std::overflow_error>([]
	{
		TensorBuffer buffer({{std::numeric_limits<int64_t>::max(), 2}, DType::Float32});
	});
	rejects<std::overflow_error>([]
	{
		TensorBuffer buffer({{std::numeric_limits<int64_t>::max()}, DType::Float64});
	});
	TensorBuffer empty({{2, 0, 3}, DType::Float32});
	require(empty.ByteSize() == 0 && empty.Data() == nullptr, "Empty export must have null data");
	TensorBuffer scalar({{}, DType::Float64});
	require(scalar.ByteSize() == sizeof(double), "Scalar has incorrect size");
}

} // namespace

int main()
{
	try
	{
		checkStorage();
		checkLifetime();
		checkBackendNames();
		checkMetadata();
		std::cout << "CPU storage, DLPack ownership and bounds checks passed\n";
		return 0;
	}
	catch (const std::exception& error)
	{
		std::cerr << error.what() << '\n';
		return 1;
	}
}
