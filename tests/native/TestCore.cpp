#include "neurus_bridge/Backend.hpp"
#include "neurus_bridge/ExternalMemory.hpp"
#include "neurus_bridge/ExternalTensor.hpp"
#include "neurus_bridge/Import.hpp"
#include "neurus_bridge/NeurusBridge.hpp"
#include "backends/metal/MetalProbe.hpp"
#include "platforms/Metal.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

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
	require(ParseBackendPreference("cpu") == BackendPreference::CPU, "cpu preference");
	require(ParseBackendPreference("cuda") == BackendPreference::CUDA, "cuda preference");
	require(ParseBackendPreference("metal") == BackendPreference::Metal, "metal preference");
	require(TryParseBackendPreference("auto") == BackendPreference::Automatic, "try auto preference");
	require(TryParseBackendPreference("cpu") == BackendPreference::CPU, "try cpu preference");
	require(TryParseBackendPreference("cuda") == BackendPreference::CUDA, "try cuda preference");
	require(TryParseBackendPreference("") == BackendPreference::Automatic,
		"try empty preference must parse as automatic");
	require(!TryParseBackendPreference("unknown"), "try unknown preference must fail");
	require(BackendPreferenceName(BackendPreference::Automatic) == "auto", "auto name");
	require(BackendPreferenceName(BackendPreference::CPU) == "cpu", "cpu name");
	require(BackendPreferenceName(BackendPreference::CUDA) == "cuda", "cuda name");
	require(BackendPreferenceName(BackendPreference::Metal) == "metal", "metal name");
	require(ParseBackend("cpu") == Backend::CPU, "cpu backend");
	require(ParseBackend("cuda") == Backend::CUDA, "cuda backend");
	require(ParseBackend("metal") == Backend::Metal, "metal backend");
	require(BackendName(Backend::CPU) == "cpu", "cpu backend name");
	require(BackendName(Backend::CUDA) == "cuda", "cuda backend name");
	require(BackendName(Backend::Metal) == "metal", "metal backend name");
	rejects<std::invalid_argument>([] { ParseBackendPreference("unknown"); });
	rejects<std::invalid_argument>([] { ParseBackend("unknown"); });
}

void checkBackendResolution()
{
	DeviceUUID uuid{};
	for (std::uint8_t i = 0; i < uuid.size(); ++i)
		uuid[i] = static_cast<std::uint8_t>(i + 1);
	const BackendSelection cuda{Backend::CUDA, 2, uuid};
	const BackendSelection metal{Backend::Metal, 1, uuid};
	require(ResolveBackend(BackendPreference::Automatic, uuid, std::nullopt, metal) == metal,
		"Automatic preference must select Metal when CUDA is unavailable");
	require(ResolveBackend(BackendPreference::Automatic, uuid, cuda, metal) == cuda,
		"Automatic preference must prefer CUDA over Metal");
	require(!ResolveBackend(BackendPreference::Metal, uuid, std::nullopt, std::nullopt),
		"Forced Metal must be unavailable without a matching device");
	require(!ResolveBackend(BackendPreference::CUDA, uuid, std::nullopt, metal),
		"Forced CUDA must not select Metal");
	require(ResolveBackend(BackendPreference::Metal, uuid, cuda, metal) == metal,
		"Forced Metal must select Metal even when CUDA is available");
	require(ResolveBackend(BackendPreference::CPU, uuid, cuda, metal) ==
		BackendSelection{Backend::CPU, 0, uuid}, "Forced CPU must ignore accelerators");

	const auto cpu = ResolveBackend(BackendPreference::CPU, uuid, cuda);
	require(cpu && cpu->backend == Backend::CPU && cpu->deviceIndex == 0 &&
		cpu->deviceUUID == uuid, "CPU preference must select CPU even with CUDA available");
	const auto automaticCUDA = ResolveBackend(BackendPreference::Automatic, uuid, cuda);
	require(automaticCUDA && automaticCUDA->backend == Backend::CUDA &&
		automaticCUDA->deviceIndex == 2 && automaticCUDA->deviceUUID == uuid,
		"Automatic preference must select available CUDA");
	const auto automaticCPU = ResolveBackend(BackendPreference::Automatic, uuid, std::nullopt);
	require(automaticCPU && automaticCPU->backend == Backend::CPU &&
		automaticCPU->deviceIndex == 0 && automaticCPU->deviceUUID == uuid,
		"Automatic preference must fall back to CPU");
	const auto forcedCUDA = ResolveBackend(BackendPreference::CUDA, uuid, cuda);
	require(forcedCUDA && forcedCUDA->backend == Backend::CUDA &&
		forcedCUDA->deviceIndex == 2 && forcedCUDA->deviceUUID == uuid,
		"CUDA preference must select available CUDA");
	require(!ResolveBackend(BackendPreference::CUDA, uuid, std::nullopt),
		"CUDA preference must be unavailable without a matching CUDA device");

	const DeviceUUID absent{};
	const auto selectedCPU = SelectBackend(BackendPreference::CPU, absent);
	require(selectedCPU && selectedCPU->backend == Backend::CPU &&
		selectedCPU->deviceIndex == 0 && selectedCPU->deviceUUID == absent,
		"SelectBackend CPU preference must work without CUDA");
	const auto selectedAutomatic = SelectBackend(BackendPreference::Automatic, absent);
	require(selectedAutomatic && selectedAutomatic->backend == Backend::CPU,
		"SelectBackend Automatic must fall back to CPU for an absent device UUID");
	require(!SelectBackend(BackendPreference::CUDA, absent),
		"SelectBackend CUDA must be unavailable for an absent device UUID");
	require(!SelectBackend(BackendPreference::Metal, VulkanDeviceIdentity{uuid, {}, false}),
		"Metal selection requires a valid LUID");
	require(!SelectBackend(BackendPreference::Metal, uuid),
		"Legacy UUID selection cannot identify Metal devices");
}

void checkMetalProbe()
{
	const auto registryIDs = platform::ListMetalDeviceRegistryIDs();
	DeviceUUID uuid{};
	for (std::size_t index = 0; index < registryIDs.size(); ++index)
	{
		std::array<std::uint8_t, 8> luid{};
		for (std::size_t byte = 0; byte < luid.size(); ++byte)
			luid[byte] = static_cast<std::uint8_t>(registryIDs[index] >> (8 * (7 - byte)));
		require(backends::metal::FindDeviceIndex(luid) == static_cast<int>(index),
			"Metal probe must decode registry IDs in big-endian order");
		const VulkanDeviceIdentity identity{uuid, luid, true};
		require(SelectBackend(BackendPreference::Metal, identity) ==
			BackendSelection{Backend::Metal, static_cast<int>(index), uuid},
			"Metal selection must carry the matching device index and UUID");
		require(SelectBackend(BackendPreference::CPU, identity) ==
			BackendSelection{Backend::CPU, 0, uuid}, "CPU preference must ignore valid Metal LUID");
	}
	if (registryIDs.empty())
		require(!backends::metal::FindDeviceIndex({}), "Empty Metal device list must not match");
}

void checkBackendSelectionValidation()
{
	DeviceUUID uuidA{};
	DeviceUUID uuidB{};
	uuidB[0] = 1;
	const BackendSelection CPU{Backend::CPU, 0, uuidA};
	require(CPU == CPU, "Identical backend selections must compare equal");
	require(!(CPU != CPU), "Identical backend selections must not compare unequal");
	require(CPU != BackendSelection{Backend::CUDA, 0, uuidA},
		"Different backend must compare unequal");
	require(CPU != BackendSelection{Backend::CPU, 1, uuidA},
		"Different device index must compare unequal");
	require(CPU != BackendSelection{Backend::CPU, 0, uuidB},
		"Different device UUID must compare unequal");

	ValidateBackendSelection(BackendSelection{Backend::CPU, 0, uuidA});
	ValidateBackendSelection(BackendSelection{Backend::CUDA, 0, uuidA});
	ValidateBackendSelection(BackendSelection{Backend::CUDA, 2, uuidA});
	ValidateBackendSelection(BackendSelection{Backend::Metal, 0, uuidA});
	rejects<std::invalid_argument>([]
	{
		ValidateBackendSelection(BackendSelection{Backend::Metal, -1, DeviceUUID{}});
	});
	rejects<std::invalid_argument>([]
	{
		ValidateBackendSelection(BackendSelection{Backend::CPU, 1, DeviceUUID{}});
	});
	rejects<std::invalid_argument>([]
	{
		ValidateBackendSelection(BackendSelection{Backend::CUDA, -1, DeviceUUID{}});
	});
	rejects<std::invalid_argument>([]
	{
		ValidateBackendSelection(BackendSelection{static_cast<Backend>(99), 0, DeviceUUID{}});
	});
}

void checkExternalMemoryView()
{
	ExternalMemoryView defaultView;
	require(defaultView.kind == ExternalMemoryKind::OpaqueHandle &&
		defaultView.nativeHandle == 0 && defaultView.allocationSize == 0,
		"Default external memory view must be an empty opaque handle");
	ExternalMemoryView host{ExternalMemoryKind::HostPointer, 0x1234, 4096};
	require(host.kind == ExternalMemoryKind::HostPointer &&
		host.nativeHandle == 0x1234 && host.allocationSize == 4096,
		"External memory view field layout");
}

void checkExternalTensorCPU()
{
	std::array<float, 6> host{};
	auto tensor = ExternalTensor::FromHostPointer(
		reinterpret_cast<std::uintptr_t>(host.data()), sizeof(host),
		{{2, 3}, DType::Float32});
	require(tensor.Backend() == "cpu" && tensor.Device() == 0, "Incorrect CPU external metadata");
	require(tensor.Data() == host.data() && tensor.ByteSize() == 24,
		"CPU external tensor must alias host memory");
	require(tensor.Spec().shape.size() == 2 && tensor.Spec().shape[0] == 2 &&
		tensor.Spec().shape[1] == 3, "Incorrect CPU external shape");

	auto* legacy = tensor.ExportDLPack();
	require(legacy->dl_tensor.data == host.data(), "CPU export must not copy host memory");
	require(legacy->dl_tensor.device.device_type == kDLCPU &&
		legacy->dl_tensor.device.device_id == 0, "Incorrect CPU export device");
	require(legacy->dl_tensor.ndim == 2 && legacy->dl_tensor.strides[0] == 3 &&
		legacy->dl_tensor.strides[1] == 1, "Incorrect CPU export strides");
	require(legacy->dl_tensor.byte_offset == 0 && tensor.ByteOffset() == 0,
		"Default external tensor byte offset must be zero");
	static_cast<float*>(legacy->dl_tensor.data)[4] = 3.0f;
	require(host[4] == 3.0f, "CPU export must write through to host memory");
	legacy->deleter(legacy);
	host[2] = 7.0f;
	require(host[2] == 7.0f, "CPU external deleter must not free host memory");

	auto* versioned = tensor.ExportDLPackVersioned();
	require(versioned->version.major == 1 && versioned->version.minor == 0 &&
		versioned->flags == 0, "Incorrect CPU external versioned export");
	require(versioned->dl_tensor.device.device_type == kDLCPU &&
		versioned->dl_tensor.device.device_id == 0, "Incorrect versioned CPU export device");
	require(versioned->dl_tensor.byte_offset == 0,
		"Default versioned external tensor byte offset must be zero");
	versioned->deleter(versioned);
	ExternalTensor offsetTensor(host.data(), kDLMetal, 0, {{2}, DType::Float32},
		"metal", {}, 16);
	require(offsetTensor.ByteOffset() == 16, "External tensor must retain its byte offset");
	auto* offsetLegacy = offsetTensor.ExportDLPack();
	require(offsetLegacy->dl_tensor.byte_offset == 16,
		"Legacy export must retain external tensor byte offset");
	offsetLegacy->deleter(offsetLegacy);
	auto* offsetVersioned = offsetTensor.ExportDLPackVersioned();
	require(offsetVersioned->dl_tensor.byte_offset == 16,
		"Versioned export must retain external tensor byte offset");
	offsetVersioned->deleter(offsetVersioned);
}

void checkExternalTensorLease()
{
	auto owner = std::make_shared<int>(42);
	DLManagedTensor* exported = nullptr;
	{
		float value = 1.0f;
		ExternalTensor tensor(&value, kDLCPU, 0, {{1}, DType::Float32}, "cpu", owner);
		exported = tensor.ExportDLPack();
	}
	require(owner.use_count() == 2, "External export must retain the lease");
	require(exported->dl_tensor.data != nullptr, "External export lost its data pointer");
	exported->deleter(exported);
	require(owner.use_count() == 1, "External deleter must release the lease");
}

void checkExternalTensorValidation()
{
	const TensorSpec spec{{2, 3}, DType::Float32};
	std::array<float, 6> host{};
	const auto pointer = reinterpret_cast<std::uintptr_t>(host.data());
	rejects<std::invalid_argument>([&]
	{
		ExternalTensor::FromHostPointer(0, sizeof(host), spec);
	});
	rejects<std::invalid_argument>([&]
	{
		ExternalTensor::FromHostPointer(pointer, 0, spec);
	});
	rejects<std::invalid_argument>([&]
	{
		ExternalTensor::FromHostPointer(pointer, sizeof(host) - 1, spec);
	});
	rejects<std::invalid_argument>([&]
	{
		ExternalTensor::FromHostPointer(pointer, sizeof(host), {{-1}, DType::Float32});
	});
	rejects<std::invalid_argument>([&]
	{
		ExternalTensor::FromHostPointer(pointer, sizeof(host),
			{std::vector<int64_t>(33, 1), DType::Float32});
	});
	rejects<std::overflow_error>([&]
	{
		ExternalTensor::FromHostPointer(pointer, sizeof(host),
			{{std::numeric_limits<int64_t>::max(), 2}, DType::Float32});
	});
	rejects<std::overflow_error>([&]
	{
		ExternalTensor::FromHostPointer(std::numeric_limits<std::uintptr_t>::max(), 16,
			{{1}, DType::Float64});
	});
	rejects<std::invalid_argument>([&]
	{
		ExternalTensor(nullptr, kDLCPU, 0, spec, "cpu");
	});
	rejects<std::invalid_argument>([&]
	{
		ExternalTensor(host.data(), kDLCPU, 1, spec, "cpu");
	});
	rejects<std::invalid_argument>([&]
	{
		ExternalTensor(host.data(), kDLCUDA, -1, spec, "cuda");
	});
	rejects<std::invalid_argument>([&]
	{
		ExternalTensor(host.data(), kDLCPU, 0, spec, "");
	});
	auto empty = ExternalTensor::FromHostPointer(pointer, 1, {{0, 3}, DType::Float32});
	require(empty.ByteSize() == 0 && empty.Data() == host.data(),
		"Zero-size host view must be allowed within a nonzero allocation");
}

void checkImportService()
{
	DeviceUUID uuid{};
	const BackendSelection CPU{Backend::CPU, 0, uuid};
	std::array<float, 6> host{};
	const ExternalMemoryView hostView{ExternalMemoryKind::HostPointer,
		static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(host.data())),
		static_cast<std::uint64_t>(sizeof(host))};
	auto tensor = ImportExternalMemory(CPU, hostView, {{2, 3}, DType::Float32});
	require(tensor.Backend() == "cpu" && tensor.Device() == 0,
		"Incorrect imported CPU external metadata");
	require(tensor.Data() == host.data() && tensor.ByteSize() == sizeof(host),
		"Imported CPU external tensor must alias host memory");
	require(tensor.Spec().shape.size() == 2 && tensor.Spec().shape[0] == 2 &&
		tensor.Spec().shape[1] == 3 && tensor.Spec().dtype == DType::Float32,
		"Incorrect imported CPU external spec");
	host[5] = 4.0f;
	require(static_cast<float*>(tensor.Data())[5] == 4.0f,
		"Imported CPU external tensor must observe host writes");
	Synchronize(CPU);

	const ExternalMemoryView opaqueView{ExternalMemoryKind::OpaqueHandle,
		static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(host.data())),
		static_cast<std::uint64_t>(sizeof(host))};
	rejects<std::invalid_argument>([&]
	{
		ImportExternalMemory(CPU, opaqueView, {{2, 3}, DType::Float32});
	});
	ExternalMemoryView offsetView = hostView;
	offsetView.offset = 16;
	rejects<std::invalid_argument>([&]
	{
		ImportExternalMemory(CPU, offsetView, {{2, 3}, DType::Float32});
	});
	const BackendSelection CUDA{Backend::CUDA, 0, uuid};
	rejects<std::invalid_argument>([&]
	{
		ImportExternalMemory(CUDA, hostView, {{2, 3}, DType::Float32});
	});
	offsetView = opaqueView;
	offsetView.offset = 16;
	rejects<std::invalid_argument>([&]
	{
		ImportExternalMemory(CUDA, offsetView, {{2, 3}, DType::Float32});
	});
	const BackendSelection metal{Backend::Metal, 0, uuid};
	rejects<std::invalid_argument>([&]
	{
		ImportExternalMemory(metal, opaqueView, {{2, 3}, DType::Float32});
	});
	const ExternalMemoryView metalView{ExternalMemoryKind::MetalBuffer, 0, sizeof(host)};
	rejects<std::runtime_error>([&]
	{
		ImportExternalMemory(metal, metalView, {{2, 3}, DType::Float32});
	});
	rejects<std::runtime_error>([&]
	{
		Synchronize(metal);
	});

	const BackendSelection CPUInvalid{Backend::CPU, 1, uuid};
	const BackendSelection CUDAInvalid{Backend::CUDA, -1, uuid};
	const BackendSelection unknownBackend{static_cast<Backend>(99), 0, uuid};
	rejects<std::invalid_argument>([&]
	{
		ImportExternalMemory(CPUInvalid, hostView, {{2, 3}, DType::Float32});
	});
	rejects<std::invalid_argument>([&]
	{
		ImportExternalMemory(CUDAInvalid, opaqueView, {{2, 3}, DType::Float32});
	});
	rejects<std::invalid_argument>([&]
	{
		ImportExternalMemory(unknownBackend, hostView, {{2, 3}, DType::Float32});
	});
	rejects<std::invalid_argument>([&]
	{
		Synchronize(CPUInvalid);
	});
	rejects<std::invalid_argument>([&]
	{
		Synchronize(CUDAInvalid);
	});
	rejects<std::invalid_argument>([&]
	{
		Synchronize(unknownBackend);
	});
}

void checkUInt32DType()
{
	require(ParseDType("uint32") == DType::UInt32, "uint32 parse");
	require(DTypeName(DType::UInt32) == "uint32", "uint32 name");
	const auto dltensor = ToDLPack(DType::UInt32);
	require(dltensor.code == kDLUInt && dltensor.bits == 32 && dltensor.lanes == 1,
		"uint32 DLPack dtype");
	const TensorSpec spec{{2, 3}, DType::UInt32};
	require(spec.ByteSize() == 24, "uint32 ByteSize");

	TensorBuffer buffer(spec);
	require(buffer.ByteSize() == 24, "uint32 TensorBuffer size");
	static_cast<std::uint32_t*>(buffer.Data())[5] = 9;
	auto* legacy = buffer.ExportDLPack();
	require(legacy->dl_tensor.dtype.code == kDLUInt &&
		legacy->dl_tensor.dtype.bits == 32 &&
		static_cast<std::uint32_t*>(legacy->dl_tensor.data)[5] == 9,
		"uint32 TensorBuffer DLPack export");
	legacy->deleter(legacy);

	std::array<std::uint32_t, 6> host{};
	host[4] = 11;
	auto tensor = ExternalTensor::FromHostPointer(
		reinterpret_cast<std::uintptr_t>(host.data()), sizeof(host), spec);
	require(tensor.Spec().dtype == DType::UInt32 && tensor.ByteSize() == 24,
		"uint32 ExternalTensor spec");
	auto* external = tensor.ExportDLPack();
	require(external->dl_tensor.dtype.code == kDLUInt &&
		external->dl_tensor.dtype.bits == 32 &&
		static_cast<std::uint32_t*>(external->dl_tensor.data)[4] == 11,
		"uint32 ExternalTensor DLPack export");
	external->deleter(external);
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
		checkBackendResolution();
		checkMetalProbe();
		checkBackendSelectionValidation();
		checkExternalMemoryView();
		checkExternalTensorCPU();
		checkExternalTensorLease();
		checkExternalTensorValidation();
		checkImportService();
		checkUInt32DType();
		checkMetadata();
		std::cout << "CPU storage, external tensors, DLPack ownership and bounds checks passed\n";
		return 0;
	}
	catch (const std::exception& error)
	{
		std::cerr << error.what() << '\n';
		return 1;
	}
}
