#include "neurus_bridge/Backend.hpp"
#include "neurus_bridge/ExternalMemory.hpp"
#include "neurus_bridge/ExternalTensor.hpp"
#include "neurus_bridge/Import.hpp"
#include "neurus_bridge/NeurusBridge.hpp"
#ifdef NEURUS_BRIDGE_WITH_CUDA
#include "neurus_bridge/CUDA.hpp"
#endif
#ifdef NEURUS_BRIDGE_WITH_METAL
#include "neurus_bridge/Metal.hpp"
#endif

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;
using namespace neurus::bridge;

namespace {

constexpr int kDLPackCPUDeviceType = static_cast<int>(kDLCPU);
constexpr int kDLPackCUDADeviceType = static_cast<int>(kDLCUDA);
constexpr int kDLPackMetalDeviceType = static_cast<int>(kDLMetal);

DeviceUUID ParseDeviceUUID(const py::bytes& uuid)
{
	const std::string bytes = uuid;
	if (bytes.size() != 16)
		throw py::value_error("Vulkan device UUID must have 16 bytes");
	DeviceUUID value{};
	std::memcpy(value.data(), bytes.data(), value.size());
	return value;
}

VulkanDeviceIdentity ParseDeviceIdentity(const py::bytes& UUID, const py::object& LUID)
{
	VulkanDeviceIdentity identity{};
	identity.uuid = ParseDeviceUUID(UUID);
	if (!LUID.is_none())
	{
		if (!py::isinstance<py::bytes>(LUID))
			throw py::type_error("Vulkan device LUID must be bytes");
		const std::string bytes = LUID.cast<py::bytes>();
		if (bytes.size() != identity.luid.size())
			throw py::value_error("Vulkan device LUID must have 8 bytes");
		std::memcpy(identity.luid.data(), bytes.data(), identity.luid.size());
		identity.luidValid = true;
	}
	return identity;
}

ExternalMemoryKind ParseMemoryKind(const std::string& kind)
{
	if (kind == "opaque")
		return ExternalMemoryKind::OpaqueHandle;
	if (kind == "host")
		return ExternalMemoryKind::HostPointer;
	if (kind == "metal")
		return ExternalMemoryKind::MetalBuffer;
	throw py::value_error("External memory kind must be 'opaque', 'host' or 'metal'");
}

py::capsule ExportLegacyCapsule(DLManagedTensor* tensor)
{
	try
	{
		return py::capsule(tensor, "dltensor", [](PyObject* capsule)
		{
			if (PyCapsule_IsValid(capsule, "dltensor"))
			{
				auto* value = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(capsule, "dltensor"));
				value->deleter(value);
			}
		});
	}
	catch (...)
	{
		tensor->deleter(tensor);
		throw;
	}
}

py::capsule ExportVersionedCapsule(DLManagedTensorVersioned* tensor)
{
	try
	{
		return py::capsule(tensor, "dltensor_versioned", [](PyObject* capsule)
		{
			if (PyCapsule_IsValid(capsule, "dltensor_versioned"))
			{
				auto* value = static_cast<DLManagedTensorVersioned*>(
					PyCapsule_GetPointer(capsule, "dltensor_versioned"));
				value->deleter(value);
			}
		});
	}
	catch (...)
	{
		tensor->deleter(tensor);
		throw;
	}
}

py::capsule exportTensor(const TensorBuffer& buffer, py::object stream, py::object maxVersion,
	py::object device, py::object copy)
{
	if (!stream.is_none())
		throw py::buffer_error("CPU DLPack export requires stream=None");
	if (!device.is_none() && device.cast<std::pair<int, int>>() != std::pair<int, int>{kDLCPU, 0})
		throw py::buffer_error("NeurusBridge currently exports CPU storage only; cross-device export is unsupported");
	if (!copy.is_none() && !py::isinstance<py::bool_>(copy))
		throw py::type_error("copy must be None, True or False");
	const bool copied = !copy.is_none() && copy.cast<bool>();
	bool versioned = false;
	if (!maxVersion.is_none())
	{
		const auto version = maxVersion.cast<std::pair<int, int>>();
		if (version.first < 0 || version.second < 0)
			throw py::value_error("max_version must be nonnegative");
		versioned = version.first >= 1;
	}
	const auto exported = copied ? buffer.Clone() : buffer;
	if (versioned)
		return ExportVersionedCapsule(exported.ExportDLPackVersioned(copied));
	return ExportLegacyCapsule(exported.ExportDLPack());
}

std::pair<int, int> ExternalTensorDevice(const ExternalTensor& tensor)
{
	if (tensor.Backend() == "cpu")
		return {kDLPackCPUDeviceType, 0};
	if (tensor.Backend() == "cuda")
	{
		if (tensor.Device() < 0)
			throw std::runtime_error("CUDA external tensor has an invalid device index");
		return {kDLPackCUDADeviceType, tensor.Device()};
	}
	if (tensor.Backend() == "metal")
		return {kDLPackMetalDeviceType, tensor.Device()};
	throw std::runtime_error("Unsupported external tensor backend: " + tensor.Backend());
}

py::capsule exportExternalTensor(const ExternalTensor& tensor, py::object stream,
	py::object maxVersion, py::object device, py::object copy)
{
	const auto [deviceType, deviceIndex] = ExternalTensorDevice(tensor);
	if (deviceType == kDLPackCPUDeviceType)
	{
		if (!stream.is_none())
			throw py::buffer_error("CPU DLPack export requires stream=None");
	}
	else if (!stream.is_none() && !py::isinstance<py::int_>(stream))
	{
		throw py::type_error("External DLPack stream must be an integer or None");
	}
	if (!device.is_none() &&
	    device.cast<std::pair<int, int>>() != std::pair<int, int>{deviceType, deviceIndex})
		throw py::buffer_error("External DLPack export cannot change devices");
	if (!copy.is_none() && !py::isinstance<py::bool_>(copy))
		throw py::type_error("copy must be None, True or False");
	if (!copy.is_none() && copy.cast<bool>())
		throw py::buffer_error("External-memory export cannot copy");
	bool versioned = false;
	if (!maxVersion.is_none())
	{
		const auto version = maxVersion.cast<std::pair<int, int>>();
		if (version.first < 0 || version.second < 0)
			throw py::value_error("max_version must be nonnegative");
		versioned = version.first >= 1;
	}
	// Vulkan completion is a host-side precondition of this import. No producer
	// work is pending, so the consumer stream needs no extra wait.
	if (versioned)
		return ExportVersionedCapsule(tensor.ExportDLPackVersioned());
	return ExportLegacyCapsule(tensor.ExportDLPack());
}

std::optional<BackendSelection> ResolveSelection(BackendPreference preference,
	const VulkanDeviceIdentity& identity)
{
	std::optional<BackendSelection> CUDASelection;
#ifdef NEURUS_BRIDGE_WITH_CUDA
	if (preference == BackendPreference::CUDA || preference == BackendPreference::Automatic)
		CUDASelection = SelectBackend(BackendPreference::CUDA, identity.uuid);
#endif
	std::optional<BackendSelection> metalSelection;
#ifdef NEURUS_BRIDGE_WITH_METAL
	if (preference == BackendPreference::Metal || preference == BackendPreference::Automatic)
		metalSelection = FindMetalBackend(identity);
#endif
	return ResolveBackend(preference, identity.uuid, CUDASelection, metalSelection);
}

} // namespace

PYBIND11_MODULE(_native, module)
{
	module.doc() = "NeurusBridge native storage, DLPack export and accelerator interop";
	py::class_<TensorBuffer>(module, "TensorBuffer")
		.def_property_readonly("shape", [](const TensorBuffer& b) { return b.Spec().shape; })
		.def_property_readonly("dtype", [](const TensorBuffer& b) { return std::string(DTypeName(b.Spec().dtype)); })
		.def_property_readonly("nbytes", &TensorBuffer::ByteSize)
		.def("__dlpack_device__", [](const TensorBuffer&) { return py::make_tuple(static_cast<int>(kDLCPU), 0); })
		.def("__dlpack__", &exportTensor, py::arg("stream") = py::none(), py::kw_only(),
			py::arg("max_version") = py::none(), py::arg("dl_device") = py::none(), py::arg("copy") = py::none());
	py::class_<NeurusBridge>(module, "NeurusBridge")
		.def(py::init<>())
		.def_property_readonly("backend", [](const NeurusBridge&) { return "cpu"; })
		.def("allocate", [](const NeurusBridge& bridge, std::vector<int64_t> shape, const std::string& dtype)
		{
			return bridge.Allocate({std::move(shape), ParseDType(dtype)});
		}, py::arg("shape"), py::arg("dtype") = "float32");
	py::class_<ExternalTensor>(module, "ExternalTensor",
		"A DLPack view or owned import lease for an external-memory allocation.")
		.def_property_readonly("backend", [](const ExternalTensor& tensor) { return tensor.Backend(); })
		.def_property_readonly("shape", [](const ExternalTensor& tensor) { return tensor.Spec().shape; })
		.def_property_readonly("dtype", [](const ExternalTensor& tensor) { return std::string(DTypeName(tensor.Spec().dtype)); })
		.def_property_readonly("nbytes", &ExternalTensor::ByteSize)
		.def("__dlpack_device__", [](const ExternalTensor& tensor)
		{
			const auto device = ExternalTensorDevice(tensor);
			return py::make_tuple(device.first, device.second);
		})
		.def("__dlpack__", &exportExternalTensor, py::arg("stream") = py::none(), py::kw_only(),
			py::arg("max_version") = py::none(), py::arg("dl_device") = py::none(),
			py::arg("copy") = py::none());

	py::class_<BackendSelection>(module, "BackendSelection",
		"A resolved accelerator backend for a Vulkan device UUID.")
		.def_property_readonly("name", [](const BackendSelection& selection)
		{
			return std::string(BackendName(selection.backend));
		})
		.def_property_readonly("device_index", [](const BackendSelection& selection)
		{
			return selection.deviceIndex;
		})
		.def("import_external_memory", [](const BackendSelection& selection, std::uintptr_t handle,
			std::size_t allocationSize, std::vector<int64_t> shape, const std::string& dtype,
			const std::string& kind, std::size_t offset) -> py::object
		{
			const auto memoryKind = ParseMemoryKind(kind);
			auto spec = TensorSpec{std::move(shape), ParseDType(dtype)};
			const ExternalMemoryView view{memoryKind, static_cast<std::uint64_t>(handle),
				static_cast<std::uint64_t>(allocationSize), static_cast<std::uint64_t>(offset)};
			try
			{
				return py::cast(ImportExternalMemory(selection, view, std::move(spec)));
			}
			catch (const std::overflow_error& error)
			{
				throw py::value_error(error.what());
			}
		}, py::arg("handle"), py::arg("allocation_size"), py::arg("shape"), py::arg("dtype"),
		   py::arg("kind"), py::arg("offset") = 0,
		   "Import an external allocation as a DLPack tensor; kind is 'opaque' for CUDA, 'host' for CPU, or 'metal' for Metal.")
		.def("synchronize", [](const BackendSelection& selection)
		{
			Synchronize(selection);
		}, "Wait for queued accelerator work before Vulkan reuses the buffers; no-op on CPU.");

	module.def("select_backend", [](const std::string& preference, py::bytes UUID, py::object LUID) -> py::object
	{
		const auto parsed = ParseBackendPreference(preference);
		const auto identity = ParseDeviceIdentity(UUID, LUID);
		const auto resolved = ResolveSelection(parsed, identity);
		if (!resolved)
			return py::none();
		return py::cast(*resolved);
	}, py::arg("preference"), py::arg("uuid"), py::arg("luid") = py::none(),
	   "Resolve the backend for a Vulkan device UUID and optional LUID, or None when a forced accelerator is unavailable.");

#ifdef NEURUS_BRIDGE_WITH_METAL
	module.attr("external_memory_backend") = "metal";
#elif defined(NEURUS_BRIDGE_WITH_CUDA)
	module.attr("external_memory_backend") = "cuda";
#else
	module.attr("external_memory_backend") = "cpu";
#endif
}
