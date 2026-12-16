#include "neurus_bridge/Backend.hpp"
#include "neurus_bridge/NeurusBridge.hpp"
#ifdef NEURUS_BRIDGE_WITH_CUDA
#include "bindings/python/ExternalTensor.hpp"
#endif

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cstring>
#include <string>

namespace py = pybind11;
using namespace neurus::bridge;

namespace {

std::array<std::uint8_t, 16> ParseDeviceUuid(const py::bytes& uuid)
{
	const std::string bytes = uuid;
	if (bytes.size() != 16)
		throw py::value_error("Vulkan device UUID must have 16 bytes");
	std::array<std::uint8_t, 16> value{};
	std::memcpy(value.data(), bytes.data(), value.size());
	return value;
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
	{
		auto* tensor = exported.ExportDLPackVersioned(copied);
		try
		{
			return py::capsule(tensor, "dltensor_versioned", [](PyObject* capsule)
			{
				if (PyCapsule_IsValid(capsule, "dltensor_versioned"))
				{
					auto* value = static_cast<DLManagedTensorVersioned*>(PyCapsule_GetPointer(capsule, "dltensor_versioned"));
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
	auto* tensor = exported.ExportDLPack();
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

struct BackendSelection
{
	std::string backend;
	int device = -1;
	std::array<std::uint8_t, 16> uuid{};
};

} // namespace

#ifdef NEURUS_BRIDGE_WITH_CUDA
namespace {

py::capsule exportDeviceTensor(const ExternalTensor& buffer, py::object stream,
	py::object maxVersion, py::object device, py::object copy)
{
	if (!stream.is_none() && !py::isinstance<py::int_>(stream))
		throw py::type_error("External DLPack stream must be an integer or None");
	if (!device.is_none() && device.cast<std::pair<int, int>>() !=
	    std::pair<int, int>{kDLCUDA, buffer.Device()})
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
	{
		auto* tensor = buffer.ExportDLPackVersioned();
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
	auto* tensor = buffer.ExportDLPack();
	try
	{
		return py::capsule(tensor, "dltensor", [](PyObject* capsule)
		{
			if (PyCapsule_IsValid(capsule, "dltensor"))
			{
				auto* value = static_cast<DLManagedTensor*>(
					PyCapsule_GetPointer(capsule, "dltensor"));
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

py::object ImportExternalMemory(const BackendSelection& selection, std::uintptr_t handle,
	std::size_t allocationSize, std::vector<int64_t> shape, const std::string& dtype)
{
	if (selection.backend != "cuda" || selection.device < 0)
		throw std::runtime_error("External-memory backend is not available");
	return py::cast(ExternalTensor(handle, allocationSize,
		{std::move(shape), ParseDType(dtype)}, selection.device, selection.backend));
}

} // namespace
#endif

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

	py::class_<BackendSelection>(module, "BackendSelection",
		"An accelerator backend selected for a Vulkan device UUID.")
		.def_property_readonly("name", [](const BackendSelection& selection) { return selection.backend; })
		.def_property_readonly("device_index", [](const BackendSelection& selection) { return selection.device; })
		.def("import_external_memory", [](const BackendSelection& selection, std::uintptr_t handle,
			std::size_t allocationSize, std::vector<int64_t> shape, const std::string& dtype) -> py::object
		{
#ifdef NEURUS_BRIDGE_WITH_CUDA
			return ImportExternalMemory(selection, handle, allocationSize, std::move(shape), dtype);
#else
			(void)selection; (void)handle; (void)allocationSize; (void)shape; (void)dtype;
			throw std::runtime_error("No external-memory backend is available");
#endif
		}, py::arg("handle"), py::arg("allocation_size"), py::arg("shape"), py::arg("dtype"))
		.def("synchronize", [](const BackendSelection& selection)
		{
#ifdef NEURUS_BRIDGE_WITH_CUDA
			SynchronizeExternalDevice(selection.device);
#else
			(void)selection;
#endif
		}, "Wait for queued accelerator work before Vulkan reuses the buffers.");

	module.def("select_backend", [](const std::string& preference, py::bytes uuid) -> py::object
	{
		const auto parsed = ParseBackendPreference(preference);
		if (parsed == BackendPreference::Cpu)
			return py::none();
		const auto deviceUuid = ParseDeviceUuid(uuid);
#ifdef NEURUS_BRIDGE_WITH_CUDA
		const int device = FindExternalDevice(deviceUuid);
		if (device < 0)
			return py::none();
		return py::cast(BackendSelection{"cuda", device, deviceUuid});
#else
		(void)deviceUuid;
		return py::none();
#endif
	}, py::arg("preference"), py::arg("uuid"),
	   "Select the direct accelerator backend for a Vulkan device UUID, or None.");

#ifdef NEURUS_BRIDGE_WITH_CUDA
	module.attr("external_memory_backend") = "cuda";
	py::class_<ExternalTensor>(module, "ExternalTensor",
		"A DLPack view of an imported Vulkan external-memory allocation.")
		.def_property_readonly("backend", &ExternalTensor::Backend)
		.def_property_readonly("shape", [](const ExternalTensor& b) { return b.Spec().shape; })
		.def_property_readonly("dtype", [](const ExternalTensor& b) { return std::string(DTypeName(b.Spec().dtype)); })
		.def_property_readonly("nbytes", &ExternalTensor::ByteSize)
		.def("__dlpack_device__", [](const ExternalTensor& b) {
			return py::make_tuple(static_cast<int>(kDLCUDA), b.Device());
		})
		.def("__dlpack__", &exportDeviceTensor, py::arg("stream") = py::none(), py::kw_only(),
			py::arg("max_version") = py::none(), py::arg("dl_device") = py::none(),
			py::arg("copy") = py::none());
#else
	module.attr("external_memory_backend") = py::none();
#endif
}
