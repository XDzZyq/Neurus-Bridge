#include "neurus_bridge/Backend.hpp"
#include "neurus_bridge/ExternalMemory.hpp"
#include "neurus_bridge/ExternalTensor.hpp"
#include "neurus_bridge/NeurusBridge.hpp"
#ifdef NEURUS_BRIDGE_WITH_CUDA
#include "neurus_bridge/Cuda.hpp"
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

constexpr int kDLPackCpuDeviceType = static_cast<int>(kDLCPU);
constexpr int kDLPackCudaDeviceType = static_cast<int>(kDLCUDA);

DeviceUuid ParseDeviceUuid(const py::bytes& uuid)
{
	const std::string bytes = uuid;
	if (bytes.size() != 16)
		throw py::value_error("Vulkan device UUID must have 16 bytes");
	DeviceUuid value{};
	std::memcpy(value.data(), bytes.data(), value.size());
	return value;
}

ExternalMemoryKind ParseMemoryKind(const std::string& kind)
{
	if (kind == "opaque")
		return ExternalMemoryKind::OpaqueHandle;
	if (kind == "host")
		return ExternalMemoryKind::HostPointer;
	throw py::value_error("External memory kind must be 'opaque' or 'host'");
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
		return {kDLPackCpuDeviceType, 0};
	if (tensor.Backend() == "cuda")
	{
		if (tensor.Device() < 0)
			throw std::runtime_error("CUDA external tensor has an invalid device index");
		return {kDLPackCudaDeviceType, tensor.Device()};
	}
	throw std::runtime_error("Unsupported external tensor backend: " + tensor.Backend());
}

py::capsule exportExternalTensor(const ExternalTensor& tensor, py::object stream,
	py::object maxVersion, py::object device, py::object copy)
{
	const auto [deviceType, deviceIndex] = ExternalTensorDevice(tensor);
	if (deviceType == kDLPackCpuDeviceType)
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

std::optional<BackendSelection> FindCudaSelection(const DeviceUuid& deviceUuid)
{
#ifdef NEURUS_BRIDGE_WITH_CUDA
	return FindCudaBackend(deviceUuid);
#else
	(void)deviceUuid;
	return std::nullopt;
#endif
}

ExternalTensor ImportSelectionExternalMemory(const BackendSelection& selection,
	std::uintptr_t handle, std::size_t allocationSize, TensorSpec spec, ExternalMemoryKind kind)
{
	switch (selection.backend)
	{
	case Backend::Cpu:
		if (kind != ExternalMemoryKind::HostPointer)
			throw py::value_error("CPU external-memory import requires kind='host'");
		if (selection.deviceIndex != -1)
			throw std::runtime_error("CPU backend selection has an invalid device index");
		return ExternalTensor::FromHostPointer(handle, allocationSize, std::move(spec));
	case Backend::Cuda:
		if (kind != ExternalMemoryKind::OpaqueHandle)
			throw py::value_error("CUDA external-memory import requires kind='opaque'");
		if (selection.deviceIndex < 0)
			throw std::runtime_error("CUDA backend selection has an invalid device index");
#ifdef NEURUS_BRIDGE_WITH_CUDA
		return ImportCudaExternalMemory(handle, allocationSize, std::move(spec),
			selection.deviceIndex);
#else
		throw std::runtime_error("CUDA backend is not available in this build");
#endif
	}
	throw std::runtime_error("Unknown external-memory backend");
}

void SynchronizeSelection(const BackendSelection& selection)
{
	switch (selection.backend)
	{
	case Backend::Cpu:
		return;
	case Backend::Cuda:
		if (selection.deviceIndex < 0)
			throw std::runtime_error("CUDA backend selection has an invalid device index");
#ifdef NEURUS_BRIDGE_WITH_CUDA
		SynchronizeCudaDevice(selection.deviceIndex);
		return;
#else
		throw std::runtime_error("CUDA backend is not available in this build");
#endif
	}
	throw std::runtime_error("Unknown external-memory backend");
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
			const std::string& kind) -> py::object
		{
			const auto memoryKind = ParseMemoryKind(kind);
			auto spec = TensorSpec{std::move(shape), ParseDType(dtype)};
			try
			{
				return py::cast(ImportSelectionExternalMemory(selection, handle, allocationSize,
					std::move(spec), memoryKind));
			}
			catch (const std::overflow_error& error)
			{
				throw py::value_error(error.what());
			}
		}, py::arg("handle"), py::arg("allocation_size"), py::arg("shape"), py::arg("dtype"),
		   py::arg("kind"),
		   "Import an external allocation as a DLPack tensor; kind is 'opaque' for CUDA or 'host' for CPU.")
		.def("synchronize", [](const BackendSelection& selection)
		{
			SynchronizeSelection(selection);
		}, "Wait for queued accelerator work before Vulkan reuses the buffers; no-op on CPU.");

	module.def("select_backend", [](const std::string& preference, py::bytes uuid) -> py::object
	{
		const auto parsed = ParseBackendPreference(preference);
		const auto deviceUuid = ParseDeviceUuid(uuid);
		std::optional<BackendSelection> cudaSelection;
		if (parsed != BackendPreference::Cpu)
			cudaSelection = FindCudaSelection(deviceUuid);
		const auto resolved = ResolveBackend(parsed, deviceUuid, cudaSelection);
		if (!resolved)
			return py::none();
		return py::cast(*resolved);
	}, py::arg("preference"), py::arg("uuid"),
	   "Resolve the backend for a Vulkan device UUID, or None when a forced CUDA preference is unavailable.");

#ifdef NEURUS_BRIDGE_WITH_CUDA
	module.attr("external_memory_backend") = "cuda";
#else
	module.attr("external_memory_backend") = "cpu";
#endif
}
