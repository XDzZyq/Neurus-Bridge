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
#include <memory>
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

#ifdef NEURUS_BRIDGE_WITH_METAL
class MetalBufferExport
{
public:
	MetalBufferExport(py::object ownedCapsule, std::uint64_t bufferHandle,
		std::uint64_t byteOffset, std::uint64_t allocationSize, TensorSpec tensorSpec, int deviceIndex)
		: capsule(std::move(ownedCapsule)), handle(bufferHandle), offset(byteOffset),
		  allocationSize(allocationSize), spec(std::move(tensorSpec)), deviceIndex(deviceIndex)
	{
	}
	MetalBufferExport(const MetalBufferExport&) = delete;
	MetalBufferExport& operator=(const MetalBufferExport&) = delete;

	~MetalBufferExport() noexcept
	{
		if (!capsule)
			return;
		py::gil_scoped_acquire GIL;
		PyObject* incomingType = nullptr;
		PyObject* incomingValue = nullptr;
		PyObject* incomingTraceback = nullptr;
		PyErr_Fetch(&incomingType, &incomingValue, &incomingTraceback);
		PyObject* raw = capsule.ptr();
		if (PyCapsule_IsValid(raw, "dltensor"))
		{
			auto* managed = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(raw, "dltensor"));
			if (PyCapsule_SetName(raw, "used_dltensor") == 0 && managed && managed->deleter)
			{
				try { managed->deleter(managed); }
				catch (const std::exception& error)
				{
					PyErr_SetString(PyExc_RuntimeError, error.what());
					PyErr_WriteUnraisable(raw);
				}
				catch (...)
				{
					PyErr_SetString(PyExc_RuntimeError, "Metal DLPack deleter threw an unknown exception");
					PyErr_WriteUnraisable(raw);
				}
			}
		}
		else if (PyCapsule_IsValid(raw, "dltensor_versioned"))
		{
			auto* managed = static_cast<DLManagedTensorVersioned*>(
				PyCapsule_GetPointer(raw, "dltensor_versioned"));
			if (PyCapsule_SetName(raw, "used_dltensor_versioned") == 0 && managed && managed->deleter)
			{
				try { managed->deleter(managed); }
				catch (const std::exception& error)
				{
					PyErr_SetString(PyExc_RuntimeError, error.what());
					PyErr_WriteUnraisable(raw);
				}
				catch (...)
				{
					PyErr_SetString(PyExc_RuntimeError, "Metal DLPack deleter threw an unknown exception");
					PyErr_WriteUnraisable(raw);
				}
			}
		}
		// Release the last Python reference while still holding the GIL.
		capsule = py::object();
		if (PyErr_Occurred())
			PyErr_WriteUnraisable(Py_None);
		PyErr_Restore(incomingType, incomingValue, incomingTraceback);
	}

	py::object capsule;
	std::uint64_t handle = 0;
	std::uint64_t offset = 0;
	std::uint64_t allocationSize = 0;
	TensorSpec spec;
	int deviceIndex = 0;
};

DType ParseDLPackDType(DLDataType dtype)
{
	constexpr std::array supported{DType::Float16, DType::Float32, DType::Float64,
		DType::BFloat16, DType::Int32, DType::Int64, DType::UInt8, DType::UInt32, DType::Bool};
	for (const auto candidate : supported)
	{
		const auto expected = ToDLPack(candidate);
		if (dtype.code == expected.code && dtype.bits == expected.bits && dtype.lanes == expected.lanes)
			return candidate;
	}
	throw py::value_error("Unsupported Metal tensor dtype");
}

std::unique_ptr<MetalBufferExport> ExportMetalBuffer(const BackendSelection& selection, py::object tensor)
{
	if (selection.backend != Backend::Metal)
		throw py::value_error("Metal tensor export requires a Metal backend selection");
	if (tensor.attr("__dlpack_device__")().cast<std::pair<int, int>>() !=
		std::pair<int, int>{kDLPackMetalDeviceType, selection.deviceIndex})
		throw py::value_error("Metal tensor export device does not match selected device");
	py::object capsule = tensor.attr("__dlpack__")();
	if (!PyCapsule_CheckExact(capsule.ptr()))
		throw py::value_error("Metal tensor export requires a DLPack capsule");
	const DLTensor* dlTensor = nullptr;
	if (!PyCapsule_IsValid(capsule.ptr(), "dltensor") &&
		!PyCapsule_IsValid(capsule.ptr(), "dltensor_versioned"))
		throw py::value_error("Metal tensor export requires a dltensor or dltensor_versioned capsule");
	// Take ownership before validation: any later failure must delete the managed tensor.
	auto exported = std::make_unique<MetalBufferExport>(std::move(capsule), 0, 0, 0,
		TensorSpec{}, selection.deviceIndex);
	if (PyCapsule_IsValid(exported->capsule.ptr(), "dltensor"))
		dlTensor = &static_cast<DLManagedTensor*>(
			PyCapsule_GetPointer(exported->capsule.ptr(), "dltensor"))->dl_tensor;
	else
	{
		auto* managed = static_cast<DLManagedTensorVersioned*>(
			PyCapsule_GetPointer(exported->capsule.ptr(), "dltensor_versioned"));
		if (managed->version.major != DLPACK_MAJOR_VERSION)
			throw py::value_error("Metal tensor export has incompatible DLPack major version");
		dlTensor = &managed->dl_tensor;
	}
	if (dlTensor->device.device_type != kDLMetal || dlTensor->device.device_id != selection.deviceIndex)
		throw py::value_error("Metal tensor export capsule device does not match selected device");
	if (dlTensor->ndim < 0 || dlTensor->ndim > 32 || (dlTensor->ndim && !dlTensor->shape))
		throw py::value_error("Metal tensor export has invalid shape");
	TensorSpec spec{{}, ParseDLPackDType(dlTensor->dtype)};
	if (dlTensor->ndim)
		spec.shape.assign(dlTensor->shape, dlTensor->shape + dlTensor->ndim);
	const auto strides = spec.Strides();
	for (int i = 0; dlTensor->strides && i < dlTensor->ndim; ++i)
		if (dlTensor->strides[i] != strides[i])
			throw py::value_error("Metal tensor export requires a contiguous tensor");
	const auto byteSize = spec.ByteSize();
	const auto handle = reinterpret_cast<std::uintptr_t>(dlTensor->data);
	if (!handle)
		throw py::value_error("Metal tensor export requires a nonzero buffer handle");
	const auto length = MetalBufferLength(handle);
	if (dlTensor->byte_offset > length || byteSize > length - dlTensor->byte_offset)
		throw py::value_error("Metal tensor export exceeds buffer length");
	exported->handle = handle;
	exported->offset = dlTensor->byte_offset;
	exported->allocationSize = length;
	exported->spec = std::move(spec);
	return exported;
}
#endif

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

#ifdef NEURUS_BRIDGE_WITH_METAL
	py::class_<MetalBufferExport>(module, "MetalBufferExport")
		.def_property_readonly("handle", [](const MetalBufferExport& value) { return value.handle; })
		.def_property_readonly("offset", [](const MetalBufferExport& value) { return value.offset; })
		.def_property_readonly("allocation_size", [](const MetalBufferExport& value) { return value.allocationSize; })
		.def_property_readonly("byte_size", [](const MetalBufferExport& value) { return value.spec.ByteSize(); })
		.def_property_readonly("shape", [](const MetalBufferExport& value) { return value.spec.shape; })
		.def_property_readonly("dtype", [](const MetalBufferExport& value) { return std::string(DTypeName(value.spec.dtype)); })
		.def_property_readonly("device_index", [](const MetalBufferExport& value) { return value.deviceIndex; });
#endif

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
#ifdef NEURUS_BRIDGE_WITH_METAL
		.def("export_metal_buffer", &ExportMetalBuffer, py::arg("tensor"),
			"Export a contiguous MPS tensor's retained MTLBuffer DLPack capsule.")
#endif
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
