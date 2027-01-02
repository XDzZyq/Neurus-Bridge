#include "bindings/python/PythonBackend.hpp"
#include "neurus_bridge/Metal.hpp"
#include "neurus_bridge/TensorSpec.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace py = pybind11;
using namespace neurus::bridge;

namespace {
constexpr int kDLPackMetalDeviceType = static_cast<int>(kDLMetal);

class MetalBufferExport
{
public:
	MetalBufferExport(py::object ownedCapsule, void* managedTensor, bool isVersioned,
		std::uint64_t bufferHandle,
		std::uint64_t byteOffset, std::uint64_t allocationSize, TensorSpec tensorSpec, int deviceIndex)
		: capsule(std::move(ownedCapsule)), managed(managedTensor), versioned(isVersioned),
		  handle(bufferHandle), offset(byteOffset),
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
		if (managed)
		{
			try
			{
				if (versioned)
				{
					auto* tensor = static_cast<DLManagedTensorVersioned*>(managed);
					if (tensor->deleter) tensor->deleter(tensor);
				}
				else
				{
					auto* tensor = static_cast<DLManagedTensor*>(managed);
					if (tensor->deleter) tensor->deleter(tensor);
				}
			}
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
		// Release the last Python reference while still holding the GIL.
		capsule = py::object();
		if (PyErr_Occurred())
			PyErr_WriteUnraisable(Py_None);
		PyErr_Restore(incomingType, incomingValue, incomingTraceback);
	}

	py::object capsule;
	void* managed = nullptr;
	bool versioned = false;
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
	// Claim before validation. A used capsule cannot be consumed a second time.
	const bool versioned = PyCapsule_IsValid(capsule.ptr(), "dltensor_versioned");
	void* managed = PyCapsule_GetPointer(capsule.ptr(), versioned ? "dltensor_versioned" : "dltensor");
	if (!managed)
		throw py::value_error("Metal tensor export requires a valid DLPack capsule pointer");
	auto exported = std::make_unique<MetalBufferExport>(std::move(capsule), nullptr, versioned,
		0, 0, 0, TensorSpec{}, selection.deviceIndex);
	if (PyCapsule_SetName(exported->capsule.ptr(),
		versioned ? "used_dltensor_versioned" : "used_dltensor") != 0)
		throw py::error_already_set();
	// After renaming, the RAII owner must invoke the deleter even on validation failure.
	exported->managed = managed;
	if (!versioned)
		dlTensor = &static_cast<DLManagedTensor*>(managed)->dl_tensor;
	else
	{
		auto* versionedTensor = static_cast<DLManagedTensorVersioned*>(managed);
		if (versionedTensor->version.major != DLPACK_MAJOR_VERSION)
			throw py::value_error("Metal tensor export has incompatible DLPack major version");
		dlTensor = &versionedTensor->dl_tensor;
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

void BindMetalPython(py::module_& module, py::class_<BackendSelection>& selectionClass)
{
	py::class_<MetalBufferExport>(module, "MetalBufferExport")
		.def_property_readonly("handle", [](const MetalBufferExport& value) { return value.handle; })
		.def_property_readonly("offset", [](const MetalBufferExport& value) { return value.offset; })
		.def_property_readonly("allocation_size", [](const MetalBufferExport& value) { return value.allocationSize; })
		.def_property_readonly("byte_size", [](const MetalBufferExport& value) { return value.spec.ByteSize(); })
		.def_property_readonly("shape", [](const MetalBufferExport& value) { return value.spec.shape; })
		.def_property_readonly("dtype", [](const MetalBufferExport& value) { return std::string(DTypeName(value.spec.dtype)); })
		.def_property_readonly("device_index", [](const MetalBufferExport& value) { return value.deviceIndex; });
	selectionClass.def("export_metal_buffer", &ExportMetalBuffer, py::arg("tensor"),
		"Export a contiguous MPS tensor's retained MTLBuffer DLPack capsule.");
}

const bool registered = (neurus::bridge::python::RegisterPythonBackendBinder(&BindMetalPython), true);
} // namespace
