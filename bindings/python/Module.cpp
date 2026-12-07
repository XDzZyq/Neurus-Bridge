#include "neurus_bridge/NeurusBridge.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace neurus::bridge;

namespace {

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

} // namespace

PYBIND11_MODULE(_native, module)
{
	module.doc() = "NeurusBridge native CPU storage and DLPack export; no interpreter ownership";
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
}
