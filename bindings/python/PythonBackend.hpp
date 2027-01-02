#pragma once

#include "neurus_bridge/Backend.hpp"

#include <pybind11/pybind11.h>

namespace neurus::bridge::python
{

using BackendBinder = void (*)(pybind11::module_& module,
	pybind11::class_<BackendSelection>& selectionClass);
void RegisterPythonBackendBinder(BackendBinder binder);
void RegisterPythonBackends(pybind11::module_& module,
	pybind11::class_<BackendSelection>& selectionClass);

}  // namespace neurus::bridge::python
