#include "bindings/python/PythonBackend.hpp"

#include <vector>

namespace neurus::bridge::python
{
namespace
{
	std::vector<BackendBinder>& Binders()
	{
		static std::vector<BackendBinder> binders;
		return binders;
	}
}

void RegisterPythonBackendBinder(BackendBinder binder)
{
	Binders().push_back(binder);
}

void RegisterPythonBackends(pybind11::module_& module,
	pybind11::class_<BackendSelection>& selectionClass)
{
	for (const auto binder : Binders())
		binder(module, selectionClass);
}

}  // namespace neurus::bridge::python
