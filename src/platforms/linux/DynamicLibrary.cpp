#include "platforms/DynamicLibrary.hpp"

#include <dlfcn.h>

#include <utility>

namespace neurus::bridge::platform
{

DynamicLibrary::DynamicLibrary(void* handle)
	: m_handle(handle)
{
}

DynamicLibrary::~DynamicLibrary()
{
	if (m_handle)
		dlclose(m_handle);
}

DynamicLibrary::DynamicLibrary(DynamicLibrary&& other) noexcept
	: m_handle(std::exchange(other.m_handle, nullptr))
{
}

DynamicLibrary& DynamicLibrary::operator=(DynamicLibrary&& other) noexcept
{
	if (this != &other)
	{
		if (m_handle)
			dlclose(m_handle);
		m_handle = std::exchange(other.m_handle, nullptr);
	}
	return *this;
}

DynamicLibrary DynamicLibrary::Open(const char* name)
{
	if (!name)
		return DynamicLibrary(nullptr);
	return DynamicLibrary(dlopen(name, RTLD_LAZY | RTLD_LOCAL));
}

void* DynamicLibrary::Symbol(const char* name) const
{
	if (!m_handle || !name)
		return nullptr;
	return dlsym(m_handle, name);
}

DynamicLibrary::operator bool() const noexcept
{
	return m_handle != nullptr;
}

const char* CudaDriverLibraryName() noexcept
{
	return "libcuda.so.1";
}

}  // namespace neurus::bridge::platform
