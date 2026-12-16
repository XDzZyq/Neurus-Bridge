#include "platforms/DynamicLibrary.hpp"

#include <Windows.h>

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
		FreeLibrary(static_cast<HMODULE>(m_handle));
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
			FreeLibrary(static_cast<HMODULE>(m_handle));
		m_handle = std::exchange(other.m_handle, nullptr);
	}
	return *this;
}

DynamicLibrary DynamicLibrary::Open(const char* name)
{
	if (!name)
		return DynamicLibrary(nullptr);
	return DynamicLibrary(LoadLibraryA(name));
}

void* DynamicLibrary::Symbol(const char* name) const
{
	if (!m_handle || !name)
		return nullptr;
	return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(m_handle), name));
}

DynamicLibrary::operator bool() const noexcept
{
	return m_handle != nullptr;
}

const char* CudaDriverLibraryName() noexcept
{
	return "nvcuda.dll";
}

}  // namespace neurus::bridge::platform
