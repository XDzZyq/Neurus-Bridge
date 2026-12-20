#pragma once

namespace neurus::bridge::platform
{

/// Owns a dynamically loaded shared library. Opening never throws; an invalid
/// library yields a false-valued instance.
class DynamicLibrary
{
public:
	static DynamicLibrary Open(const char* name);
	~DynamicLibrary();

	DynamicLibrary(const DynamicLibrary&) = delete;
	DynamicLibrary& operator=(const DynamicLibrary&) = delete;
	DynamicLibrary(DynamicLibrary&& other) noexcept;
	DynamicLibrary& operator=(DynamicLibrary&& other) noexcept;

	void* Symbol(const char* name) const;
	explicit operator bool() const noexcept;

private:
	explicit DynamicLibrary(void* handle);

	void* m_handle = nullptr;
};

/// Name of the CUDA driver shared library for this platform, or nullptr when
/// the platform has no CUDA driver.
const char* CUDADriverLibraryName() noexcept;

}  // namespace neurus::bridge::platform
