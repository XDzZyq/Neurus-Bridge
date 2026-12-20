#include "platforms/Allocation.hpp"

#include <malloc.h>
#include <new>

namespace neurus::bridge::platform {

void* AllocateAligned(std::size_t bytes)
{
	void* pointer = _aligned_malloc(bytes, 256);
	if (!pointer)
		throw std::bad_alloc();
	return pointer;
}

void FreeAligned(void* pointer) noexcept
{
	_aligned_free(pointer);
}

} // namespace neurus::bridge::platform
