#include "platforms/Allocation.hpp"

#include <cstdlib>
#include <new>

namespace neurus::bridge::platform {

void* AllocateAligned(std::size_t bytes)
{
	void* pointer = nullptr;
	if (posix_memalign(&pointer, 256, bytes) != 0)
		throw std::bad_alloc();
	return pointer;
}

void FreeAligned(void* pointer) noexcept
{
	std::free(pointer);
}

} // namespace neurus::bridge::platform
