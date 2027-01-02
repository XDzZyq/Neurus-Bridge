#include "neurus_bridge/Import.hpp"

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace neurus::bridge;

int main()
{
	const TensorSpec spec{{std::numeric_limits<std::int64_t>::max(), 2}, DType::Float32};
	try
	{
		spec.ByteSize();
		std::cerr << "Expected Core tensor size overflow\n";
		return 1;
	}
	catch (const std::overflow_error&)
	{
	}

	const BackendSelection metal{Backend::Metal, 0, {}};
	const ExternalMemoryView view{ExternalMemoryKind::MetalBuffer, 1,
		std::numeric_limits<std::uint64_t>::max()};
	try
	{
		ImportExternalMemory(metal, view, spec);
	}
	catch (const std::invalid_argument&)
	{
		std::cout << "Metal import translates tensor size overflow before handle retention\n";
		return 0;
	}
	catch (const std::overflow_error&)
	{
		std::cerr << "Metal import propagated tensor size overflow\n";
		return 1;
	}
	std::cerr << "Expected Metal import to reject overflowing tensor size\n";
	return 1;
}
