#include "neurus_bridge/Import.hpp"
#include "backends/metal/MetalProbe.hpp"
#include "platforms/Metal.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace neurus::bridge;

namespace {
void require(bool condition, const char* message)
{
	if (!condition) throw std::runtime_error(message);
}

template<class Exception, class Function>
void rejectsWithMessage(Function function, const char* message)
{
	try { function(); }
	catch (const Exception& error)
	{
		require(std::string_view(error.what()) == message, "Unexpected exception message");
		return;
	}
	throw std::runtime_error("Expected exception was not raised");
}

void checkMetalProbe()
{
	const auto registryIDs = platform::ListMetalDeviceRegistryIDs();
	DeviceUUID UUID{};
	for (std::size_t index = 0; index < registryIDs.size(); ++index)
	{
		std::array<std::uint8_t, 8> LUID{};
		for (std::size_t byte = 0; byte < LUID.size(); ++byte)
			LUID[byte] = static_cast<std::uint8_t>(registryIDs[index] >> (8 * (7 - byte)));
		require(backends::metal::FindDeviceIndex(LUID) == static_cast<int>(index),
			"Metal probe must decode registry IDs in big-endian order");
		const VulkanDeviceIdentity identity{UUID, LUID, true};
		require(SelectBackend(BackendPreference::Metal, identity) ==
			BackendSelection{Backend::Metal, static_cast<int>(index), UUID},
			"Metal selection must carry the matching device index and UUID");
		require(SelectBackend(BackendPreference::CPU, identity) ==
			BackendSelection{Backend::CPU, 0, UUID}, "CPU preference must ignore valid Metal LUID");
	}
	if (registryIDs.empty())
		require(!backends::metal::FindDeviceIndex({}), "Empty Metal device list must not match");
}
} // namespace

int main()
{
	try
	{
		checkMetalProbe();
		const BackendSelection metal{Backend::Metal, 0, {}};
		rejectsWithMessage<std::invalid_argument>([&]
		{
			ImportExternalMemory(metal, {ExternalMemoryKind::OpaqueHandle, 0, 4},
				{{1}, DType::Float32});
		}, "Metal external-memory import requires kind='metal'");
		try
		{
			ImportExternalMemory(metal, {ExternalMemoryKind::MetalBuffer, 0, 4},
				{{1}, DType::Float32});
			throw std::runtime_error("Zero Metal handle was accepted");
		}
		catch (const std::invalid_argument&) {}
		rejectsWithMessage<std::runtime_error>([&] { Synchronize(metal); },
			"Metal synchronization is owned by the MPS host; torch.mps.synchronize() must run before Vulkan access");
	}
	catch (const std::exception& error)
	{
		std::cerr << error.what() << '\n';
		return 1;
	}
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
