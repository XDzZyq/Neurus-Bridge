#include "platforms/Metal.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CoreFoundation/CoreFoundation.h>

#include <algorithm>
#include <stdexcept>

namespace neurus::bridge::platform
{

std::vector<std::uint64_t> ListMetalDeviceRegistryIDs()
{
	std::vector<std::uint64_t> registryIDs;
	if (id<MTLDevice> device = MTLCreateSystemDefaultDevice())
		registryIDs.push_back(device.registryID);
	for (id<MTLDevice> device in MTLCopyAllDevices())
	{
		if (std::find(registryIDs.begin(), registryIDs.end(), device.registryID) == registryIDs.end())
			registryIDs.push_back(device.registryID);
	}
	return registryIDs;
}

MetalBufferInfo RetainMetalBuffer(std::uint64_t pointer)
{
	if (!pointer)
		throw std::invalid_argument("Metal buffer pointer is null");
	id object = (__bridge id)reinterpret_cast<void*>(pointer);
	if (![object conformsToProtocol:@protocol(MTLBuffer)])
		throw std::invalid_argument("Metal buffer pointer is not an MTLBuffer");
	id<MTLBuffer> buffer = (id<MTLBuffer>)object;
	MetalBufferInfo info{static_cast<std::uint64_t>(buffer.length), buffer.device.registryID};
	CFRetain((__bridge CFTypeRef)buffer);
	return info;
}

void ReleaseMetalBuffer(std::uint64_t pointer) noexcept
{
	if (pointer)
	{
		id object = (__bridge id)reinterpret_cast<void*>(pointer);
		CFRelease((__bridge CFTypeRef)object);
	}
}

}  // namespace neurus::bridge::platform
