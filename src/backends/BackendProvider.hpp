#pragma once

#include "neurus_bridge/Backend.hpp"
#include "neurus_bridge/ExternalMemory.hpp"
#include "neurus_bridge/ExternalTensor.hpp"

#include <optional>
#include <string_view>

namespace neurus::bridge::backends
{

class BackendProvider
{
public:
	virtual ~BackendProvider() = default;
	virtual Backend Kind() const noexcept = 0;
	virtual std::string_view Name() const noexcept = 0;
	virtual int ExternalMemoryPriority() const noexcept = 0;
	virtual std::optional<BackendSelection> FindDevice(const VulkanDeviceIdentity& identity) const = 0;
	virtual ExternalTensor Import(const ExternalMemoryView& view, TensorSpec spec, int device) const = 0;
	virtual void Synchronize(int device) const = 0;
};

bool RegisterBackendProvider(const BackendProvider& provider);
const BackendProvider* FindBackendProvider(Backend backend) noexcept;
std::string_view ExternalMemoryBackendName() noexcept;

}  // namespace neurus::bridge::backends
