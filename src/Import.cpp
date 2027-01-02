#include "neurus_bridge/Import.hpp"

#include "backends/BackendProvider.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace neurus::bridge
{
namespace
{
	const backends::BackendProvider& Provider(const BackendSelection& selection)
	{
		ValidateBackendSelection(selection);
		if (const auto* provider = backends::FindBackendProvider(selection.backend))
			return *provider;
		std::string label(BackendName(selection.backend));
		if (label == "cpu") label = "CPU";
		if (label == "cuda") label = "CUDA";
		if (label == "metal") label = "Metal";
		throw std::runtime_error(label + " backend is not available in this build");
	}
}

ExternalTensor ImportExternalMemory(const BackendSelection& selection,
	const ExternalMemoryView& view, TensorSpec spec)
{
	return Provider(selection).Import(view, std::move(spec), selection.deviceIndex);
}

void Synchronize(const BackendSelection& selection)
{
	Provider(selection).Synchronize(selection.deviceIndex);
}

}  // namespace neurus::bridge
