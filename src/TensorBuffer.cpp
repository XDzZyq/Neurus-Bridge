#include "neurus_bridge/TensorBuffer.hpp"
#include "platforms/Allocation.hpp"

#include <cstring>
#include <utility>

namespace neurus::bridge {

struct TensorBuffer::Storage
{
	explicit Storage(TensorSpec description) : spec(std::move(description)), bytes(spec.ByteSize())
	{
		if (bytes != 0)
		{
			data.reset(platform::AllocateAligned(bytes));
			std::memset(data.get(), 0, bytes);
		}
	}

	TensorSpec spec;
	std::size_t bytes;
	std::unique_ptr<void, decltype(&platform::FreeAligned)> data{nullptr, platform::FreeAligned};
};

namespace {

template<class Managed>
struct Export
{
	explicit Export(TensorBuffer buffer)
		: lease(std::move(buffer)), shape(lease.Spec().shape), strides(lease.Spec().Strides())
	{
		managed.manager_ctx = this;
		managed.deleter = [](Managed* value) { delete static_cast<Export*>(value->manager_ctx); };
		managed.dl_tensor = {lease.Data(), {kDLCPU, 0}, static_cast<int32_t>(lease.Spec().shape.size()),
			ToDLPack(lease.Spec().dtype), shape.data(), strides.data(), 0};
	}

	TensorBuffer lease;
	std::vector<int64_t> shape;
	std::vector<int64_t> strides;
	Managed managed{};
};

} // namespace

TensorBuffer::TensorBuffer(TensorSpec spec) : m_storage(std::make_shared<Storage>(std::move(spec))) {}
const TensorSpec& TensorBuffer::Spec() const { return m_storage->spec; }
void* TensorBuffer::Data() const { return m_storage->data.get(); }
std::size_t TensorBuffer::ByteSize() const { return m_storage->bytes; }

TensorBuffer TensorBuffer::Clone() const
{
	TensorBuffer copy(Spec());
	if (ByteSize() != 0)
		std::memcpy(copy.Data(), Data(), ByteSize());
	return copy;
}

DLManagedTensor* TensorBuffer::ExportDLPack() const
{
	return &(new Export<DLManagedTensor>(*this))->managed;
}

DLManagedTensorVersioned* TensorBuffer::ExportDLPackVersioned(bool copied) const
{
	auto* result = new Export<DLManagedTensorVersioned>(*this);
	// Export the stable 1.0 contract; no 1.1-only dtype/flag behavior is used.
	result->managed.version = {1, 0};
	result->managed.flags = copied ? DLPACK_FLAG_BITMASK_IS_COPIED : 0;
	return &result->managed;
}

} // namespace neurus::bridge
