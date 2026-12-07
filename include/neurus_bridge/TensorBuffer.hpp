#pragma once

#include "neurus_bridge/TensorSpec.hpp"

#include <memory>

namespace neurus::bridge {

/// Copyable storage lease. Every exported managed tensor owns another lease.
/// CPU only in this milestone: exports are writable aliases, not snapshots.
class TensorBuffer
{
public:
	explicit TensorBuffer(TensorSpec spec);
	const TensorSpec& Spec() const;
	void* Data() const;
	std::size_t ByteSize() const;
	TensorBuffer Clone() const;

	/// The consumer must invoke the returned object's deleter exactly once.
	DLManagedTensor* ExportDLPack() const;
	DLManagedTensorVersioned* ExportDLPackVersioned(bool copied = false) const;

private:
	struct Storage;
	std::shared_ptr<Storage> m_storage;
};

} // namespace neurus::bridge
