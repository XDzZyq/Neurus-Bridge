# Python API

```python
import numpy as np
import torch
from neurus_bridge import NeurusBridge, select_backend
bridge = NeurusBridge()
positions = bridge.allocate((8, 8, 3), "float32")
tensor = torch.from_dlpack(positions)
tensor.fill_(1)

host = np.zeros((8, 8, 3), dtype=np.float32)
selection = select_backend("cpu", bytes(16))
external = selection.import_external_memory(
    host.ctypes.data, host.nbytes, host.shape, "float32", "host"
)
```

Neurus owns the Python `Pass`, `TensorSpec`, and `PassExecutor` in
`neurus.render.neural`. Bridge's C++ `TensorSpec` remains low-level storage
metadata; Bridge owns storage, DLPack interchange, stateless backend resolution
and external-memory imports. `select_backend(preference, device_uuid,
luid=None)` resolves
to a `BackendSelection`: CPU preference always selects CPU; automatic selects
CUDA when available for the UUID, then Metal when a valid eight-byte Vulkan LUID
matches a Metal registry ID, and otherwise CPU; forced CUDA/Metal returns `None`
when its provider is not linked or no matching device is available. `import_external_memory(...)`
takes an explicit `kind`: `"host"` wraps a non-owning host pointer for a CPU
selection, `"opaque"` imports an exported OS handle for a CUDA selection, and
`"metal"` imports an MTLBuffer pointer for a Metal selection. The optional
`offset` (bytes) is supported only for Metal and must fit within the allocation.
A kind/backend mismatch fails explicitly. `synchronize()` is a no-op for CPU and
synchronizes the CUDA device otherwise; Metal deliberately raises
`RuntimeError`: the MPS owner must call `torch.mps.synchronize()` before Vulkan
reads. `external_memory_backend` reports the highest-priority registered
provider (Metal > CUDA > CPU): `"metal"` on macOS with the Metal target linked,
`"cuda"` when only CUDA is linked, and `"cpu"` otherwise.
Inputs are read-only **by convention**; PyTorch can still mutate their storage.

`ExternalTensor` is exposed in every build. CPU selection and CPU host-pointer
import work in CUDA-free builds. Its `__dlpack_device__` returns `(1, 0)` for
CPU, `(2, device)` for CUDA and `(8, device)` for Metal; CPU exports reject
`stream != None`, `copy=True` and foreign `dl_device`.

On macOS with the Metal target linked,
`selection.export_metal_buffer(tensor)` yields a `MetalBufferExport` containing
the borrowed MTLBuffer `handle`, `allocation_size` and `offset` for an MPS tensor. Keep the
export and tensor alive until Vulkan copies and all DLPack consumers finish;
the native view uses `kind="metal"`. The host must wait for its Vulkan queue
before consuming the exported MTLBuffer in MPS. On MoltenVK 1.4.1 set
`MVK_CONFIG_USE_MTLHEAP=0` (or case-insensitive `NEVER`) in the process
environment **before Vulkan initialization**. Otherwise Bridge rejects Metal
Vulkan external memory (rather than advertising working interop) with
`Metal/Vulkan external memory requires MVK_CONFIG_USE_MTLHEAP=0 before Vulkan initialization.`
This checks the declared environment precondition, not the effective driver
setting; programmatic `vkSetMoltenVKConfigurationMVK` alone does not satisfy it.
With the precondition and host synchronization, bidirectional MTLBuffer sharing
is verified by native Vulkan transfer and Metal GPU blit tests.

See [architecture](architecture.md) for ownership and copy semantics.
