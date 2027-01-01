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
and external-memory imports. `select_backend(preference, device_uuid)` resolves
to a `BackendSelection`: CPU preference always selects CPU; automatic selects
CUDA when available for the UUID and otherwise CPU; forced CUDA returns `None`
only when no matching CUDA device is available. `import_external_memory(...)`
takes an explicit `kind`: `"host"` wraps a non-owning host pointer for a CPU
selection, and `"opaque"` imports an exported OS handle for a CUDA selection.
A kind/backend mismatch fails explicitly. `synchronize()` is a no-op for CPU and
synchronizes the CUDA device otherwise. `external_memory_backend` reports
`"cuda"` when the optional CUDA target is linked and `"cpu"` otherwise.
Inputs are read-only **by convention**; PyTorch can still mutate their storage.

`ExternalTensor` is exposed in every build. CPU selection and CPU host-pointer
import work in CUDA-free builds. Its `__dlpack_device__` returns `(1, 0)` for
CPU and `(2, device)` for CUDA; CPU exports reject `stream != None`, `copy=True`
and foreign `dl_device`.

See [architecture](architecture.md) for ownership and copy semantics.
