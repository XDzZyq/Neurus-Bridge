# NeurusBridge

![NeurusBridge overview](docs/neurus_bridge.png)

NeurusBridge is a Vulkan-PyTorch bidirectional GPU memory bridge for neural
rendering. It exchanges tensors between Vulkan and PyTorch through DLPack and
external memory behind one backend-neutral API that covers CPU, CUDA and future
accelerators.

## Features

- **Thin C++20 core with DLPack.** Storage, DLPack exports and stateless backend selection
  live in Core, with no Python, Torch, or CUDA dependency.
- **Optional accelerator targets.** CPU is built into Core; CUDA imports and
  Vulkan external transport are independent, optional targets behind the same
  API.
- **Platforms and backends stay orthogonal.** OS-specific code provides only OS
  primitives, while backend code is portable and kept in `src/backends/`.
- **Host-driven transport.** The host owns Vulkan resources, layout
  transitions, command submission and waits. Bridge owns transport buffer
  allocation and pooling, copy recording, internal-buffer barriers and
  external-memory handle lifetimes.
- **Explicit ownership and failure.** DLPack exports are zero-copy and retain
  allocation leases; callers decide when data is copied. Unsupported paths fail
  explicitly, and there is no implicit synchronization.
- **Python bindings mirror the native API** and exchange tensors with PyTorch
  only through DLPack. Torch is not a build dependency.

## Basic usage

Native build and test:

```sh
cmake -S . -B build/native -DNEURUS_BRIDGE_BUILD_PYTHON=OFF
cmake --build build/native --config Release
ctest --test-dir build/native -C Release --output-on-failure
```

CMake consumer:

```cmake
find_package(NeurusBridge CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE NeurusBridge::Core)
```

Python:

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

See [architecture](docs/architecture.md),
[build and Python development](docs/build.md),
[Python API](docs/python.md), and [roadmap](docs/roadmap.md) for details.
