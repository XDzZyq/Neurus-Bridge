# NeurusBridge

Independent tensor-storage interoperability for neural rendering. This first
milestone provides a C++20 CPU buffer library, zero-copy DLPack exports, and a
Python `Pass(torch.nn.Module)` execution contract. It has no dependency on the
Neurus source tree or LibTorch and does not initialize an interpreter.

**Implemented:** aligned CPU buffers, checked tensor metadata, owned DLPack
leases (legacy and versioned), a Python extension, shape/dtype/device validation,
and a synchronous CPU inference example.

**Not implemented:** Vulkan images, image packing, CUDA/Metal imports, external
semaphores, GPU execution, render-graph integration, or backward through the
bridge. CPU buffers are the foundation for a future staging fallback, not yet a
Vulkan-to-CPU fallback. No zero-copy GPU capability is advertised.

## Native build (no Python, Torch, Vulkan or CUDA required)

```sh
cmake -S . -B build/native -DNEURUS_BRIDGE_BUILD_PYTHON=OFF
cmake --build build/native --config Release
ctest --test-dir build/native -C Release --output-on-failure
cmake --install build/native --config Release --prefix build/install
```

Consumers can use `add_subdirectory` or the installed package:

```cmake
find_package(NeurusBridge CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE NeurusBridge::Core)
```

## Python development

Use an independent local environment, or select the consuming application's
environment explicitly. Do not create a second interpreter inside the host.
The examples below use Python 3.12; Python >=3.10 is declared supported.

```sh
uv venv --python 3.12
# Windows: .venv/Scripts/python.exe; Linux/macOS: .venv/bin/python
uv pip install --python .venv pybind11 scikit-build-core build pytest pytest-cov numpy
# Windows/Linux CPU test environment:
uv pip install --python .venv torch --index-url https://download.pytorch.org/whl/cpu
# On macOS install torch from the default package index instead.
uv pip install --python .venv --no-build-isolation --no-deps .
```

Run with that environment's Python:

```sh
python -m pytest --cov=neurus_bridge --cov-branch --cov-report=term-missing
python examples/cpu_pass.py
```

The native bindings need Python development files and pybind11 to compile.
The selected virtual environment identifies its base CPython SDK. `torch` is an
optional runtime dependency (`neurus-bridge[torch]`), not a C++ build dependency.
The native package import does not import Torch. Install the appropriate Torch
distribution before using `Pass`, `TensorSpec`, or `PassExecutor`.

CI runs the native build, installed CMake consumer, Python package tests and
example on Windows, Linux and macOS with Python 3.10 and 3.12. It reports Python
line and branch coverage for each lane and requires at least 85% total coverage.
The native C++ code is verified by its
tests but does not yet have instrumented coverage reporting.

## Authoring a pass

```python
import torch
from torch import nn
from neurus_bridge import NeurusBridge, Pass, PassExecutor

class NeuralPass(Pass):
    def __init__(self):
        super().__init__()
        self.def_input("pos", shape=("H", "W", 3), dtype=torch.float32)
        self.def_output("deep_pos", like="pos")
        self.nn = nn.Sequential(nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, 3))

    def forward(self, pos):
        return self.nn(pos)

bridge = NeurusBridge()
positions = bridge.allocate((8, 8, 3), "float32")
torch.from_dlpack(positions).fill_(1)
executor = PassExecutor(NeuralPass().eval(), bridge)
outputs = executor.execute(pos=positions)
result = torch.from_dlpack(outputs["deep_pos"])
```

The executor calls the module, preserving forward hooks and normal parameter
registration. One output may return a tensor; multiple outputs return a mapping.
Symbols such as `H` are shared across an invocation and may change between calls.
Shape, dtype and device mismatches fail before publication. Dense noncontiguous
outputs are copied into contiguous bridge-owned storage.

The executor is inference-only and does not change `.train()`/`.eval()` mode.
The module itself remains usable as an ordinary `nn.Module` outside the executor.
Inputs are read-only **by convention**; PyTorch can still mutate their storage.

## Ownership and copies

- Each DLPack export has independent metadata and retains the allocation.
- Repeated exports share writable storage. A retained input view is not a snapshot.
- Capsules are single-consumption objects; request a fresh export each time.
- `copy=True` exports independent CPU storage. Cross-device exports are rejected.
- Exporting buffers to Torch does not copy. Publishing model outputs **does copy**
  into new bridge-owned CPU buffers. Each result remains valid after later calls.
- There is no implicit synchronization against concurrent host writers. Callers
  must serialize access. GPU completion-based retirement is a future contract.

See [architecture](docs/architecture.md), [roadmap](docs/roadmap.md), and the
[vendored DLPack provenance](third_party/dlpack/README.md).
