# NeurusBridge

Independent tensor-storage and Vulkan/accelerator interoperability for neural
rendering. It provides a C++20 CPU buffer library, zero-copy DLPack exports,
and an optional Vulkan interop library. The optional CUDA Python extension
(Windows and Linux) selects an accelerator backend for a Vulkan device, exports
native handles from host-owned Vulkan allocations, imports them as accelerator
DLPack tensors, and owns the native handle lifetime.
It has no dependency on the Neurus source tree, LibTorch, or a Python pass
framework, and does not initialize an interpreter.

**Implemented:** aligned CPU buffers, checked tensor metadata, owned DLPack
leases (legacy and versioned), backend selection, Vulkan external-memory
extension/handle planning and export, handle-lifetime management, and CUDA imports on Windows and Linux. A Python extension exposes the same backend-neutral API.

**Not implemented in Bridge:** Vulkan image packing, external semaphores, Metal
imports, render-graph execution, or backward through the bridge. The host must
complete Vulkan writes before importing the accelerator view and complete
accelerator work before Vulkan reads it. Neurus owns that synchronization and
image packing.

## Native build (no Python, Torch or CUDA required)

```sh
cmake -S . -B build/native -DNEURUS_BRIDGE_BUILD_PYTHON=OFF
cmake --build build/native --config Release
ctest --test-dir build/native -C Release --output-on-failure
cmake --install build/native --config Release --prefix build/install
```

The optional Vulkan interop target uses the Vulkan C SDK headers and loader:

```sh
cmake -S . -B build/vulkan -DNEURUS_BRIDGE_BUILD_VULKAN=ON
cmake --build build/vulkan --config Release
```

On Linux with the LunarG SDK layout, `VULKAN_SDK/lib/VulkanLoader/lib/libvulkan.so`
is used when `FindVulkan` cannot locate the loader itself.

Consumers can use `add_subdirectory` or the installed package:

```cmake
find_package(NeurusBridge CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE NeurusBridge::Core)          # CPU/DLPack
target_link_libraries(my_target PRIVATE NeurusBridge::Vulkan)        # optional interop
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
```

The native bindings need Python development files and pybind11 to compile.
The selected virtual environment identifies its base CPython SDK. `torch` is
optional for consumers that use DLPack with PyTorch; it is not a build
dependency. Importing `neurus_bridge` does not import Torch.

CI runs the native build, installed CMake consumer, and Python package tests
on Windows, Linux and macOS with Python 3.10 and 3.12. It reports Python
line and branch coverage for each lane and requires at least 85% total coverage.
The native C++ code is verified by its
tests but does not yet have instrumented coverage reporting.

## DLPack connector

```python
import torch
from neurus_bridge import NeurusBridge
bridge = NeurusBridge()
positions = bridge.allocate((8, 8, 3), "float32")
tensor = torch.from_dlpack(positions)
tensor.fill_(1)
```

Neurus owns the Python `Pass`, `TensorSpec`, and `PassExecutor` in
`neurus.render.neural`. Bridge's C++ `TensorSpec` remains low-level storage
metadata; Bridge owns storage and DLPack interchange. For accelerator sharing,
`select_backend(preference, device_uuid)` chooses the backend and exposes its
`import_external_memory(...)` and `synchronize()` operations to Python callers.
Inputs are read-only **by convention**; PyTorch can still mutate their storage.

## Ownership and copies

- Each DLPack export has independent metadata and retains the allocation.
- Repeated exports share writable storage. A retained input view is not a snapshot.
- Capsules are single-consumption objects; request a fresh export each time.
- `copy=True` exports independent CPU storage. Cross-device exports are rejected.
- Exporting buffers to Torch does not copy. A consumer chooses when and where
  to copy model outputs.
- There is no implicit synchronization against concurrent host or GPU writers.
  Callers must serialize access. `neurus::bridge::ExternalBuffer` owns the
  exported native handle lifetime (opaque Win32 handle on Windows, opaque POSIX
  file descriptor on Linux); the host keeps the Vulkan allocation alive until
  all accelerator imports, DLPack consumers and GPU work complete.

See [architecture](docs/architecture.md), [roadmap](docs/roadmap.md), and the
[vendored DLPack provenance](third_party/dlpack/README.md).
