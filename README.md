# NeurusBridge

![NeurusBridge overview](docs/neurus_bridge.png)

Independent tensor-storage and Vulkan/accelerator interoperability for neural
rendering. It provides a C++20 CPU buffer library, zero-copy DLPack exports,
stateless backend-selection and Vulkan interop-planning services, an optional
Vulkan external-transport library, and optional CUDA import libraries. CPU and
CUDA external-memory imports share one Python API.
Bridge owns backend resolution, external transport buffer allocation/mapping/
export, copy recording and internal-buffer barriers, pooling, and
external-memory handle export and import lifetime; it never owns an executor, a
Python pass framework, a renderer, queue submissions or host waits. It has no
dependency on the Neurus source tree, LibTorch, or a Python pass framework, and
does not initialize an interpreter.

**Implemented:** aligned CPU buffers, checked tensor metadata, owned DLPack
leases (legacy and versioned), stateless backend selection (`SelectBackend`,
pure `ResolveBackend` and Python `select_backend`), Vulkan external-memory
extension/handle planning (`QueryVulkanInterop`), owning external transport
buffers and pooling (`ExternalBuffer`, `ExternalBufferPool`) with image/buffer
copy recording and internal-buffer barriers, explicit `ExternalMemoryKind`
views, CPU host-pointer imports, and CUDA opaque-handle imports on Windows and
Linux through the optional `neurus_bridge_cuda` target. `SelectBackend` probes
the CUDA driver through the platform dynamic-library primitive without linking
the CUDA runtime into Core. A Python extension exposes the same backend-neutral
API and supports CPU and CUDA selections plus `ExternalTensor` in every build.

OS platforms and execution backends are orthogonal: `src/platforms` provides
only OS primitives (aligned allocation, native handle preparation/closing,
dynamic library loading, Vulkan handle translation), while generic backend code
lives in `src/backends/` with no OS preprocessor branches and no per-OS backend
files. CPU is the always-built backend in `src/backends/cpu` (device index
`0`, compiled into Core); optional accelerator backends are independent targets,
such as `src/backends/cuda` behind `neurus_bridge_cuda`.

**Not implemented in Bridge:** external semaphores, Metal imports,
render-graph execution, command submission or host waits, backward through the
bridge, or any neural executor interface. Image and storage-buffer transport
stays copy-based: there is no external `VkImage` binding or CUDA image/mipmap
mapping. The former `NeuralExecution` executor API has been removed; Bridge is
stateless services plus per-allocation handle and transport-buffer ownership.
The host owns its normal Vulkan allocations, graph layout transitions and
normal-resource barriers, command submission, host completion waits, and the
pool drain/synchronize/clear lifecycle. The host must complete Vulkan writes before
importing the accelerator view and complete accelerator work before Vulkan
reads it.

## Native build (no Python, Torch or CUDA required)

```sh
cmake -S . -B build/native -DNEURUS_BRIDGE_BUILD_PYTHON=OFF
cmake --build build/native --config Release
ctest --test-dir build/native -C Release --output-on-failure
cmake --install build/native --config Release --prefix build/install
```

When `CUDAToolkit` is found on Windows or Linux, CMake also builds the optional
`neurus_bridge_cuda` target (`NeurusBridge::CUDA`); Core remains CUDA-free and
Vulkan-free. The optional Vulkan external-transport target
(`NeurusBridge::Vulkan`) uses the Vulkan C SDK headers and loader:

```sh
cmake -S . -B build/vulkan -DNEURUS_BRIDGE_BUILD_VULKAN=ON
cmake --build build/vulkan --config Release
```

On Linux with the LunarG SDK layout, `VULKAN_SDK/lib/VulkanLoader/lib/libvulkan.so`
is used when `FindVulkan` cannot locate the loader itself.

Consumers can use `add_subdirectory` or the installed package:

```cmake
find_package(NeurusBridge CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE NeurusBridge::Core)          # CPU/DLPack/services
target_link_libraries(my_target PRIVATE NeurusBridge::CUDA)          # optional CUDA imports
target_link_libraries(my_target PRIVATE NeurusBridge::Vulkan)        # optional transport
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

## Ownership and copies

- Each DLPack export has independent metadata and retains the allocation lease.
- Repeated exports share writable storage. A retained input view is not a snapshot.
- Capsules are single-consumption objects; request a fresh export each time.
- `copy=True` exports independent CPU storage for `TensorBuffer`. External-memory
  exports cannot copy; cross-device exports are rejected.
- Exporting buffers to Torch does not copy. A consumer chooses when and where
  to copy model outputs.
- CPU `ExternalTensor::FromHostPointer` validates a nonzero pointer, a nonzero
  allocation size no smaller than the contiguous tensor byte size (with overflow
  checks), and wraps the host pointer without taking ownership. Its deleter
  releases only the wrapper/lease, never the host memory.
- CUDA imports own a `cudaExternalMemory_t`/mapped-buffer lease and destroy it
  on the owning CUDA device. The platform native-handle primitive duplicates
  the opaque file descriptor on Linux and returns the borrowed Win32 handle on
  Windows. Bridge's `neurus::bridge::ExternalBuffer` owns the Vulkan transport
  allocation and exported native handle lifetime: CPU selections use mapped
  coherent host-visible transfer memory exposed as a `HostPointer` view, and
  CUDA selections use dedicated device-local exportable transfer memory
  exposed as an `OpaqueHandle` view (opaque Win32 handle on Windows, opaque
  POSIX file descriptor on Linux). The host keeps buffer leases alive until all
  accelerator imports, DLPack consumers and GPU work complete, and clears the
  `ExternalBufferPool` only after draining frames and synchronizing imports.
- There is no implicit synchronization against concurrent host or GPU writers.
  Callers must serialize access.

See [architecture](docs/architecture.md), [roadmap](docs/roadmap.md), and the
[vendored DLPack provenance](third_party/dlpack/README.md).
