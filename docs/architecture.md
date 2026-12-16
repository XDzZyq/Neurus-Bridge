# Architecture and boundaries

The core library owns allocations, reference-counted storage leases and
stateless backend resolution. DLPack exports retain a lease until their native
deleter is called. The deleter never calls Python. Exported shape/stride arrays
are owned by each export. Consumers must follow DLPack's exactly-once deletion
and capsule-renaming contracts.

`Backend.hpp` defines `DeviceUuid`, `Backend`, `BackendPreference` and
`BackendSelection` (`deviceIndex = -1` for CPU). `ResolveBackend` is a pure
selection service: CPU preference resolves to CPU, Automatic resolves to the
supplied CUDA selection when present and CPU otherwise, and forced Cuda resolves
to the supplied CUDA selection or `std::nullopt`. `SelectBackend(preference,
deviceUuid)` is the stateless service that probes the platform layer's CUDA
driver for a matching device UUID and resolves the result through
`ResolveBackend`; the probe dynamically loads the driver (no CUDA runtime link
in Core, so it cannot shadow PyTorch's bundled runtime). Python `select_backend`
and C++ callers share this service.

`ExternalMemory.hpp` tags each `ExternalMemoryView` with an explicit
`ExternalMemoryKind` and `allocationSize`. `OpaqueHandle` describes an exported
accelerator OS handle (CUDA opaque fd or Win32 handle); `HostPointer` describes
mapped host-visible memory passed as a raw address. Imports validate the kind
against the selected backend, so a mismatched kind fails explicitly rather than
being interpreted as the wrong pointer type.

`ExternalTensor` in Core is a backend-neutral, Vulkan-free and CUDA-free DLPack
view. `ExternalTensor::FromHostPointer` validates a nonzero pointer, a nonzero
allocation size at least the contiguous tensor byte size with overflow checks,
and returns a CPU tensor with device `(kDLCPU, 0)`. Exporting retains the
optional lease; the deleter frees only the wrapper/lease and never the host
memory.

`src/platform/{win,linux,mac}` implements aligned host allocation and the
platform halves of the optional Vulkan and CUDA targets. Its CMake file selects
one implementation; common source has no OS preprocessor branches. Windows and
Linux probe Vulkan external-buffer support, enable the backend's device
extension, export opaque native handles from host-owned Vulkan memory and close
them through the backend. Windows uses `VK_KHR_external_memory_win32` with an
opaque Win32 handle; Linux uses `VK_KHR_external_memory_fd` with an opaque POSIX
file descriptor. macOS provides POSIX host allocation and explicitly reports no
external memory interop. Execution backends and OS platforms are separate
concerns.

`neurus_bridge_vulkan` is an optional target requiring the Vulkan SDK. It uses
the raw Vulkan C API so the core stays Vulkan-free and other consumers do not
need a specific Vulkan-HPP version. `neurus::bridge::ExternalBuffer` takes the
host's `VkDevice` and `VkDeviceMemory`, generates the backend-selected native
handle lazily, owns its lifetime, and exposes an `OpaqueHandle` view. The host
keeps the Vulkan allocation and submission/synchronization ownership.

`neurus_bridge_cuda` is an optional Windows/Linux target built when
`CUDAToolkit` is found, independent of the Core and Vulkan targets. It links
Core plus the CUDA runtime, matches the Vulkan UUID to a CUDA device through
`FindCudaBackend`, imports an opaque OS handle with `ImportCudaExternalMemory`
(duplicating the Linux file descriptor per import, importing the Win32 opaque
handle on Windows) and owns the `cudaExternalMemory_t`/mapped-buffer lease with
a destructor that frees on the importing CUDA device. `SynchronizeCudaDevice`
waits for queued CUDA work. Core stays completely CUDA-free; CPU selection and
host-pointer imports work without CUDA or Vulkan.

`bindings/python` publishes native objects, DLPack capsules and the stateless
selection/import calls. It has no Torch C++ dependency and owns no interpreter.
`BackendSelection.import_external_memory` requires an explicit `"opaque"` or
`"host"` kind, rejects mismatches, and exposes `ExternalTensor` in every build;
`synchronize()` is a no-op for CPU and synchronizes CUDA otherwise. Neurus owns
`Pass`, `TensorSpec` and `PassExecutor`; Bridge owns CPU storage, backend
resolution, handle export/lifecycle and memory imports. Bridge exposes no
executor interface.

## Dependency ownership

| Component | Owns |
| --- | --- |
| NeurusBridge Core | Native storage, DLPack exports, backend resolution, external-memory views, CPU host-pointer imports |
| NeurusBridge Cuda (optional) | CUDA UUID matching, opaque external-memory import lease, device synchronization |
| NeurusBridge Vulkan (optional) | Vulkan interop plan, exported buffer handle lifetime |
| Neurus-Lib | Submodule revision and selected environment pins |
| Neurus | Interpreter/device lifecycle, neural execution, graph, Editor operations, submissions |

The library does not include Neurus headers, inspect a parent `.venv`, or create
global state. Native builds work with Python disabled. Python builds discover the
selected interpreter's development SDK and pybind11 through normal CMake package
discovery. Application builds must select the same interpreter used at runtime.

## GPU boundary

Neurus-Bridge queries the Vulkan physical device for the backend it can provide
and returns the required device extensions and external-memory handle type.
Neurus enables those extensions, allocates dedicated device-local buffers with
the returned handle type, and records image pack/unpack commands. Neurus owns
the Vulkan allocations and submissions; Bridge owns the exported native handle
and its lifetime through `ExternalBuffer`.

Bridge matches the accelerator device by Vulkan UUID, imports each exported
opaque handle (Win32 handle on Windows, file descriptor on Linux), presents
backend DLPack tensors and owns the import/transfer API. CPU execution uses
host-visible buffers exposed as `HostPointer` views and wrapped by
`FromHostPointer` without requiring Vulkan external-memory extensions or CUDA.
The host remains the sole Vulkan submission authority. The first GPU route uses
host completion waits between Vulkan and the accelerator. DLPack stream
negotiation does not replace external semaphores; external timeline waits/signals
remain future work. GPU resources survive Python leases and completion of all
users. Failed model execution never enqueues an unfulfillable wait in the Vulkan
queue.

Metal/MPS execution and native zero-copy Metal sharing are separate future
capabilities.
