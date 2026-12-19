# Architecture and boundaries

The core library owns allocations, reference-counted storage leases and
stateless backend resolution. DLPack exports retain a lease until their native
deleter is called. The deleter never calls Python. Exported shape/stride arrays
are owned by each export. Consumers must follow DLPack's exactly-once deletion
and capsule-renaming contracts.

`Backend.hpp` defines `DeviceUUID`, `Backend`, `BackendPreference` and
`BackendSelection` (`deviceIndex = 0` for CPU). `ResolveBackend` is a pure
selection service: CPU preference resolves to CPU, Automatic resolves to the
supplied CUDA selection when present and CPU otherwise, and forced CUDA resolves
to the supplied CUDA selection or `std::nullopt`. `SelectBackend(preference,
deviceUUID)` is the stateless service that probes the CUDA driver for a
matching device UUID through the platform dynamic-library primitive and resolves
the result through `ResolveBackend`; the generic probe in `src/backends/cuda/CUDAProbe.cpp`
dynamically loads the driver (no CUDA runtime link in Core, so it cannot shadow
PyTorch's bundled runtime). Python `select_backend` and C++ callers share this
service.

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
memory. `TensorSpec` accepts the shared dense dtypes `float16`, `float32`,
`float64`, `bfloat16`, `int32`, `int64`, `uint8`, `uint32` and `bool`;
`DType::UInt32` maps to `(kDLUInt, 32, 1)` so `r32uint` neural ports travel
through DLPack without conversion. CPU is the always-built backend in
`src/backends/cpu`: its `FindDeviceIndex` returns the single CPU device index
`0`, its `ImportExternalMemory` implements host-pointer wrapping, and
`Synchronize` is a no-op. Every backend exposes the same internal probe shape;
CUDA's generic probe lives in `src/backends/cuda/CUDAProbe.{hpp,cpp}`.

`Import.hpp` publishes the shared C++ service `ImportExternalMemory(selection,
view, spec)` and `Synchronize(selection)` used by both C++ callers and the
Python binding. CPU imports wrap the host pointer; CUDA imports are compiled
when the optional CUDA target is linked (its target propagates
`NEURUS_BRIDGE_WITH_CUDA` publicly). A kind/backend mismatch is rejected
explicitly and builds without CUDA report CUDA selection unavailable.

`src/platforms` implements OS primitives only, selected by CMake: aligned host
allocation (`Allocation.{hpp,cpp}`), native handle classification, CUDA handle
preparation and handle closing (`NativeHandle.{hpp,cpp}`), dynamic library
loading (`DynamicLibrary.{hpp,cpp}`) and Vulkan external-memory handle
translation (`VulkanExternalMemory.{hpp,cpp}`). Common source has no OS
preprocessor branches, and the platform layer contains no device backend
algorithms. Windows and Linux report the platform Vulkan external-memory
extension name and handle type and export or close opaque native handles from
host-owned Vulkan memory: Windows uses `VK_KHR_external_memory_win32` with an
opaque Win32 handle; Linux uses `VK_KHR_external_memory_fd` with an opaque POSIX
file descriptor. macOS provides POSIX host allocation and dynamic library
loading and explicitly reports no external-memory interop.

`neurus_bridge_vulkan` is an optional target requiring the Vulkan SDK. It uses
the raw Vulkan C API so the core stays Vulkan-free and other consumers do not
need a specific Vulkan-HPP version. `QueryVulkanInterop` is implemented once in
`src/VulkanInterop.cpp` from the platform-reported extension and handle type:
it enumerates device extensions, requires the platform extension and checks
transfer exportability for the platform handle type. It separately probes
storage-buffer usage (`VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT`) and sets
`VulkanInteropPlan::storageBufferExternalMemory` only when that allocation is
exportable, so consumers can gate zero-copy storage-buffer import without
extending the plan; the plan still lists the required device extensions and
handle type. `neurus::bridge::ExternalBuffer` takes the host's `VkDevice` and
`VkDeviceMemory`, generates the backend-selected native handle lazily, owns its
lifetime, and exposes an `OpaqueHandle` view. The host keeps the Vulkan
allocation and submission/synchronization ownership.

`neurus_bridge_cuda` is an optional Windows/Linux target built when
`CUDAToolkit` is found, independent of the Core and Vulkan targets. It links
Core plus the CUDA runtime and contains the single generic CUDA backend
implementation in `src/backends/cuda/ExternalTensor.cpp`, which has no OS
branches. `FindCUDABackend` uses the same generic driver probe as
`SelectBackend`, and `ImportCUDAExternalMemory` asks
`platform::NativeHandle` to prepare and classify the import handle (duplicating
the Linux file descriptor per import, passing the borrowed Win32 opaque handle
on Windows). The import owns the `cudaExternalMemory_t`/mapped-buffer lease with
a destructor that frees on the importing CUDA device. `SynchronizeCUDADevice`
waits for queued CUDA work. Core stays completely CUDA-free; CPU selection and
host-pointer imports work without CUDA or Vulkan. Execution backends and OS
platforms are orthogonal: there are no per-OS backend files.

`bindings/python` publishes native objects, DLPack capsules and the stateless
selection/import calls. It has no Torch C++ dependency and owns no interpreter.
`BackendSelection.import_external_memory` calls the shared `Import.hpp` service
and requires an explicit `"opaque"` or `"host"` kind, rejects mismatches, and
exposes `ExternalTensor` in every build; `synchronize()` is a no-op for CPU and
synchronizes CUDA otherwise. Neurus owns `Pass`, `TensorSpec` and
`PassExecutor`; Bridge owns CPU storage, backend resolution, handle
export/lifetime and memory imports. Bridge exposes no executor interface.

## Dependency ownership

| Component | Owns |
| --- | --- |
| NeurusBridge Core | Native storage, DLPack exports, backend resolution, generic CUDA driver probe, external-memory views, CPU host-pointer imports |
| NeurusBridge CUDA (optional) | Generic CUDA UUID matching, opaque external-memory import lease, device synchronization |
| NeurusBridge Vulkan (optional) | Generic Vulkan interop plan, exported buffer handle lifetime |
| Neurus-Lib | Submodule revision and selected environment pins |
| Neurus | Interpreter/device lifecycle, neural execution, graph, Editor operations, submissions |

The library does not include Neurus headers, inspect a parent `.venv`, or create
global state. Native builds work with Python disabled. Python builds discover the
selected interpreter's development SDK and pybind11 through normal CMake package
discovery. Application builds must select the same interpreter used at runtime.

## GPU boundary

Neurus-Bridge queries the Vulkan physical device for the backend it can provide
and returns the required device extensions, the external-memory handle type and
storage-buffer exportability. Neurus enables those extensions, allocates
dedicated device-local buffers with the returned handle type, and records image
pack/unpack commands; exportable storage buffers use dedicated device-local
`eStorageBuffer | TransferSrc | TransferDst` allocations exposed as
`OpaqueHandle` views, while CPU host-visible storage buffers expose mapped
`HostPointer` views with no export handle. Neurus owns the Vulkan allocations
and submissions; Bridge owns the exported native handle and its lifetime through
`ExternalBuffer`.

Bridge matches the accelerator device by Vulkan UUID, imports each exported
opaque handle (Win32 handle on Windows, file descriptor on Linux), presents
backend DLPack tensors and owns the import/transfer API. CPU execution uses
host-visible buffers exposed as `HostPointer` views and wrapped by
`FromHostPointer` without requiring Vulkan external-memory extensions or CUDA.
The host remains the sole Vulkan submission authority. The first GPU route uses
host completion waits between Vulkan and the accelerator, including zero-copy
storage-buffer inputs whose exportability is gated by
`VulkanInteropPlan::storageBufferExternalMemory`. DLPack stream negotiation does
not replace external semaphores; external timeline waits/signals remain future
work. GPU resources survive Python leases and completion of all users. Failed
model execution never enqueues an unfulfillable wait in the Vulkan queue.

Metal/MPS execution and native zero-copy Metal sharing are separate future
capabilities.
