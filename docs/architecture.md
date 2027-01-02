# Architecture and boundaries

## Current scope

**Implemented:** aligned CPU buffers, checked tensor metadata, owned DLPack
leases (legacy and versioned), stateless backend selection (`SelectBackend`,
pure `ResolveBackend` and Python `select_backend`), Vulkan external-memory
extension/handle planning (`QueryVulkanInterop`), owning external transport
buffers and pooling (`ExternalBuffer`, `ExternalBufferPool`) with image/buffer
copy recording and internal-buffer barriers, explicit `ExternalMemoryKind`
views, CPU host-pointer imports, CUDA opaque-handle imports on Windows and
Linux through the optional `neurus_bridge_cuda` target, and Metal MTLBuffer
imports on macOS through `neurus_bridge_metal`. `SelectBackend` probes only
registered backend providers. Core contains no CUDA/Metal probes or
backend-specific compile definitions. A Python extension exposes the same backend-neutral
API and supports CPU, CUDA and Metal selections plus `ExternalTensor` in every build.

OS platforms and execution backends are orthogonal: `src/platforms` provides
only OS primitives (aligned allocation, native handle preparation/closing,
dynamic library loading, Vulkan handle translation), while generic backend code
lives in `src/backends/` with no OS preprocessor branches and no per-OS backend
files. CPU is the always-built backend in `src/backends/cpu` (device index
`0`, compiled into Core); optional accelerator backends are independent targets,
such as `src/backends/cuda` behind `neurus_bridge_cuda`.

**Not implemented in Bridge:** external semaphores, external `VkImage` binding,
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

## Core boundaries

The core library owns allocations, reference-counted storage leases, the
backend provider registry and stateless backend resolution. Core contains no
CUDA/Metal probes or backend-specific preprocessor branches. DLPack exports retain a lease until their native
deleter is called. The deleter never calls Python. Exported shape/stride arrays
are owned by each export. Consumers must follow DLPack's exactly-once deletion
and capsule-renaming contracts.

`Backend.hpp` defines `DeviceUUID`, `VulkanDeviceIdentity` (UUID, LUID and
`luidValid`), `Backend` (CPU, CUDA, Metal), `BackendPreference` (Automatic, CPU,
CUDA, Metal) and
`BackendSelection` (`deviceIndex = 0` for CPU). `ResolveBackend` is a pure
selection service: CPU preference resolves to CPU, Automatic prefers a supplied
CUDA selection, then Metal, then CPU, and forced CUDA or Metal resolves to its
matching selection or `std::nullopt`. `SelectBackend(preference,
VulkanDeviceIdentity)` probes only registered providers: Automatic tries CUDA
by UUID, then Metal by valid Vulkan LUID/Metal registry ID, then CPU. Forced
CUDA/Metal returns `std::nullopt` when its provider is not linked or its device
is absent; CPU is always available. The UUID-only overload cannot select Metal.
The CUDA target's `src/backends/cuda/CUDAProbe.cpp` dynamically loads the
driver; Core does not link the CUDA runtime or probe the driver itself.
Python `select_backend` and C++ callers share this
service. `Backend.hpp` also exposes `TryParseBackendPreference`, the
non-throwing parser behind `ParseBackendPreference` (`auto` or empty resolves to
Automatic, `cpu`, `cuda` and `metal` map directly, anything else yields
`std::nullopt`), and `ValidateBackendSelection`, which accepts CPU with device
index `0` and CUDA/Metal with nonnegative device indices and throws
`std::invalid_argument` otherwise.
`BackendSelection` has defaulted equality over backend, device index and device
UUID. `ImportExternalMemory` and `Synchronize` validate the selection first
before backend dispatch.

`ExternalMemory.hpp` tags each `ExternalMemoryView` with an explicit
`ExternalMemoryKind`, `allocationSize` and `offset`. `MetalBuffer` describes a
borrowed MTLBuffer pointer with a byte offset; `OpaqueHandle` describes an exported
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
CUDA's UUID probe lives in `src/backends/cuda/CUDAProbe.cpp`, and Metal's
registry-ID probe lives in `src/backends/metal/MetalProbe.cpp`.

`Import.hpp` declares the shared C++ services `ImportExternalMemory(selection,
view, spec)` and `Synchronize(selection)` used by both C++ callers and the
Python binding. Their Core implementations validate the selection first, then
dispatch kind/offset validation and operations through the provider registry in
`src/backends/BackendProvider.hpp`. The built-in CPU provider
(`src/backends/cpu/Provider.cpp`, priority `"cpu"`) wraps host pointers,
validates kind/offset as before, and treats synchronization as a no-op. The
optional CUDA and Metal providers (`src/backends/{cuda,metal}/Provider.cpp`)
register by static initialization. CUDA accepts opaque handles at zero offset;
Metal accepts `MetalBuffer` and passes its offset to the Metal backend.
Mismatched kinds are rejected explicitly. Without a linked accelerator
provider, these services throw `std::runtime_error` with
`CUDA backend is not available in this build` or
`Metal backend is not available in this build`, respectively. Metal
`Synchronize` throws the MPS-host synchronization message instead of
pretending to synchronize MPS. No backend-specific compile definitions are used.

`src/platforms` implements OS primitives only, selected by CMake: aligned host
allocation (`Allocation.{hpp,cpp}`), native handle classification, CUDA handle
preparation and handle closing (`NativeHandle.{hpp,cpp}`), dynamic library
loading (`DynamicLibrary.{hpp,cpp}`) and Vulkan external-memory handle
translation (`VulkanExternalMemory.{hpp,cpp}`). Common source has no OS
preprocessor branches, and the platform layer contains no device backend
algorithms. Windows and Linux report the platform Vulkan external-memory
extension name and handle type and export or close opaque native handles from
Bridge-owned external transport allocations: Windows uses
`VK_KHR_external_memory_win32` with an opaque Win32 handle; Linux uses
`VK_KHR_external_memory_fd` with an opaque POSIX file descriptor. macOS provides
POSIX host allocation, dynamic library loading, Metal buffer primitives and
`VK_EXT_external_memory_metal` MTLBuffer handle translation.

`neurus_bridge_vulkan` is an optional target requiring the Vulkan SDK. It uses
the raw Vulkan C API so the core stays Vulkan-free and other consumers do not
need a specific Vulkan-HPP version. `QueryVulkanInterop` is implemented once in
`src/VulkanInterop.cpp` from the platform-reported extension and handle type:
it enumerates device extensions, requires the platform extension and checks
transfer exportability for the platform handle type; the plan lists the
required device extensions and handle type without probing storage-buffer
usage. `neurus::bridge::ExternalBuffer` is an owning transport allocation:
CPU selections allocate mapped coherent host-visible transfer memory exposed
as a `HostPointer` view, while CUDA selections allocate dedicated device-local
exportable transfer memory exposed as an `OpaqueHandle` view and close the
exported handle on destruction. Path selection, memory type selection and
export live entirely inside `ExternalBuffer`. It records image-to-buffer,
buffer-to-buffer and buffer-to-image copies plus the barriers for its own
internal buffer into a caller-supplied command buffer, without submitting or
waiting. Image copies take an `ExternalImageCopyRegion` with fields
`{image, format, aspectMask, extent}` (defaults `VK_NULL_HANDLE`,
`VK_FORMAT_UNDEFINED`, `VK_IMAGE_ASPECT_COLOR_BIT`, `{0, 0}`).
`ExternalBuffer::RecordImageToBuffer` and `ExternalBuffer::RecordBufferToImage`
validate a non-null command buffer and image, nonzero extent, a supported format
whose exact extent × bytes-per-pixel product matches the buffer's `ByteSize()`,
and an aspect mask matching the format: depth aspect
(`VK_IMAGE_ASPECT_DEPTH_BIT`) for `VK_FORMAT_D32_SFLOAT` and color aspect
(`VK_IMAGE_ASPECT_COLOR_BIT`) for color formats. Supported formats are
`VK_FORMAT_R16G16B16A16_SFLOAT` (8 bytes per pixel),
`VK_FORMAT_R8G8B8A8_UNORM`/`VK_FORMAT_R8G8B8A8_SRGB` (4), `VK_FORMAT_R8_UNORM`
(1), and `VK_FORMAT_R32_UINT`/`VK_FORMAT_R32_SFLOAT`/`VK_FORMAT_D32_SFLOAT`
(4). Each copy records one tightly packed
`VkBufferImageCopy` (mip 0, base layer 0, one layer, zero buffer offset/row
length/image height) for the region's extent. The caller owns image layout: the
image must already be in `VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL` for
`RecordImageToBuffer` and `VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL` for
`RecordBufferToImage`; Bridge records no image barriers.
`neurus::bridge::ExternalBufferPool` owns keyed transport entries shared through
reference-counted leases, reuses matching key/size/selection entries with a
monotonic generation, and retains replaced entries until `Clear()`. The host
owns the `ExternalBufferPool` object and its clear lifecycle, ordinary
`VkImage`/`VkBuffer` resources, graph image layout transitions and
normal-resource barriers, command submission and host completion waits; Bridge
owns pooled entry reuse and retirement, and the host calls `Clear()` only after
draining frames and synchronizing accelerator imports.

`neurus_bridge_cuda` is an optional Windows/Linux target built when
`CUDAToolkit` is found, independent of the Core and Vulkan targets. It links
Core plus the CUDA runtime and contains its provider, UUID probe and generic CUDA backend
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

The optional `neurus_bridge_metal` target similarly owns its provider,
registry-ID probe, MTLBuffer export/import leases and Metal-specific Python
binding. The public `NeurusBridge::CUDA` and `NeurusBridge::Metal` CMake
targets are interface targets that pull their backend archives with
`WHOLE_ARCHIVE`, ensuring static provider registration runs when linked.

`bindings/python` publishes native objects, DLPack capsules and the stateless
selection/import calls. It has no Torch C++ dependency and owns no interpreter.
`bindings/python/Module.cpp` has no backend-specific preprocessor branches;
the generic `bindings/python/PythonBackend.hpp` hook registry lets
`src/backends/metal/PythonBinding.cpp` add `MetalBufferExport` and
`BackendSelection.export_metal_buffer`. `external_memory_backend` reflects
registered providers by priority (Metal > CUDA > CPU): `"metal"` on macOS
with Metal linked, `"cuda"` with only CUDA linked, and `"cpu"` otherwise.
`BackendSelection.import_external_memory` calls the shared `Import.hpp` service
and requires an explicit `"opaque"` or `"host"` kind, rejects mismatches, and
exposes `ExternalTensor` in every build; `synchronize()` is a no-op for CPU,
synchronizes CUDA, and throws for Metal (the MPS owner synchronizes instead).
Neurus owns `Pass`, `TensorSpec` and
`PassExecutor`; Bridge owns CPU storage, backend resolution, external
transport buffer allocation/export/lifetime and memory imports. Bridge exposes
no executor interface.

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

## Dependency ownership

| Component | Owns |
| --- | --- |
| NeurusBridge Core | Native storage, DLPack exports, backend resolution and provider registry, external-memory views, CPU provider and host-pointer imports |
| NeurusBridge CUDA (optional) | CUDA provider and UUID probe, opaque external-memory import lease, device synchronization |
| NeurusBridge Metal (optional) | Metal provider and registry-ID probe, MTLBuffer export/import leases, Metal Python binding |
| NeurusBridge Vulkan (optional) | Generic Vulkan interop plan, `ExternalBuffer`/`ExternalBufferPool` transport allocation/mapping/export, copy recording, internal-buffer barriers, pooled entry reuse/retirement |
| Neurus-Lib | Submodule revision and selected environment pins |
| Neurus | Interpreter/device lifecycle, neural execution, graph, Editor operations, normal Vulkan resources, submissions, host waits, `ExternalBufferPool` object ownership and pool drain/sync/clear |

The library does not include Neurus headers, inspect a parent `.venv`, or create
global state. Native builds work with Python disabled. Python builds discover the
selected interpreter's development SDK and pybind11 through normal CMake package
discovery. Application builds must select the same interpreter used at runtime.

## GPU boundary

Neurus-Bridge queries the Vulkan physical device for the backend it can provide
and returns the required device extensions and the external-memory handle type.
Neurus enables those extensions and owns its normal `VkImage` and `VkBuffer`
resources, graph layout transitions and normal-resource barriers, command
submission and host completion waits. Bridge owns the external transport
buffers and their path selection: CPU selections allocate mapped coherent
host-visible transfer buffers exposed as `HostPointer` views, while CUDA
selections allocate dedicated device-local exportable transfer buffers exposed
as `OpaqueHandle` views. Bridge records image-to-buffer, buffer-to-buffer and
buffer-to-image copies into Neuru's command buffer and owns the barriers for
its internal transport buffers. Neuru's graph sees only its normal image and
source-buffer accesses; every image and storage-buffer neural input/output is
copied through Bridge transport buffers, with no zero-copy SSBO or image path.

Bridge matches the accelerator device by Vulkan UUID, imports each exported
opaque handle (Win32 handle on Windows, file descriptor on Linux), presents
backend DLPack tensors and owns the import/transfer API. CPU execution uses
mapped host-visible transport buffers exposed as `HostPointer` views and
wrapped by `FromHostPointer` without requiring Vulkan external-memory
extensions or CUDA. Metal transport requires MoltenVK's
`VK_EXT_external_memory_metal` MTLBuffer export/import capability; the macOS
platform reports `Backend::Metal` and provides MTLBuffer retain/release, device
registry IDs and Vulkan handle translation. Metal selection matches the Vulkan
LUID to a Metal registry ID only when `luidValid`; CUDA matches UUID.
The Metal DLPack path exports `kDLMetal` with a byte offset and retains the
MTLBuffer through its consumer lease. For the reverse path, an MPS-owned
MTLBuffer can be imported into a Vulkan transport buffer with an offset for
copy recording. The host waits for Vulkan before MPS access and calls
`torch.mps.synchronize()` before Vulkan access; `Synchronize(Metal)` explicitly
throws rather than pretending to synchronize MPS.
On MoltenVK 1.4.1 the host must set `MVK_CONFIG_USE_MTLHEAP=0` (or `NEVER`,
case-insensitive) **before Vulkan initialization**. With MTLHeap enabled,
per-buffer GPU resources differ from the allocation-wide exported MTLBuffer.
`QueryVulkanInterop` still identifies Metal as the platform backend but returns
no external-memory capability, device extensions or handle type without this
declared precondition. Direct platform export/import throws
`Metal/Vulkan external memory requires MVK_CONFIG_USE_MTLHEAP=0 before Vulkan initialization.`
The guard checks the declared environment precondition, not the effective driver
configuration; `vkSetMoltenVKConfigurationMVK` alone is not recognized.

CUDA transport requires transfer-buffer exportability
(`externalMemory` plus a nonzero handle type); storage-buffer exportability is
not required. The host remains the sole Vulkan submission authority. The first
GPU route uses host completion waits between Vulkan and the accelerator. DLPack
stream negotiation does not replace external semaphores; external timeline
waits/signals remain future work. GPU resources survive Python leases and
completion of all users. Failed model execution never enqueues an unfulfillable
wait in the Vulkan queue.

With the precondition set, the native Apple M1/MoltenVK test verifies
bidirectional Vulkan transfers and Metal GPU blits through both exported and
imported MTLBuffers, including offset ranges and host waits. External `VkImage`
binding and external semaphores remain unsupported.

See [build and Python development](build.md), [Python API](python.md),
[roadmap](roadmap.md), and the
[vendored DLPack provenance](../third_party/dlpack/README.md).
