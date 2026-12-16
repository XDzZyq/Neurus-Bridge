# Architecture and boundaries

The core library owns allocations and reference-counted storage leases. DLPack
exports retain a lease until their native deleter is called. The deleter never
calls Python. Exported shape/stride arrays are owned by each export. Consumers
must follow DLPack's exactly-once deletion and capsule-renaming contracts.

`src/platform/{win,linux,mac}` implements aligned host allocation and the
platform half of the optional Vulkan interop target. Its CMake file selects one
implementation; common source has no OS preprocessor branches. Windows and
Linux probe Vulkan external-buffer support, enable the backend's device
extension, export opaque native handles from host-owned Vulkan memory and close
them through the backend. Windows uses `VK_KHR_external_memory_win32` with an
opaque Win32 handle; Linux uses `VK_KHR_external_memory_fd` with an opaque POSIX
file descriptor. macOS provides POSIX host allocation and explicitly reports no
external memory interop. Accelerator backend selection is separate from OS
selection.

`neurus_bridge_vulkan` is an optional target requiring the Vulkan SDK. It uses
the raw Vulkan C API so the core stays Vulkan-free and other consumers do not
need a specific Vulkan-HPP version. `neurus::bridge::ExternalBuffer` takes the
host's `VkDevice` and `VkDeviceMemory`, generates the backend-selected native
handle lazily, and owns its lifetime. The host keeps the Vulkan allocation and
submission/synchronization ownership.

`bindings/python` publishes native objects, DLPack capsules and backend-neutral
selection/import calls. It has no Torch C++ dependency and owns no interpreter.
Neurus owns `Pass`, `TensorSpec` and `PassExecutor`; Bridge owns CPU storage,
accelerator backend selection, handle export/lifecycle and memory imports.

## Dependency ownership

| Component | Owns |
| --- | --- |
| NeurusBridge | Native storage, Vulkan/accelerator interop, handle lifecycle, package metadata, supported API contracts |
| Neurus-Lib | Submodule revision and selected environment pins |
| Neurus | Interpreter/device lifecycle, graph, Editor operations, submissions |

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
handle (Win32 handle on Windows, file descriptor on Linux), presents backend
DLPack tensors and owns the import/transfer API. The
host remains the sole Vulkan submission authority. The first GPU route uses host
completion waits between Vulkan and the accelerator. DLPack stream negotiation
does not replace external semaphores; external timeline waits/signals remain
future work. GPU resources survive Python leases and completion of all users.
Failed model execution never enqueues an unfulfillable wait in the Vulkan queue.

CPU staging in Neurus remains the fallback. Metal/MPS execution and native
zero-copy Metal sharing are separate future capabilities.
