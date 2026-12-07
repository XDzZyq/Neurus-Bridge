# Architecture and boundaries

The core library owns allocations and reference-counted storage leases. DLPack
exports retain a lease until their native deleter is called. The deleter never
calls Python. Exported shape/stride arrays are owned by each export. Consumers
must follow DLPack's exactly-once deletion and capsule-renaming contracts.

`src/platform/{win,linux,mac}` implements aligned host allocation. Its CMake file
selects one implementation; common source has no OS preprocessor branches.
Windows uses the matching aligned allocate/free pair; Linux/macOS use POSIX
allocation and free. Accelerator backend selection is a separate concern from
OS selection. Future backend directories are introduced with working code.

`bindings/python` only publishes native objects and DLPack capsules. It has no
Torch C++ dependency and owns no interpreter. `python/neurus_bridge` provides
optional Torch-specific pass contracts. The executor validates the module's
inputs and final hook-adjusted outputs, then publishes owned CPU buffers.

## Dependency ownership

| Component | Owns |
| --- | --- |
| NeurusBridge | Native storage, interop, package metadata, supported API contracts |
| Neurus-Lib (future integration) | Submodule revision and selected environment pins |
| Neurus (future integration) | Interpreter/device lifecycle, graph, Editor operations, submissions |

The library does not include Neurus headers, inspect a parent `.venv`, or create
global state. Native builds work with Python disabled. Python builds discover the
selected interpreter's development SDK and pybind11 through normal CMake package
discovery. Application builds must select the same interpreter used at runtime.

## Future GPU boundary

Probe required Vulkan extensions/features before device creation. The host lends
device/queue information; the bridge owns its shared allocations and imports.
The host remains the sole Vulkan submission authority. The bridge records pack,
release, acquire and unpack commands and describes external dependencies.

CUDA execution must use a matched device and explicit stream. DLPack stream
negotiation does not replace Vulkan/CUDA external semaphores. GPU resources must
survive both Python leases and completion of all Vulkan/CUDA users. Failed model
execution must never enqueue an unfulfillable wait in the Vulkan queue.

CPU staging eventually requires readback, a host wait, and upload. Metal/MPS
execution and native zero-copy Metal sharing are separate capabilities. None of
those paths is implemented by the current host-buffer allocator.
