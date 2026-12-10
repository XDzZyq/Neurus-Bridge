# Architecture and boundaries

The core library owns allocations and reference-counted storage leases. DLPack
exports retain a lease until their native deleter is called. The deleter never
calls Python. Exported shape/stride arrays are owned by each export. Consumers
must follow DLPack's exactly-once deletion and capsule-renaming contracts.

`src/platform/{win,linux,mac}` implements aligned host allocation. Its CMake file
selects one implementation; common source has no OS preprocessor branches.
Windows also implements an optional CUDA import of dedicated Vulkan allocations
exported as opaque Win32 handles. Linux/macOS use POSIX host allocation and free.
Accelerator backend selection is separate from OS selection.

`bindings/python` publishes native objects and DLPack capsules. It has no Torch
C++ dependency and owns no interpreter. Neurus owns `Pass`, `TensorSpec` and
`PassExecutor`; Bridge owns CPU storage and optional CUDA memory imports.

## Dependency ownership

| Component | Owns |
| --- | --- |
| NeurusBridge | Native storage, interop, package metadata, supported API contracts |
| Neurus-Lib | Submodule revision and selected environment pins |
| Neurus | Interpreter/device lifecycle, graph, Editor operations, submissions |

The library does not include Neurus headers, inspect a parent `.venv`, or create
global state. Native builds work with Python disabled. Python builds discover the
selected interpreter's development SDK and pybind11 through normal CMake package
discovery. Application builds must select the same interpreter used at runtime.

## GPU boundary

Neurus probes Vulkan external-buffer support before device creation, allocates
dedicated device-local buffers, and records image pack/unpack commands. It owns
the Vulkan allocations and their exported handles. Bridge matches the CUDA
device by UUID, imports each handle, and presents a CUDA DLPack tensor. The host
remains the sole Vulkan submission authority.

The first GPU route uses host completion waits between Vulkan and CUDA. DLPack
stream negotiation does not replace Vulkan/CUDA external semaphores; external
timeline waits/signals remain future work. GPU resources survive Python leases
and completion of all Vulkan/CUDA users. Failed model execution never enqueues
an unfulfillable wait in the Vulkan queue.

CPU staging in Neurus remains the fallback. Metal/MPS execution and native
zero-copy Metal sharing are separate future capabilities.
