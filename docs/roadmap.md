# Implementation milestones

1. **CPU DLPack foundation (implemented):** standalone native build and package,
   platform isolation, owner-retaining exports, normal nn.Module behavior,
   invocation validation, CPU model parity and install-consumer checks.
2. **Vulkan CPU staging (implemented in Neurus):** image copies, readback/upload,
   shader distribution and host completion dependency.
3. **CUDA shared buffers (implemented on Windows and Linux):** device UUID matching,
   capability probes, exportable dedicated Vulkan allocations, retained OS
   handles and CUDA DLPack imports. Bridge owns backend probing, handle export
   and lifetime, and the generic selection/import API; Neurus owns Vulkan
   allocations and submissions. Host waits serialize Vulkan and CUDA.
4. **Asynchronous synchronization:** external timelines, ownership transfers,
   submission segments, failed invocation recovery, generation/lease retirement.
5. **Neurus integration (implemented):** pin the independently published bridge under
   Neurus-Lib, prepare Python environment, publish neural definitions, integrate
   runtime nodes and expose authoring via Editor operations.
6. **Additional backends and optimization:** MPS staging/native-sharing research,
   bounded reusable frame slots, model preparation/reload and performance metrics.

Remaining GPU coverage includes resize/reload/removal/shutdown tests and
profiling. Training requires a separate backward-aware ownership and gradient
contract.
