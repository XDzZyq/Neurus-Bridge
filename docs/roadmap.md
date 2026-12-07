# Implementation milestones

1. **CPU DLPack foundation (this change):** standalone native build and package,
   platform isolation, owner-retaining exports, normal nn.Module behavior,
   invocation validation, CPU model parity and install-consumer checks.
2. **Vulkan CPU staging:** borrowed image view and state contract, compute
   pack/unpack, shader distribution, readback/upload, host completion dependency.
3. **CUDA shared buffers:** device UUID matching, capability probes, exportable
   dedicated Vulkan allocations, OS handles, CUDA imports and matched streams.
4. **Asynchronous synchronization:** external timelines, ownership transfers,
   submission segments, failed invocation recovery, generation/lease retirement.
5. **Neurus integration:** pin the independently published bridge under
   Neurus-Lib, prepare Python environment, publish neural definitions, integrate
   runtime nodes and expose authoring via Editor operations.
6. **Additional backends and optimization:** MPS staging/native-sharing research,
   bounded reusable frame slots, model preparation/reload and performance metrics.

GPU acceptance requires a deterministic Vulkan-CUDA-Vulkan transform, model
parity, delayed execution, resize/reload/removal/shutdown tests, and profiler
evidence of no host copies on the claimed shared path. Training requires a
separate backward-aware ownership and gradient contract.
