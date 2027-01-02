# Implementation milestones

1. **CPU DLPack foundation (implemented):** standalone native build and package,
   platform isolation, owner-retaining exports, normal nn.Module behavior,
   invocation validation, CPU model parity and install-consumer checks.
2. **Vulkan staging transport (implemented across Bridge and Neuru):** image and
   buffer copies, readback/upload, shader distribution and host completion
   dependency.
3. **External-memory services (implemented on Windows and Linux):** stateless
   backend selection (`SelectBackend`, `ResolveBackend` and Python `select_backend`), Vulkan
   interop planning (`QueryVulkanInterop`) and owning external transport
   buffers and pooling (`ExternalBuffer`, `ExternalBufferPool`) with CPU
   host-visible or CUDA dedicated device-local exportable storage, copy
   recording and internal-buffer barriers, explicit `ExternalMemoryKind` views,
   CPU host-pointer imports (`ExternalTensor::FromHostPointer`), and CUDA UUID
   matching, opaque-handle imports and synchronization in the optional
   `neurus_bridge_cuda` target. OS platforms and execution backends are
   orthogonal: the platform layer provides only OS primitives, generic CUDA
   import/sync/probe code has no OS branches, and there are no per-OS backend
   files. The earlier `NeuralExecution` executor API was removed from Bridge;
   Neurus owns neural execution. Neurus owns the Vulkan device, ordinary
   `VkImage`/`VkBuffer` resources, graph transitions and normal-resource
   barriers, command submission and host waits; Bridge owns external transport
   allocations, copy commands, internal-buffer barriers and pooling. Host waits
   serialize Vulkan and CUDA.
  4. **Metal/MPS buffer sharing (supported with host precondition):** Apple-only
     Metal backend, Vulkan LUID matching, bidirectional MTLBuffer import/export,
     DLPack byte-offset leases and host-driven synchronization. On MoltenVK 1.4.1
     the host sets `MVK_CONFIG_USE_MTLHEAP=0` (or `NEVER`) before Vulkan initialization;
     Bridge checks this declared environment precondition, not the effective
     configuration, and rejects interop otherwise. `vkSetMoltenVKConfigurationMVK`
     alone does not satisfy the guard. Native Vulkan-transfer/Metal-GPU-blit
     round-trips pass with heap use disabled. External `VkImage` binding and
     external semaphores remain unsupported.
 5. **Asynchronous synchronization:** external timelines, ownership transfers,
   submission segments, failed invocation recovery, generation/lease retirement.
 6. **Neurus integration (implemented):** pin the independently published bridge under
   Neurus-Lib, prepare Python environment, publish neural definitions, integrate
   runtime nodes and expose authoring via Editor operations.
 7. **Additional backends and optimization:** MPS staging/native-sharing compatibility,
   bounded reusable frame slots, model preparation/reload and performance metrics.

Remaining GPU coverage includes resize/reload/removal/shutdown tests and
profiling. Training requires a separate backward-aware ownership and gradient
contract.
