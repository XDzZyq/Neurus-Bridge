# NeurusBridge development

NeurusBridge is an independently buildable C++20 library with optional Python
bindings. Read README.md and docs/architecture.md before extending its APIs.

- Keep Neurus, Qt, Editor and render-graph types out of this repository.
- Use DLPack for tensor interchange; no LibTorch dependency in native targets.
- OS-specific code belongs in src/platforms/win, mac or linux, selected by CMake;
  the platform layer exposes only OS primitives (allocation, native handles,
  dynamic libraries, Vulkan handle translation).
- Execution backends and OS platforms are separate concerns: generic backend
  code lives in src/backends or Core with no OS branches or per-OS files.
  CPU is the always-built backend in src/backends/cpu (compiled into Core);
  its `FindDeviceIndex` forces CPU device index 0. Backend targets are
  independent; a platform may build several backends at once (each adds itself
  to `NEURUS_BRIDGE_BACKEND_TARGETS`).
- The host owns Python initialization, the Vulkan device, ordinary
  `VkImage`/`VkBuffer` resources, graph barriers, command submission, host
  waits, and the `ExternalBufferPool` object with its drain/synchronize/clear
  lifecycle; Bridge owns backend selection, external transport buffer
  allocation/mapping/export, copy recording, internal-buffer barriers, pooled
  entry reuse/retirement, and accelerator imports.
- The optional Vulkan interop target owns `ExternalBuffer`/`ExternalBufferPool`
  and uses the raw Vulkan C API from the SDK; do not add Vulkan-HPP to Core or
  require Vulkan for CPU-only builds.
- Preserve explicit ownership through exports and asynchronous consumers.
- Unsupported paths must fail explicitly; do not advertise unimplemented GPU support.
- Use upper-case acronyms in all identifiers and file names (`CUDA`, `CPU`,
  `GPU`, `UUID`, `API`, `CLI`, `IPC`), including fields, locals and tests.
  Keep external SDK/API spellings verbatim (for example Vulkan-HPP
  `eDiscreteGpu` and CUDA driver symbol names such as `cuDeviceGetUuid`).
- Native code follows tabs, Allman braces, C++20 and RAII. Python follows PEP 8.
- Build and run relevant native and Python tests before proposing a commit.
- Only commit or push when the user has authorized it.

Native checks: configure/build with Python disabled, then CTest. For binding or
Python changes, build and install a wheel into the selected development venv,
run pytest and examples/cpu_pass.py. Verify installed CMake consumption when
changing exported native APIs or build/package metadata. Do not install into the
parent Neurus-Lib environment as part of standalone development.
