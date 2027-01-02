# Build and Python development

## Native build (no Python, Torch or CUDA required)

```sh
cmake -S . -B build/native -DNEURUS_BRIDGE_BUILD_PYTHON=OFF
cmake --build build/native --config Release
ctest --test-dir build/native -C Release --output-on-failure
cmake --install build/native --config Release --prefix build/install
```

When `CUDAToolkit` is found on Windows or Linux, CMake also builds the optional
`neurus_bridge_cuda` target (`NeurusBridge::CUDA`); Core remains CUDA-free and
Vulkan-free. Core includes the CPU provider and registry; the optional CUDA
target supplies its UUID probe and provider when linked, without propagating
backend-specific compile definitions. The optional Vulkan external-transport target
(`NeurusBridge::Vulkan`) uses the Vulkan C SDK headers and loader:

```sh
cmake -S . -B build/vulkan -DNEURUS_BRIDGE_BUILD_VULKAN=ON
cmake --build build/vulkan --config Release
```

On Linux with the LunarG SDK layout, `VULKAN_SDK/lib/VulkanLoader/lib/libvulkan.so`
is used when `FindVulkan` cannot locate the loader itself.

On macOS, `NeurusBridge::Metal` is built independently of Vulkan and links the
Metal framework; it supplies the Metal probe and provider when linked. Core
remains Vulkan/Torch-free. With Vulkan enabled,
`NeurusBridge::Vulkan` requires a Vulkan SDK and a MoltenVK ICD exposing
`VK_EXT_external_memory_metal` and exportable/importable MTLBuffer transfer
memory. For example:

```sh
export VULKAN_SDK=/path/to/VulkanSDK/macOS
export MVK_CONFIG_USE_MTLHEAP=0  # required before Vulkan initialization on MoltenVK 1.4.1
cmake -S . -B build/native -DNEURUS_BRIDGE_BUILD_VULKAN=ON -DNEURUS_BRIDGE_BUILD_PYTHON=OFF
cmake --build build/native
VK_ICD_FILENAMES="$VULKAN_SDK/share/vulkan/icd.d/MoltenVK_icd.json" \
  ctest --test-dir build/native --output-on-failure
cmake --install build/native --prefix build/install
cmake -S tests/cmake_consumer -B build/consumer \
  -DCMAKE_PREFIX_PATH="$PWD/build/install"
cmake --build build/consumer
ctest --test-dir build/consumer --output-on-failure
```

MoltenVK 1.4.1's MTLHeap mode creates per-buffer resources distinct from the
allocation-wide MTLBuffer handle used for external memory. The host must set
`MVK_CONFIG_USE_MTLHEAP=0` (or `NEVER`, case-insensitive) **before Vulkan
initialization**. Bridge checks this declared environment precondition (not
the effective driver configuration); programmatic `vkSetMoltenVKConfigurationMVK`
alone is not recognized. Without it, Metal interop plans report no external
memory and direct import/export throws
`Metal/Vulkan external memory requires MVK_CONFIG_USE_MTLHEAP=0 before Vulkan initialization.`
CTest sets `0` for the positive `bridge_metal_interop` and `1` for the explicit
`bridge_metal_config_rejected` test. Both are expected to pass; the positive
test verifies Vulkan transfer and Metal GPU blits in both directions.

Consumers can use `add_subdirectory` or the installed package:

```cmake
find_package(NeurusBridge CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE NeurusBridge::Core)          # CPU/DLPack/services
target_link_libraries(my_target PRIVATE NeurusBridge::CUDA)          # optional CUDA imports
target_link_libraries(my_target PRIVATE NeurusBridge::Metal)         # Apple Metal imports
target_link_libraries(my_target PRIVATE NeurusBridge::Vulkan)        # optional transport
```

`NeurusBridge::CUDA` and `NeurusBridge::Metal` are interface targets that link
their backend archives with `WHOLE_ARCHIVE` so their providers register at
static initialization. Core probes only registered providers; linking Core
alone provides CPU selection and imports.

## Python development

Use an independent local environment, or select the consuming application's
environment explicitly. Do not create a second interpreter inside the host.
The examples below use Python 3.12; Python >=3.10 is declared supported.

```sh
uv venv --python 3.12
# Windows: .venv/Scripts/python.exe; Linux/macOS: .venv/bin/python
uv pip install --python .venv pybind11 scikit-build-core build pytest pytest-cov numpy
# Windows/Linux CPU test environment:
uv pip install --python .venv torch --index-url https://download.pytorch.org/whl/cpu
# On macOS install torch from the default package index instead.
uv pip install --python .venv --no-build-isolation --no-deps .
```

Run with that environment's Python:

```sh
python -m pytest --cov=neurus_bridge --cov-branch --cov-report=term-missing
```

The native bindings need Python development files and pybind11 to compile.
The selected virtual environment identifies its base CPython SDK. `torch` is
optional for consumers that use DLPack with PyTorch; it is not a build
dependency. Importing `neurus_bridge` does not import Torch.

CI runs the native build, installed CMake consumer, and Python package tests
on Windows, Linux and macOS with Python 3.10 and 3.12. It reports Python
line and branch coverage for each lane and requires at least 85% total coverage.
The native C++ code is verified by its
tests but does not yet have instrumented coverage reporting.
