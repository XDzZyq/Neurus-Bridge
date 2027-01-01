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
Vulkan-free. The optional Vulkan external-transport target
(`NeurusBridge::Vulkan`) uses the Vulkan C SDK headers and loader:

```sh
cmake -S . -B build/vulkan -DNEURUS_BRIDGE_BUILD_VULKAN=ON
cmake --build build/vulkan --config Release
```

On Linux with the LunarG SDK layout, `VULKAN_SDK/lib/VulkanLoader/lib/libvulkan.so`
is used when `FindVulkan` cannot locate the loader itself.

Consumers can use `add_subdirectory` or the installed package:

```cmake
find_package(NeurusBridge CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE NeurusBridge::Core)          # CPU/DLPack/services
target_link_libraries(my_target PRIVATE NeurusBridge::CUDA)          # optional CUDA imports
target_link_libraries(my_target PRIVATE NeurusBridge::Vulkan)        # optional transport
```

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
