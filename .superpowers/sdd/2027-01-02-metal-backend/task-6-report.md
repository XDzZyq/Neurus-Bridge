# Task 6 report — Python Metal bindings

## Implemented

- Added optional 8-byte `luid` to Python backend selection, with explicit type/length validation and target-gated Metal probe; CUDA probing remains target-gated and resolution preserves CUDA-before-Metal priority.
- Exposed `"metal"` external memory kind and `offset=0` import argument; Metal DLPack device maps to `(8, device)`; preferred advertised external backend is Metal, then CUDA, then CPU.
- Updated Python tests for facade behavior, Metal selection using the default Metal device registry ID when available, invalid LUIDs, incompatible memory kinds, and CPU offset rejection. Live `MTLBuffer` offset/DLPack checks remain for Task 7.

## TDD and verification

- RED: after updating tests, installed pre-change extension with `VULKAN_SDK=/Users/xdzzyq/VulkanSDK/1.4.341.0/macOS /opt/homebrew/bin/uv pip install --python .venv --no-build-isolation --no-deps --reinstall .`; focused pytest (`.venv/bin/python -m pytest tests/python/test_dlpack.py -q -k 'forced_metal_without_luid or validates_preference_and_uuid or external_memory_import_validates_kind_and_bounds or metal_device_selection_when_available'`) gave **2 failed, 1 passed, 1 skipped**; failures were missing `luid` and `offset` parameters. A preliminary pytest attempt before installation failed collection because package was not installed.
- GREEN: same install after binding changes and focused pytest gave **4 passed, 34 deselected**.
- `.venv/bin/python -m pytest tests/python -q`: **38 passed** (after final small test change).
- `VULKAN_SDK=/Users/xdzzyq/VulkanSDK/1.4.341.0/macOS cmake -S . -B build/native -DNEURUS_BRIDGE_BUILD_PYTHON=OFF -DNEURUS_BRIDGE_BUILD_VULKAN=ON -DNEURUS_BRIDGE_BUILD_TESTS=ON && cmake --build build/native && VK_ICD_FILENAMES=/Users/xdzzyq/VulkanSDK/1.4.341.0/macOS/share/vulkan/icd.d/MoltenVK_icd.json ctest --test-dir build/native --output-on-failure`: **4/4 native tests passed**.
- `.venv/bin/python examples/cpu_pass.py`: **could not run**, `examples/` does not exist in this checkout.
- `git diff --check`: **passed**.

## Files changed

- `bindings/python/Module.cpp`
- `tests/python/test_dlpack.py`

## Self-review and concerns

- Inspected full diff; only task files staged for commit. Test uses a real Metal registry ID rather than a fabricated identity; live handle checks deferred to Task 7. Existing public positional calls retain their argument order.
- This checkout has no `examples/cpu_pass.py`; no CPU example verification was possible. Untracked Vulkan diagnostics and `docs/superpowers/` were left untouched.
