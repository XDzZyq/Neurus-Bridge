import gc
import subprocess
import sys

import numpy as np
import pytest
import torch

from neurus_bridge import NeurusBridge


def test_native_import_does_not_import_torch():
    subprocess.run(
        [sys.executable, "-I", "-c", "import neurus_bridge, sys; assert 'torch' not in sys.modules"],
        check=True,
    )


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64", "bfloat16", "int32", "int64", "uint8", "bool"])
def test_dtype_roundtrip_and_independent_exports_share_storage(dtype):
    buffer = NeurusBridge().allocate((2, 3), dtype)
    first = torch.from_dlpack(buffer)
    second = torch.from_dlpack(buffer)
    assert first.dtype == getattr(torch, dtype)
    assert first.shape == (2, 3)
    assert first.data_ptr() == second.data_ptr()
    assert first.data_ptr() % 256 == 0
    first.fill_(1)
    assert torch.all(second == 1)


def test_consumer_keeps_storage_alive_without_bridge_or_buffer():
    bridge = NeurusBridge()
    buffer = bridge.allocate((17,))
    tensor = torch.from_dlpack(buffer)
    tensor.copy_(torch.arange(17))
    del buffer, bridge
    gc.collect()
    torch.testing.assert_close(tensor, torch.arange(17, dtype=torch.float32))


def test_consumed_and_unconsumed_capsule_lifetimes():
    buffer = NeurusBridge().allocate((4,))
    for _ in range(100):
        abandoned = buffer.__dlpack__()
        del abandoned
    capsule = buffer.__dlpack__()
    tensor = torch.from_dlpack(capsule)
    with pytest.raises((RuntimeError, ValueError)):
        torch.from_dlpack(capsule)
    del capsule, buffer
    gc.collect()
    tensor.fill_(3)
    assert tensor.sum().item() == 12


class VersionedProducer:
    def __init__(self, buffer, copy=False):
        self.buffer = buffer
        self.copy = copy

    def __dlpack_device__(self):
        return self.buffer.__dlpack_device__()

    def __dlpack__(self, **kwargs):
        return self.buffer.__dlpack__(max_version=(1, 0), copy=self.copy)


def test_versioned_capsules_and_copy_negotiation_with_numpy():
    buffer = NeurusBridge().allocate((3,))
    original = torch.from_dlpack(buffer)
    original.fill_(2)
    shared = np.from_dlpack(VersionedProducer(buffer))
    copied = np.from_dlpack(VersionedProducer(buffer, copy=True))
    original.fill_(7)
    np.testing.assert_array_equal(shared, [7, 7, 7])
    np.testing.assert_array_equal(copied, [2, 2, 2])


def test_export_rejects_wrong_device_and_stream():
    buffer = NeurusBridge().allocate((2,))
    with pytest.raises(BufferError, match="stream"):
        buffer.__dlpack__(stream=1)
    with pytest.raises(BufferError, match="cross-device"):
        buffer.__dlpack__(dl_device=(2, 0))
    with pytest.raises(TypeError, match="copy"):
        buffer.__dlpack__(copy="yes")
    with pytest.raises(ValueError, match="max_version"):
        buffer.__dlpack__(max_version=(-1, 0))


@pytest.mark.parametrize("shape", [(), (0,), (2, 0, 3)])
def test_scalar_and_empty(shape):
    tensor = torch.from_dlpack(NeurusBridge().allocate(shape))
    assert tuple(tensor.shape) == shape


def test_allocation_bounds():
    bridge = NeurusBridge()
    with pytest.raises(ValueError, match="nonnegative"):
        bridge.allocate((-1,))
    with pytest.raises(OverflowError):
        bridge.allocate((2**62, 4))
    with pytest.raises(ValueError, match="rank"):
        bridge.allocate((1,) * 33)
    with pytest.raises(ValueError, match="dtype"):
        bridge.allocate((1,), "complex64")


@pytest.mark.parametrize("native_cuda", [None, False, True])
def test_public_accelerator_exports_follow_native_extension(monkeypatch, native_cuda):
    import importlib.util
    from pathlib import Path
    from types import ModuleType

    import neurus_bridge

    native = ModuleType("neurus_bridge._native")
    native.NeurusBridge = NeurusBridge
    native.TensorBuffer = neurus_bridge.TensorBuffer
    native.BackendSelection = neurus_bridge.BackendSelection
    native.select_backend = lambda preference, uuid: None
    native.external_memory_backend = "cuda" if native_cuda else None
    if native_cuda:
        native.ExternalTensor = object
    monkeypatch.setitem(sys.modules, "neurus_bridge._native", native)

    spec = importlib.util.spec_from_file_location(
        "neurus_bridge", Path(neurus_bridge.__file__)
    )
    facade = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(facade)

    assert facade.external_memory_backend is ("cuda" if native_cuda else None)
    assert ("ExternalTensor" in facade.__all__) is (native_cuda is True)
    assert facade.select_backend is native.select_backend


def test_select_backend_prefers_explicit_cpu():
    from neurus_bridge import select_backend

    assert select_backend("cpu", bytes(16)) is None
