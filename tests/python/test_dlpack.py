import gc
import ctypes
import subprocess
import sys

import numpy as np
import pytest
import torch

from neurus_bridge import (
    BackendSelection,
    ExternalTensor,
    NeurusBridge,
    external_memory_backend,
    select_backend,
)


def _cpu_selection():
    return select_backend("cpu", bytes(16))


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


def test_uint32_dtype_roundtrip_nbytes_and_dlpack():
    if not hasattr(torch, "uint32"):
        pytest.skip("torch.uint32 is unavailable")
    buffer = NeurusBridge().allocate((2, 3), "uint32")
    assert buffer.dtype == "uint32"
    assert buffer.nbytes == 24
    assert tuple(buffer.shape) == (2, 3)
    tensor = torch.from_dlpack(buffer)
    assert tensor.dtype == torch.uint32
    assert tuple(tensor.shape) == (2, 3)

    host = np.zeros((2, 3), dtype=np.uint32)
    external = _cpu_selection().import_external_memory(
        host.ctypes.data, host.nbytes, host.shape, "uint32", "host"
    )
    assert external.dtype == "uint32"
    assert external.nbytes == host.nbytes
    shared = torch.from_dlpack(external)
    assert shared.dtype == torch.uint32
    assert shared.data_ptr() == host.ctypes.data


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


@pytest.mark.parametrize("native_backend", ["cpu", "cuda", "metal"])
def test_public_accelerator_exports_follow_native_extension(monkeypatch, native_backend):
    import importlib.util
    from pathlib import Path
    from types import ModuleType

    import neurus_bridge

    native = ModuleType("neurus_bridge._native")
    native.NeurusBridge = NeurusBridge
    native.TensorBuffer = neurus_bridge.TensorBuffer
    native.BackendSelection = BackendSelection
    native.ExternalTensor = object
    native.select_backend = lambda preference, uuid, luid=None: None
    native.external_memory_backend = native_backend
    monkeypatch.setitem(sys.modules, "neurus_bridge._native", native)

    spec = importlib.util.spec_from_file_location(
        "neurus_bridge", Path(neurus_bridge.__file__)
    )
    facade = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(facade)

    assert facade.external_memory_backend == native_backend
    assert "ExternalTensor" in facade.__all__
    assert facade.ExternalTensor is object
    assert facade.select_backend is native.select_backend


def test_select_backend_prefers_explicit_cpu():
    selection = select_backend("cpu", bytes(16))
    assert isinstance(selection, BackendSelection)
    assert selection.name == "cpu"
    assert selection.device_index == 0
    selection.synchronize()


def test_select_backend_automatic_resolves_for_uuid():
    selection = select_backend("auto", bytes(16))
    assert selection is not None
    assert selection.name in {"cpu", "cuda"}
    if selection.name == "cpu":
        assert selection.device_index == 0
    selection.synchronize()


def test_select_backend_validates_preference_and_uuid():
    with pytest.raises(ValueError, match="preference"):
        select_backend("unknown", bytes(16))
    with pytest.raises(ValueError, match="16 bytes"):
        select_backend("cpu", bytes(15))
    with pytest.raises(ValueError, match="Vulkan device LUID must have 8 bytes"):
        select_backend("metal", bytes(16), luid=bytes(7))
    with pytest.raises(TypeError):
        select_backend("metal", bytes(16), luid=123)


def test_forced_metal_without_luid_is_unavailable():
    assert select_backend("metal", bytes(16)) is None


def _metal_selection():
    if sys.platform != "darwin" or not torch.backends.mps.is_available():
        pytest.skip("Metal/MPS is not available on this host")
    if external_memory_backend != "metal":
        assert external_memory_backend == "metal", "Metal target is missing on MPS-capable macOS"

    import ctypes
    import ctypes.util

    metal_path = ctypes.util.find_library("Metal")
    objc_path = ctypes.util.find_library("objc")
    if not metal_path or not objc_path:
        pytest.skip("Metal or Objective-C runtime is unavailable")
    metal = ctypes.CDLL(metal_path)
    objc = ctypes.CDLL(objc_path)
    metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
    device = metal.MTLCreateSystemDefaultDevice()
    if not device:
        pytest.skip("No default Metal device is available")
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    registry_selector = objc.sel_registerName(b"registryID")
    try:
        registry_id = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )(device, registry_selector)
    finally:
        core_foundation = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))
        core_foundation.CFRelease.argtypes = [ctypes.c_void_p]
        core_foundation.CFRelease.restype = None
        core_foundation.CFRelease(device)
    if not registry_id:
        pytest.skip("Metal device registry ID is unavailable")
    selection = select_backend("metal", bytes(16), luid=registry_id.to_bytes(8, "big"))
    assert selection is not None
    assert selection.name == "metal"
    assert selection.device_index == 0
    return selection


def test_metal_device_selection_when_available():
    _metal_selection()


def test_metal_buffer_export_properties_and_slice():
    selection = _metal_selection()
    tensor = torch.arange(16, dtype=torch.float32, device="mps")
    exported = selection.export_metal_buffer(tensor)
    assert exported.handle == tensor.data_ptr()
    assert exported.offset == 0
    assert exported.allocation_size >= 64
    assert exported.byte_size == 64
    assert exported.shape == [16]
    assert exported.dtype == "float32"
    assert exported.device_index == 0
    original_view = selection.import_external_memory(
        exported.handle, exported.allocation_size, exported.shape,
        exported.dtype, "metal", offset=exported.offset,
    )
    original_tensor = torch.from_dlpack(original_view)
    assert original_tensor.__dlpack_device__() == (8, 0)
    original_tensor.fill_(9)
    torch.mps.synchronize()
    assert torch.all(tensor == 9)
    del original_tensor, original_view, exported, tensor
    tensor = torch.arange(16, dtype=torch.float32, device="mps")

    sliced = tensor[4:12]
    sliced_export = selection.export_metal_buffer(sliced)
    assert sliced_export.offset + sliced_export.byte_size <= sliced_export.allocation_size
    imported = selection.import_external_memory(
        sliced_export.handle, sliced_export.allocation_size, sliced_export.shape,
        sliced_export.dtype, "metal", offset=sliced_export.offset,
    )
    torch.testing.assert_close(torch.from_dlpack(imported), sliced)


def test_metal_buffer_export_rejects_invalid_input():
    selection = _metal_selection()
    tensor = torch.arange(16, dtype=torch.float32, device="mps")
    with pytest.raises(ValueError, match="contiguous"):
        selection.export_metal_buffer(tensor.reshape(4, 4).t())
    with pytest.raises(ValueError, match="Metal"):
        _cpu_selection().export_metal_buffer(tensor)
    with pytest.raises(ValueError, match="device"):
        selection.export_metal_buffer(torch.arange(16))
    if getattr(torch.mps, "device_count", lambda: 1)() > 1:
        with pytest.raises(ValueError, match="device"):
            selection.export_metal_buffer(torch.arange(16, device="mps:1"))
    try:
        complex_tensor = torch.ones(4, dtype=torch.complex64, device="mps")
    except (RuntimeError, TypeError):
        pass  # This MPS runtime does not support complex64.
    else:
        with pytest.raises(ValueError, match="dtype"):
            selection.export_metal_buffer(complex_tensor)


def test_metal_buffer_export_lifetime_and_roundtrip():
    selection = _metal_selection()
    tensor = torch.arange(16, dtype=torch.float32, device="mps")
    exported = selection.export_metal_buffer(tensor)
    del tensor
    gc.collect()
    imported = selection.import_external_memory(
        exported.handle, exported.allocation_size, exported.shape,
        exported.dtype, "metal", offset=exported.offset,
    )
    view = torch.from_dlpack(imported)
    assert view.__dlpack_device__() == (8, 0)
    torch.testing.assert_close(view.cpu(), torch.arange(16, dtype=torch.float32))
    view.fill_(7)
    torch.mps.synchronize()
    assert torch.all(torch.from_dlpack(imported) == 7)
    del view, imported, exported
    gc.collect()
    for _ in range(50):
        tensor = torch.arange(16, dtype=torch.float32, device="mps")
        exported = selection.export_metal_buffer(tensor)
        del tensor, exported
    gc.collect()


def test_metal_buffer_export_versioned_capsule():
    selection = _metal_selection()
    tensor = torch.arange(4, device="mps", dtype=torch.float32)

    class VersionedMetalProducer:
        def __dlpack_device__(self):
            return tensor.__dlpack_device__()

        def __dlpack__(self):
            try:
                capsule = tensor.__dlpack__(max_version=(1, 0))
            except TypeError as error:
                pytest.skip(f"This PyTorch version does not support versioned MPS DLPack: {error}")
            capsule_api = ctypes.pythonapi.PyCapsule_GetName
            capsule_api.argtypes = [ctypes.py_object]
            capsule_api.restype = ctypes.c_char_p
            assert capsule_api(capsule) == b"dltensor_versioned"
            return capsule

    exported = selection.export_metal_buffer(VersionedMetalProducer())
    assert exported.byte_size == 16
    assert exported.handle == tensor.data_ptr()


@pytest.mark.parametrize("versioned", [False, True])
@pytest.mark.parametrize("invalid", [False, True])
def test_metal_buffer_export_deletes_capsule_once(versioned, invalid):
    selection = _metal_selection()
    tensor = torch.arange(4, device="mps", dtype=torch.float32)
    counter = []
    capsules = []

    class Device(ctypes.Structure):
        _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]

    class DType(ctypes.Structure):
        _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]

    class DLTensor(ctypes.Structure):
        _fields_ = [
            ("data", ctypes.c_void_p), ("device", Device), ("ndim", ctypes.c_int32),
            ("dtype", DType), ("shape", ctypes.POINTER(ctypes.c_int64)),
            ("strides", ctypes.POINTER(ctypes.c_int64)), ("byte_offset", ctypes.c_uint64),
        ]

    class Version(ctypes.Structure):
        _fields_ = [("major", ctypes.c_uint32), ("minor", ctypes.c_uint32)]

    deleter_type = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

    class LegacyManaged(ctypes.Structure):
        _fields_ = [("dl_tensor", DLTensor), ("manager_ctx", ctypes.c_void_p),
                    ("deleter", deleter_type)]

    class VersionedManaged(ctypes.Structure):
        _fields_ = [("version", Version), ("manager_ctx", ctypes.c_void_p),
                    ("deleter", deleter_type), ("flags", ctypes.c_uint64),
                    ("dl_tensor", DLTensor)]

    @deleter_type
    def counted_deleter(_managed):
        counter.append("deleted")

    shape = (ctypes.c_int64 * 1)(4)
    metadata = DLTensor(
        tensor.data_ptr(), Device(8, 0), 1, DType(2, 32, 1), shape, None, 0,
    )
    if versioned:
        managed = VersionedManaged(Version(999 if invalid else 1, 0), None,
                                   counted_deleter, 0, metadata)
        name = b"dltensor_versioned"
    else:
        if invalid:
            metadata.dtype.code = 5  # Unsupported complex dtype.
        managed = LegacyManaged(metadata, None, counted_deleter)
        name = b"dltensor"

    make_capsule = ctypes.pythonapi.PyCapsule_New
    make_capsule.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    make_capsule.restype = ctypes.py_object

    class Producer:
        def __dlpack_device__(self):
            return (8, 0)

        def __dlpack__(self):
            # Capsule name memory must outlive the capsule.
            capsule = make_capsule(ctypes.addressof(managed), name, None)
            assert ctypes.pythonapi.PyCapsule_IsValid(capsule, name) == 1
            capsules.append(capsule)
            return capsule

    ctypes.pythonapi.PyCapsule_IsValid.argtypes = [ctypes.py_object, ctypes.c_char_p]
    ctypes.pythonapi.PyCapsule_IsValid.restype = ctypes.c_int
    if invalid:
        with pytest.raises(ValueError, match="version|dtype"):
            selection.export_metal_buffer(Producer())
    else:
        exported = selection.export_metal_buffer(Producer())
        assert exported.handle == tensor.data_ptr()
        get_name = ctypes.pythonapi.PyCapsule_GetName
        get_name.argtypes = [ctypes.py_object]
        get_name.restype = ctypes.c_char_p
        assert get_name(capsules[0]) == b"used_" + name
        with pytest.raises((RuntimeError, ValueError)):
            torch.from_dlpack(capsules[0])

        class ReusedProducer:
            def __dlpack_device__(self):
                return (8, 0)

            def __dlpack__(self):
                return capsules[0]

        with pytest.raises(ValueError, match="capsule"):
            selection.export_metal_buffer(ReusedProducer())
        assert counter == []
        del exported
    gc.collect()
    assert counter == ["deleted"]
    get_name = ctypes.pythonapi.PyCapsule_GetName
    get_name.argtypes = [ctypes.py_object]
    get_name.restype = ctypes.c_char_p
    assert get_name(capsules[0]) == b"used_" + name


def test_forced_cuda_returns_none_only_when_unavailable():
    if external_memory_backend == "cpu":
        assert select_backend("cuda", bytes(16)) is None
    else:
        selection = select_backend("cuda", bytes(16))
        assert selection is None or selection.name == "cuda"


@pytest.mark.parametrize(
    ("numpy_dtype", "dtype_name"),
    [
        (np.float16, "float16"),
        (np.float32, "float32"),
        (np.float64, "float64"),
        (np.int32, "int32"),
        (np.int64, "int64"),
        (np.uint8, "uint8"),
        (np.bool_, "bool"),
    ],
)
def test_cpu_external_memory_import_wraps_host_pointer(numpy_dtype, dtype_name):
    host = np.arange(6).astype(numpy_dtype).reshape(2, 3)
    selection = _cpu_selection()
    tensor = selection.import_external_memory(
        host.ctypes.data, host.nbytes, host.shape, dtype_name, "host"
    )
    assert isinstance(tensor, ExternalTensor)
    assert tensor.backend == "cpu"
    assert tuple(tensor.shape) == (2, 3)
    assert tensor.dtype == dtype_name
    assert tensor.nbytes == host.nbytes
    assert tensor.__dlpack_device__() == (1, 0)
    torch_tensor = torch.from_dlpack(tensor)
    assert torch_tensor.dtype == getattr(torch, dtype_name)
    host[...] = 1
    torch.testing.assert_close(torch_tensor, torch.from_numpy(host.copy()))
    torch_tensor[...] = 0
    assert not host.any()


def test_cpu_external_memory_import_lifetime_is_non_owning():
    host = np.zeros((2, 3), dtype=np.float32)
    external = _cpu_selection().import_external_memory(
        host.ctypes.data, host.nbytes, (2, 3), "float32", "host"
    )
    for _ in range(50):
        abandoned = external.__dlpack__()
        del abandoned
    tensor = torch.from_dlpack(external)
    assert tensor.data_ptr() == host.ctypes.data
    host[1, 2] = 4.0
    assert tensor[1, 2].item() == 4.0
    capsule = external.__dlpack__()
    del external
    gc.collect()
    tensor2 = torch.from_dlpack(capsule)
    assert tensor2.data_ptr() == host.ctypes.data
    with pytest.raises((RuntimeError, ValueError)):
        torch.from_dlpack(capsule)
    del capsule, tensor, tensor2
    gc.collect()
    host[0, 0] = 11.0
    assert host[0, 0] == 11.0


def test_cpu_external_memory_versioned_export_with_numpy():
    host = np.zeros(4, dtype=np.float32)
    external = _cpu_selection().import_external_memory(
        host.ctypes.data, host.nbytes, (4,), "float32", "host"
    )
    shared = np.from_dlpack(VersionedProducer(external))
    host[:] = 6.0
    np.testing.assert_array_equal(shared, [6.0] * 4)


def test_external_export_validates_protocol_arguments():
    host = np.zeros(2, dtype=np.float32)
    external = _cpu_selection().import_external_memory(
        host.ctypes.data, host.nbytes, (2,), "float32", "host"
    )
    with pytest.raises(BufferError, match="stream"):
        external.__dlpack__(stream=1)
    with pytest.raises(BufferError, match="devices"):
        external.__dlpack__(dl_device=(2, 0))
    with pytest.raises(BufferError, match="copy"):
        external.__dlpack__(copy=True)
    with pytest.raises(TypeError, match="copy"):
        external.__dlpack__(copy="yes")
    with pytest.raises(ValueError, match="max_version"):
        external.__dlpack__(max_version=(-1, 0))
    capsule = external.__dlpack__(dl_device=(1, 0))
    del capsule


def test_external_memory_import_validates_kind_and_bounds():
    host = np.zeros(4, dtype=np.float32)
    selection = _cpu_selection()
    assert selection.import_external_memory(
        host.ctypes.data, host.nbytes, (4,), "float32", "host", offset=0
    ).__dlpack_device__() == (1, 0)
    with pytest.raises(ValueError, match="kind"):
        selection.import_external_memory(host.ctypes.data, host.nbytes, (4,), "float32", "opaque")
    with pytest.raises(ValueError, match="CPU external-memory import requires kind='host'"):
        selection.import_external_memory(host.ctypes.data, host.nbytes, (4,), "float32", "metal")
    with pytest.raises((ValueError, RuntimeError), match="offset"):
        selection.import_external_memory(
            host.ctypes.data, host.nbytes, (3,), "float32", "host", offset=4
        )
    with pytest.raises(ValueError, match="kind"):
        selection.import_external_memory(host.ctypes.data, host.nbytes, (4,), "float32", "unknown")
    with pytest.raises(ValueError, match="pointer"):
        selection.import_external_memory(0, host.nbytes, (4,), "float32", "host")
    with pytest.raises(ValueError, match="size"):
        selection.import_external_memory(host.ctypes.data, 0, (4,), "float32", "host")
    with pytest.raises(ValueError, match="smaller"):
        selection.import_external_memory(host.ctypes.data, host.nbytes - 1, (4,), "float32", "host")
    with pytest.raises(ValueError, match="dtype"):
        selection.import_external_memory(host.ctypes.data, host.nbytes, (4,), "complex64", "host")
    with pytest.raises(ValueError, match="nonnegative"):
        selection.import_external_memory(host.ctypes.data, host.nbytes, (-1,), "float32", "host")
    with pytest.raises(ValueError):
        selection.import_external_memory(host.ctypes.data, 1 << 62, (2**62, 4), "float32", "host")
