"""Native DLPack storage, accelerator interop and Vulkan bridge connector."""

from ._native import (
    BackendSelection,
    NeurusBridge,
    TensorBuffer,
    external_memory_backend,
    select_backend,
)

try:
    from ._native import ExternalTensor
except ImportError:
    ExternalTensor = None

__all__ = [
    "BackendSelection",
    "NeurusBridge",
    "TensorBuffer",
    "external_memory_backend",
    "select_backend",
]
if ExternalTensor is not None:
    __all__ += ["ExternalTensor"]
