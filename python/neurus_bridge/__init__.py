"""Native DLPack storage connector."""

from ._native import NeurusBridge, TensorBuffer
try:
    from ._native import cuda_backend
except ImportError:
    cuda_backend = False

if cuda_backend:
    from ._native import CudaBuffer, cuda_device_for_uuid, import_cuda_memory

__all__ = ["NeurusBridge", "TensorBuffer", "cuda_backend"]
if cuda_backend:
    __all__ += ["CudaBuffer", "cuda_device_for_uuid", "import_cuda_memory"]
