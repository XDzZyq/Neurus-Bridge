"""Native storage is usable without importing PyTorch; neural APIs load lazily."""

from ._native import NeurusBridge, TensorBuffer

__all__ = ["NeurusBridge", "TensorBuffer", "TensorSpec", "Pass", "PassExecutor"]


def __getattr__(name):
    if name in {"TensorSpec", "Pass", "PassExecutor"}:
        from .executor import PassExecutor
        from .pass_module import Pass
        from .specs import TensorSpec

        return {"TensorSpec": TensorSpec, "Pass": Pass, "PassExecutor": PassExecutor}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
