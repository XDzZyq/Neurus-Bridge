# DLPack

Vendored unmodified `include/dlpack/dlpack.h` and `LICENSE` from
[dmlc/dlpack v1.1](https://github.com/dmlc/dlpack/tree/v1.1), commit
`3ea601bb413074c49a77c4ce3218bc08f8c4703c`.

The header is Apache-2.0 licensed; see LICENSE. Keeping this small ABI header in
the repository makes native builds offline-capable. NeurusBridge currently
exports legacy managed tensors or the versioned 1.0 contract.
