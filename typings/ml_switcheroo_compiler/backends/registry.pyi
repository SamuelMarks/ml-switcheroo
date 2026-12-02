"""Strict type stubs for `ml_switcheroo_compiler.backends.registry` (v0.0.4)."""

import typing
from collections.abc import Callable
from types import ModuleType

from ml_switcheroo_compiler.backends.base_generator import BaseGenerator
from ml_switcheroo_compiler.backends.typeclasses import HostOperand
from ml_switcheroo_ir import IRGraph

BackendName: typing.TypeAlias = typing.Literal[
  "jax",
  "torch",
  "pytorch",
  "mlx",
  "keras",
  "tensorflow",
  "numpy",
  "cupy",
  "dask",
  "pure_python",
  "llvm_cpp",
  "edge",
  "edge_onnx",
  "edge_stablehlo",
  "edge_wgsl",
  "edge_wasm",
  "edge_wasm_simd",
  "edge_webgl",
  "webgpu",
  "metal",
  "cuda",
  "rocm",
  "numba",
  "sparse",
  "sparse_coo",
  "dpnp",
  "awkward",
  "pyarrow_compute",
]

class COOTensor:
  """Sparse coordinate (COO) tensor descriptor used by sparse backend adapters.

  Attributes:
      shape: Logical dense shape tuple.
      ndim: Number of tensor dimensions.
      nnz: Number of stored non-zero entries.
  """

  shape: tuple[int, ...]
  ndim: int
  nnz: int

class BackendRegistry:
  """Static registry mapping backend target identifiers to `BaseGenerator` subclasses."""

  @classmethod
  def register(cls, name: BackendName | str, backend_class: type[BaseGenerator]) -> None:
    """Register `backend_class` under canonical target identifier `name`.

    Args:
        name: Target backend identifier string.
        backend_class: Concrete `BaseGenerator` subclass.
    """

  @classmethod
  def get(cls, name: BackendName | str) -> type[BaseGenerator]:
    """Resolve the registered `BaseGenerator` subclass for `name`.

    Args:
        name: Target backend identifier string.

    Returns:
        Registered `BaseGenerator` subclass.
    """

  @classmethod
  def get_all(cls) -> dict[str, type[BaseGenerator]]:
    """Return a copy of all registered `(name, backend_class)` bindings.

    Returns:
        Dictionary mapping backend names to `BaseGenerator` subclasses.
    """

  @classmethod
  def emit_stateful_class(
    cls,
    target_framework: str,
    graph: IRGraph,
    class_name: str = ...,
  ) -> str:
    """Emit a stateful OOP module class in `target_framework` from `graph`.

    Args:
        target_framework: Target framework identifier string.
        graph: Computation `IRGraph` to lower.
        class_name: Generated class identifier.

    Returns:
        Generated Python module source code string.
    """

  @classmethod
  def load_scoped_module(cls, module_name: str) -> ModuleType:
    """Import and return `module_name` within the backend's scoped loader.

    Args:
        module_name: Dotted Python module path.

    Returns:
        Loaded `ModuleType` instance.
    """

  @classmethod
  def try_load_optional_module(cls, module_name: str) -> ModuleType | HostOperand:
    """Attempt to import optional runtime `module_name`, returning `None` if unavailable.

    Args:
        module_name: Dotted Python module path.

    Returns:
        Loaded `ModuleType` or `None` when absent.
    """

  @classmethod
  def is_doc_or_test_runtime(cls) -> bool:
    """Return whether execution is running inside documentation or unit-test mode.

    Returns:
        True when running under Sphinx or pytest test harnesses.
    """

def get_active_backend() -> type[BaseGenerator]:
  """Return the currently active `BaseGenerator` backend class.

  Returns:
      Active `BaseGenerator` subclass.
  """

def register_backend(
  name: BackendName | str,
) -> Callable[[type[BaseGenerator]], type[BaseGenerator]]:
  """Class decorator registering a `BaseGenerator` subclass under `name`.

  Args:
      name: Target backend identifier string.

  Returns:
      Decorator preserving the `BaseGenerator` subclass.
  """

__all__ = [
  "BackendName",
  "BackendRegistry",
  "COOTensor",
  "get_active_backend",
  "register_backend",
]
