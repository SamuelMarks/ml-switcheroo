"""Strict type stubs for `ml_switcheroo_compiler.tracing.tracer` (v0.0.4)."""

import typing
from collections.abc import Mapping, Sequence

from ml_switcheroo_compiler.core.errors import CompilerDomainError
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.tracing.state import global_tracing_state as global_tracing_state
from ml_switcheroo_ir import AcyclicSortedPhase, IRNode, LogicalGraph, ProvenGraph, Result, SymExpr, TensorSpec

ShapeDim: typing.TypeAlias = int | str | SymExpr

class OnDeviceTraceTensorProtocol(typing.Protocol):
  """Structural protocol for symbolic trace tensors carrying `id`, `shape`, and `dtype`.

  Attributes:
      id: Unique SSA node identifier string.
      shape: Symbolic or static dimension tuple.
      dtype: Canonical scalar dtype string.
  """

  id: str
  shape: tuple[ShapeDim, ...]
  dtype: str

class TraceableCallableProtocol(typing.Protocol):
  """Structural protocol for Python functions traceable with `ProxyTensor` inputs."""

  def __call__(
    self,
    *args: ProxyTensor,
  ) -> OnDeviceTraceTensorProtocol | Tensor | Sequence[OnDeviceTraceTensorProtocol | Tensor]:
    """Execute traceable Python callable on symbolic `ProxyTensor` arguments.

    Args:
        args: Symbolic `ProxyTensor` inputs.

    Returns:
        Traced output proxy tensor(s).
    """
    ...

class TracerTape:
  """Explicit scoped tracing tape recording `LogicalNode`s without global leakage."""

  def __init__(self) -> None:
    """Initialize a `TracerTape`."""

  def start_tracing(self, name: str = ...) -> LogicalGraph:
    """Open a new `LogicalGraph` recording session named `name`.

    Args:
        name: Graph identifier.

    Returns:
        Active `LogicalGraph`.
    """

  def stop_tracing(self) -> LogicalGraph | None:
    """Finish tracing and return the recorded `LogicalGraph`.

    Returns:
        Recorded `LogicalGraph` or `None` if inactive.
    """

  def add_node(self, node: IRNode) -> None:
    """Record `node` onto the active `LogicalGraph`.

    Args:
        node: `IRNode` to append.
    """

class ProxyTensor:
  """Proxy tensor intercepting mathematical operations to record `LogicalNode`s.

  Attributes:
      id: Unique SSA node identifier string.
      shape: Tuple of concrete or symbolic dimensions.
      dtype: Canonical scalar dtype string.
  """

  id: str
  shape: tuple[ShapeDim, ...]
  dtype: str

  def __init__(
    self,
    id: str,
    shape: Sequence[ShapeDim],
    dtype: str = ...,
    sparsity: dict[str, str | int | float | bool] | None = ...,
  ) -> None:
    """Initialize a `ProxyTensor` bound to SSA identifier `id`.

    Args:
        id: SSA node identifier string.
        shape: Concrete or symbolic dimension sequence.
        dtype: Scalar dtype string.
        sparsity: Optional structured sparsity metadata dictionary.
    """

OnDeviceTraceTensor = ProxyTensor

class TracerSession:
  """Context-managed tracing session producing a `LogicalGraph`."""

  def __init__(self, name: str = ...) -> None:
    """Initialize a `TracerSession` named `name`.

    Args:
        name: Name assigned to the traced `LogicalGraph`.
    """

def trace_callable_to_proven_graph(
  fn: TraceableCallableProtocol,
  input_specs: Mapping[str, TensorSpec],
  name: str = ...,
) -> Result[CompilerDomainError, ProvenGraph[AcyclicSortedPhase]]:
  """Trace `fn` over `input_specs` purely into `Result[CompilerDomainError, ProvenGraph[AcyclicSortedPhase]]`.

  Args:
      fn: Traceable callable accepting `ProxyTensor` arguments.
      input_specs: Ordered mapping of input names to `TensorSpec` descriptors.
      name: Name assigned to the traced graph.

  Returns:
      `Ok(ProvenGraph[AcyclicSortedPhase])` or `Err(CompilerDomainError)`.
  """

__all__ = [
  "OnDeviceTraceTensor",
  "OnDeviceTraceTensorProtocol",
  "ProxyTensor",
  "ShapeDim",
  "TraceableCallableProtocol",
  "TracerSession",
  "TracerTape",
  "global_tracing_state",
  "trace_callable_to_proven_graph",
]
