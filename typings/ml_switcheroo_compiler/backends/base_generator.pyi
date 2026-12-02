"""Strict type stubs for `ml_switcheroo_compiler.backends.base_generator` (v0.0.4)."""

import typing

from ml_switcheroo_compiler.backends.typeclasses import (
  BackendCapabilityBundle,
  CapabilityKind,
  GraphInputType,
  HostOperand,
  VariadicCallableProtocol,
)
from ml_switcheroo_compiler.contracts.backend_algebra import BackendAlgebraBundle
from ml_switcheroo_compiler.core.device import Device
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.errors import CompilerDomainError
from ml_switcheroo_ir import IRGraph, IRNode, NonEmpty, Validation

class BaseGenerator:
  """Abstract base generator and capability provider for `ml_switcheroo_compiler` targets.

  Attributes:
      DECLARED_CAPABILITIES: Static frozenset of `CapabilityKind` traits declared by the class.
      backend_name: Optional canonical backend identifier.
      graph: Underlying `IRGraph` bound to this generator instance.
  """

  DECLARED_CAPABILITIES: typing.ClassVar[frozenset[CapabilityKind]]
  backend_name: str | None
  graph: IRGraph

  def __init__(self, graph: GraphInputType) -> None:
    """Initialize a `BaseGenerator` bound to `graph`.

    Args:
        graph: Raw `IRGraph` or `ProvenGraph[AcyclicSortedPhase]` to compile or emit.
    """

  @classmethod
  def declared_capabilities(cls) -> frozenset[CapabilityKind]:
    """Return static `CapabilityKind` traits declared by this backend class.

    Returns:
        Frozenset of declared `CapabilityKind` flags.
    """

  def capability_bundle(self) -> BackendCapabilityBundle[HostOperand]:
    """Construct the runtime `BackendCapabilityBundle` for this generator instance.

    Returns:
        Populated `BackendCapabilityBundle[HostOperand]`.
    """

  @classmethod
  def build_capability_bundle(
    cls,
    graph: GraphInputType | None = ...,
  ) -> BackendCapabilityBundle[HostOperand]:
    """Build a `BackendCapabilityBundle` for `cls` over an optional `graph`.

    Args:
        graph: Optional `IRGraph` or `ProvenGraph[AcyclicSortedPhase]`.

    Returns:
        Constructed `BackendCapabilityBundle[HostOperand]`.
    """

  @classmethod
  def verify_bundle(
    cls,
    graph: GraphInputType | None = ...,
  ) -> Validation[NonEmpty[CompilerDomainError], BackendCapabilityBundle[HostOperand]]:
    """Verify that `cls` satisfies all capabilities it declares in `DECLARED_CAPABILITIES`.

    Args:
        graph: Optional `IRGraph` or `ProvenGraph[AcyclicSortedPhase]`.

    Returns:
        `Valid(BackendCapabilityBundle)` or `Invalid(NonEmpty[CompilerDomainError])`.
    """

  def algebra_bundle(self) -> BackendAlgebraBundle[HostOperand, DType | str, Device | str] | None:
    """Return the `BackendAlgebraBundle` for this backend when eager algebra is supported.

    Returns:
        `BackendAlgebraBundle` instance or `None`.
    """

  def get_language(self) -> str:
    """Return the target source language or IR format identifier.

    Returns:
        Target language identifier string.
    """

  def emit_constant(self, node: IRNode) -> str:
    """Emit a literal expression string for constant `node`.

    Args:
        node: Constant `IRNode` to render.

    Returns:
        Rendered constant expression string.
    """

  def generate(self) -> str:
    """Emit complete target source code or textual module representation.

    Returns:
        Generated target source string.
    """

  def compile_aot(self) -> VariadicCallableProtocol:
    """Compile `self.graph` ahead-of-time into an executable callable.

    Returns:
        Compiled `VariadicCallableProtocol` executable.
    """

class PythonStringGenerator(BaseGenerator):
  """Base class for Python-syntax string code generators."""

class ClassBasedGenerator(BaseGenerator):
  """Base class for stateful class-based Python module code generators."""

__all__ = [
  "BaseGenerator",
  "ClassBasedGenerator",
  "PythonStringGenerator",
]
