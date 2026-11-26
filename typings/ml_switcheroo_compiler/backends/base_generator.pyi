"""Strict type stubs for `ml_switcheroo_compiler.backends.base_generator`."""

from ml_switcheroo_ir import LogicalGraph

from ml_switcheroo_compiler.backends.typeclasses import CapabilityKind, VariadicCallableProtocol

class BaseGenerator:
  """Abstract base generator for `ml_switcheroo_compiler` targets."""

  graph: LogicalGraph

  def __init__(self, graph: LogicalGraph) -> None: ...
  @classmethod
  def declared_capabilities(cls) -> frozenset[CapabilityKind]: ...
  def get_language(self) -> str: ...
  def generate(self) -> str: ...
  def compile_aot(self) -> VariadicCallableProtocol: ...

__all__ = ["BaseGenerator"]
