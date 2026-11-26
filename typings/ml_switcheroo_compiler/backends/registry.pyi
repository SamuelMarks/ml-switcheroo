"""Strict type stubs for `ml_switcheroo_compiler.backends.registry`."""

from ml_switcheroo_compiler.backends.base_generator import BaseGenerator
from ml_switcheroo_compiler.backends.typeclasses import CapabilityKind, CodeEmitterTypeclass

class BackendRegistry:
  """Registry mapping backend target identifiers to `BaseGenerator` classes."""

  @classmethod
  def get(cls, name: str) -> type[BaseGenerator]: ...
  @classmethod
  def list_backends(cls) -> list[str]: ...
  @classmethod
  def get_capabilities(cls, name: str) -> frozenset[CapabilityKind]: ...
  @classmethod
  def adapt_code_emitter(cls, generator: BaseGenerator) -> CodeEmitterTypeclass: ...

__all__ = ["BackendRegistry"]
