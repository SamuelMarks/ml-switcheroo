"""Strict type stubs for `ml_switcheroo_compiler.backends.edge.wasm`."""

from ml_switcheroo_compiler.backends.base_generator import BaseGenerator

class WasmCodeGenerator(BaseGenerator):
  """WebAssembly SIMD WAT module code generator."""

__all__ = ["WasmCodeGenerator"]
