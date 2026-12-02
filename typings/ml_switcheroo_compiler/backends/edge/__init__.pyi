"""Strict type stubs for `ml_switcheroo_compiler.backends.edge` (v0.0.4)."""

from ml_switcheroo_compiler.backends.edge.wasm import WasmCodeGenerator as WasmCodeGenerator
from ml_switcheroo_compiler.backends.edge.webgpu import WebGPUCodeGenerator as WebGPUCodeGenerator

__all__ = [
  "WasmCodeGenerator",
  "WebGPUCodeGenerator",
]
