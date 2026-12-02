"""Strict type stubs for `ml_switcheroo_compiler.backends.edge.wasm` (v0.0.4)."""

from ml_switcheroo_compiler.backends.base_generator import BaseGenerator
from ml_switcheroo_compiler.backends.typeclasses import HostOperand

class WasmCodeGenerator(BaseGenerator):
  """WebAssembly SIMD WAT module code generator."""

  def compile_wasm(self, output_dir: str = ...) -> tuple[str, str] | None:
    """Compile the IR graph into WAT/WASM artifacts under `output_dir`.

    Args:
        output_dir: Destination filesystem directory for emitted artifacts.

    Returns:
        Optional `(wat_path, wasm_path)` tuple when binary toolchain succeeds.
    """

  def export_graph_payload(
    self,
  ) -> dict[str, list[str] | list[dict[str, str | list[str] | list[int]]]]:
    """Export serialized JSON-compatible execution schedule metadata for WASM host runtimes.

    Returns:
        Dictionary describing inputs, outputs, and ordered kernel dispatches.
    """

  def apply_shape_telemetry(self, telemetry: dict[str, HostOperand] | HostOperand) -> None:
    """Apply observed runtime shape telemetry to specialize dynamic WASM buffers.

    Args:
        telemetry: Mapping or packet of observed node shapes.
    """

  def generate_wat(self) -> str:
    """Emit WebAssembly Text Format (`.wat`) source code for `self.graph`.

    Returns:
        Generated WAT module string.
    """

__all__ = ["WasmCodeGenerator"]
