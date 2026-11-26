"""Strict type stubs for `ml_switcheroo_compiler.diagnostics.shape_debugger`."""

from ml_switcheroo_ir import LogicalGraph

def debug_shapes(graph: LogicalGraph | None = ...) -> str: ...

__all__ = ["debug_shapes"]
