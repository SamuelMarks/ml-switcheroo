"""Strict type stubs for `ml_switcheroo_compiler.backends.ir_to_ast`."""

import libcst as cst
from ml_switcheroo_ir import LogicalGraph

def emit_ir_to_ast(graph: LogicalGraph, target_framework: str) -> cst.Module: ...
def emit_ir_to_class(graph: LogicalGraph, target_framework: str, class_name: str = ...) -> cst.Module: ...

__all__ = ["emit_ir_to_ast", "emit_ir_to_class"]
