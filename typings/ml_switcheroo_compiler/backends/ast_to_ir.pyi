"""Strict type stubs for `ml_switcheroo_compiler.backends.ast_to_ir`."""

from ml_switcheroo_ir import LogicalGraph

def parse_ast_to_ir(code: str) -> LogicalGraph: ...

__all__ = ["parse_ast_to_ir"]
