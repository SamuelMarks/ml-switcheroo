"""Strict type stubs for `ml_switcheroo_compiler.tracing`."""

from ml_switcheroo_compiler.tracing.state import TracingState as TracingState
from ml_switcheroo_compiler.tracing.state import global_tracing_state as global_tracing_state
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor as ProxyTensor

__all__ = ["ProxyTensor", "TracingState", "global_tracing_state"]
