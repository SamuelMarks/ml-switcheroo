"""Strict type stubs for `ml_switcheroo_compiler.tracing` (v0.0.4)."""

from ml_switcheroo_compiler.tracing.state import TracingState as TracingState
from ml_switcheroo_compiler.tracing.state import global_tracing_state as global_tracing_state
from ml_switcheroo_compiler.tracing.tracer import (
  OnDeviceTraceTensor as OnDeviceTraceTensor,
)
from ml_switcheroo_compiler.tracing.tracer import (
  OnDeviceTraceTensorProtocol as OnDeviceTraceTensorProtocol,
)
from ml_switcheroo_compiler.tracing.tracer import (
  ProxyTensor as ProxyTensor,
)
from ml_switcheroo_compiler.tracing.tracer import (
  TracerSession as TracerSession,
)
from ml_switcheroo_compiler.tracing.tracer import (
  TracerTape as TracerTape,
)
from ml_switcheroo_compiler.tracing.tracer import (
  trace_callable_to_proven_graph as trace_callable_to_proven_graph,
)

__all__ = [
  "OnDeviceTraceTensor",
  "OnDeviceTraceTensorProtocol",
  "ProxyTensor",
  "TracerSession",
  "TracerTape",
  "TracingState",
  "global_tracing_state",
  "trace_callable_to_proven_graph",
]
