"""Strict type stubs for `jax.lax`."""

from collections.abc import Callable, Sequence
from typing import TypeVar

from jax import Array

_CarryT = TypeVar("_CarryT")
_InputT = TypeVar("_InputT")
_OutputT = TypeVar("_OutputT")
_OperandT = TypeVar("_OperandT")

def max(x: Array | float, y: Array | float) -> Array:
  """Compute elementwise maximum of `x` and `y`.

  Args:
      x: Left-hand `Array` or scalar.
      y: Right-hand `Array` or scalar.

  Returns:
      Elementwise maximum `Array`.
  """

def cond(
  pred: Array | bool,
  true_fun: Callable[[_OperandT], _OutputT],
  false_fun: Callable[[_OperandT], _OutputT],
  operand: _OperandT,
) -> _OutputT:
  """Conditionally apply `true_fun` or `false_fun` to `operand`.

  Args:
      pred: Boolean scalar or 0D boolean `Array` predicate.
      true_fun: Callable invoked when `pred` is True.
      false_fun: Callable invoked when `pred` is False.
      operand: Input operand passed to the selected branch function.

  Returns:
      Output from the selected branch callable.
  """

def scan(
  f: Callable[[_CarryT, _InputT], tuple[_CarryT, _OutputT]],
  init: _CarryT,
  xs: _InputT,
  length: int | None = ...,
  reverse: bool = ...,
) -> tuple[_CarryT, _OutputT]:
  """Scan a function over leading array axes while carrying state along.

  Args:
      f: Step function `(carry, x) -> (new_carry, y)`.
      init: Initial carry state value.
      xs: Leading-axis sequence array scanned over.
      length: Optional explicit sequence length.
      reverse: Whether to scan in reverse order.

  Returns:
      Tuple `(final_carry, stacked_outputs)`.
  """

def reduce_window(
  operand: Array,
  init_value: Array | float | int,
  computation: Callable[[Array | float, Array | float], Array],
  window_dimensions: Sequence[int | Array],
  window_strides: Sequence[int | Array],
  padding: str | Sequence[tuple[int, int]],
) -> Array:
  """Apply a sliding-window reduction over `operand`.

  Args:
      operand: Input `Array` tensor.
      init_value: Scalar identity value for the reduction monoid.
      computation: Binary reduction operator callable.
      window_dimensions: Sequence of window sizes per axis.
      window_strides: Sequence of window strides per axis.
      padding: Padding mode string (`'VALID'`, `'SAME'`) or explicit `(low, high)` pairs.

  Returns:
      Reduced `Array`.
  """

__all__ = [
  "cond",
  "max",
  "reduce_window",
  "scan",
]
