"""Strict type stubs for `torch.utils.checkpoint`."""

from collections.abc import Callable
from typing import TypeVar

_ArgT = TypeVar("_ArgT")
_OutT = TypeVar("_OutT")

def checkpoint(
  function: Callable[[_ArgT], _OutT],
  arg: _ArgT,
  /,
  *,
  use_reentrant: bool = ...,
) -> _OutT:
  """Checkpoint a model or function segment trading compute for activation memory.

  Args:
      function: Forward segment callable accepting `arg`.
      arg: Input tensor operand passed to `function`.
      use_reentrant: Whether to use the reentrant autograd checkpoint implementation.

  Returns:
      Output of `function(arg)`.
  """

__all__ = [
  "checkpoint",
]
