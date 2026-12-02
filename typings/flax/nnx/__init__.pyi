"""Strict type stubs for `flax.nnx`."""

from collections.abc import Callable, Sequence
from typing import Generic, TypeVar

import jax
import jax.numpy as jnp
import typing_extensions

_ArrayLike: typing_extensions.TypeAlias = jax.Array | jnp.ndarray
_T = TypeVar("_T")
_UpdateT = TypeVar("_UpdateT")

class Rngs:
  """Typed stub for `flax.nnx.Rngs` PRNG stream collection."""

  def __init__(self, default: int = ..., *, params: int = ..., dropout: int = ...) -> None:
    """Initialize `Rngs` streams.

    Args:
        default: Default integer seed for unnamed PRNG streams.
        params: Seed for parameter initialization stream.
        dropout: Seed for stochastic dropout stream.
    """

class Param(Generic[_T]):
  """Typed stub for `flax.nnx.Param` variable wrapper.

  Attributes:
      value: Wrapped parameter tensor or leaf value.
  """

  value: _T

  def __init__(self, value: _T) -> None:
    """Initialize `Param` variable container.

    Args:
        value: Initial parameter value.
    """

class Module:
  """Base class for stateful `flax.nnx` neural network modules."""

class Linear(Module):
  """Affine linear transformation module in `flax.nnx`.

  Attributes:
      kernel: Learnable projection matrix `Param`.
      bias: Learnable bias vector `Param`.
  """

  kernel: Param[jnp.ndarray]
  bias: Param[jnp.ndarray]

  def __init__(
    self,
    in_features: int,
    out_features: int,
    *,
    use_bias: bool = ...,
    rngs: Rngs | None = ...,
  ) -> None:
    """Initialize `Linear` module.

    Args:
        in_features: Input feature dimension.
        out_features: Output feature dimension.
        use_bias: Whether to allocate an additive bias parameter.
        rngs: Optional `Rngs` container for weight initialization.
    """

  def __call__(self, x: _ArrayLike) -> jnp.ndarray:
    """Project `x` through the linear layer.

    Args:
        x: Input JAX array.

    Returns:
        Projected `jnp.ndarray`.
    """

class Conv(Module):
  """Spatial convolution module in `flax.nnx`."""

  def __init__(
    self,
    in_features: int,
    out_features: int,
    kernel_size: int | Sequence[int],
    *,
    strides: int | Sequence[int] = ...,
    padding: str | Sequence[tuple[int, int]] = ...,
    rngs: Rngs | None = ...,
  ) -> None:
    """Initialize `Conv` module.

    Args:
        in_features: Number of input channels.
        out_features: Number of output channels.
        kernel_size: Spatial convolution kernel dimensions.
        strides: Spatial convolution strides.
        padding: Padding mode string or explicit per-axis `(low, high)` pairs.
        rngs: Optional `Rngs` container for kernel initialization.
    """

  def __call__(self, x: _ArrayLike) -> jnp.ndarray:
    """Apply spatial convolution to `x`.

    Args:
        x: Input JAX array.

    Returns:
        Convolved `jnp.ndarray`.
    """

class BatchNorm(Module):
  """Batch normalization module in `flax.nnx`."""

  def __init__(self, num_features: int, *, rngs: Rngs | None = ...) -> None:
    """Initialize `BatchNorm` module.

    Args:
        num_features: Number of feature channels.
        rngs: Optional `Rngs` container.
    """

  def __call__(self, x: _ArrayLike, *, use_running_average: bool = ...) -> jnp.ndarray:
    """Apply batch normalization to `x`.

    Args:
        x: Input JAX array.
        use_running_average: Whether to normalize using stored running statistics.

    Returns:
        Normalized `jnp.ndarray`.
    """

class LayerNorm(Module):
  """Layer normalization module in `flax.nnx`."""

  def __init__(self, num_features: int, *, rngs: Rngs | None = ...) -> None:
    """Initialize `LayerNorm` module.

    Args:
        num_features: Feature dimension size.
        rngs: Optional `Rngs` container.
    """

  def __call__(self, x: _ArrayLike) -> jnp.ndarray:
    """Apply layer normalization to `x`.

    Args:
        x: Input JAX array.

    Returns:
        Normalized `jnp.ndarray`.
    """

class GroupNorm(Module):
  """Group normalization module in `flax.nnx`."""

  def __init__(
    self,
    num_features: int = ...,
    *,
    num_groups: int = ...,
    rngs: Rngs | _ArrayLike | None = ...,
  ) -> None:
    """Initialize `GroupNorm` module.

    Args:
        num_features: Number of input channels.
        num_groups: Number of channel normalization groups.
        rngs: Optional `Rngs` or PRNG array handle.
    """

  def __call__(self, x: _ArrayLike) -> jnp.ndarray:
    """Apply group normalization to `x`.

    Args:
        x: Input JAX array.

    Returns:
        Normalized `jnp.ndarray`.
    """

class Dropout(Module):
  """Stochastic dropout module in `flax.nnx`."""

  def __init__(self, rate: float, *, rngs: Rngs | None = ...) -> None:
    """Initialize `Dropout` module.

    Args:
        rate: Drop probability in `[0, 1)`.
        rngs: Optional `Rngs` container for dropout masks.
    """

  def __call__(self, x: _ArrayLike, *, deterministic: bool = ...) -> jnp.ndarray:
    """Apply dropout mask to `x`.

    Args:
        x: Input JAX array.
        deterministic: When True, disables stochastic masking.

    Returns:
        Regularized `jnp.ndarray`.
    """

class Embed(Module):
  """Discrete token embedding module in `flax.nnx`."""

  def __init__(self, num_embeddings: int, features: int, *, rngs: Rngs | None = ...) -> None:
    """Initialize `Embed` lookup table.

    Args:
        num_embeddings: Size of token vocabulary.
        features: Embedding vector dimensionality.
        rngs: Optional `Rngs` container for table initialization.
    """

  def __call__(self, inputs: _ArrayLike) -> jnp.ndarray:
    """Look up embeddings for integer token `inputs`.

    Args:
        inputs: Integer index JAX array.

    Returns:
        Embedded `jnp.ndarray`.
    """

class MultiHeadAttention(Module):
  """Multi-head dot-product attention module in `flax.nnx`."""

  def __init__(
    self,
    num_heads: int,
    in_features: int,
    *,
    qkv_features: int | None = ...,
    out_features: int | None = ...,
    dropout_rate: float = ...,
    decode: bool = ...,
    rngs: Rngs | None = ...,
  ) -> None:
    """Initialize `MultiHeadAttention` module.

    Args:
        num_heads: Number of attention heads.
        in_features: Input feature dimension.
        qkv_features: Optional total query/key/value projection dimension.
        out_features: Optional output projection dimension.
        dropout_rate: Attention weight dropout probability.
        decode: Whether to operate in autoregressive cache-decoding mode.
        rngs: Optional `Rngs` container.
    """

  def __call__(
    self,
    inputs_q: _ArrayLike,
    inputs_k: _ArrayLike | None = ...,
    inputs_v: _ArrayLike | None = ...,
    *,
    mask: _ArrayLike | None = ...,
    deterministic: bool | None = ...,
  ) -> jnp.ndarray:
    """Compute multi-head attention output.

    Args:
        inputs_q: Query tensor.
        inputs_k: Optional key tensor (defaults to `inputs_q`).
        inputs_v: Optional value tensor (defaults to `inputs_k`).
        mask: Optional boolean attention mask.
        deterministic: Optional flag disabling attention dropout.

    Returns:
        Attended `jnp.ndarray`.
    """

class Sequential(Module):
  """Sequential composition of `flax.nnx` modules and callables."""

  def __init__(self, *fns: Module | Callable[[_ArrayLike], _ArrayLike]) -> None:
    """Initialize `Sequential` container.

    Args:
        *fns: Ordered modules or array transformation functions.
    """

  def __call__(self, x: _ArrayLike) -> jnp.ndarray:
    """Apply sequential functions to `x`.

    Args:
        x: Input JAX array.

    Returns:
        Transformed `jnp.ndarray`.
    """

class Optimizer(jax.Array):
  """Stateful optimizer wrapper for `flax.nnx.Module` instances."""

  def __init__(self, model: Module, tx: _ArrayLike) -> None:
    """Initialize `Optimizer` binding `model` and Optax transformation `tx`.

    Args:
        model: Target `Module` whose parameters are optimized.
        tx: Optax gradient transformation handle.
    """

  @typing_extensions.override
  def update(
    self,
    updates: _UpdateT,
    state: jax.Array | None = ...,
    params: _UpdateT | None = ...,
  ) -> tuple[_UpdateT, jax.Array]:
    """Apply gradient `updates` to the wrapped model parameters.

    Args:
        updates: Computed gradient PyTree or array.
        state: Optional auxiliary optimizer state.
        params: Optional parameter PyTree override.

    Returns:
        Tuple `(applied_updates, next_state)`.
    """

def value_and_grad(
  f: Callable[[_ArrayLike], _ArrayLike],
) -> Callable[[Module | _ArrayLike], tuple[jnp.ndarray, jnp.ndarray]]:
  """Create a function evaluating both scalar value and gradients of `f`.

  Args:
      f: Differentiable objective callable.

  Returns:
      Callable mapping a `Module` or array to `(value, grads)`.
  """

__all__ = [
  "BatchNorm",
  "Conv",
  "Dropout",
  "Embed",
  "GroupNorm",
  "LayerNorm",
  "Linear",
  "Module",
  "MultiHeadAttention",
  "Optimizer",
  "Param",
  "Rngs",
  "Sequential",
  "value_and_grad",
]
