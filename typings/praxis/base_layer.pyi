"""Strict type stubs for `praxis.base_layer`."""

from typing import Protocol

import jax.numpy as jnp

class ChildLayerCallable(Protocol):
  """Callable child layer registered via `BaseLayer.create_child`."""

  def __call__(
    self,
    *args: jnp.ndarray,
    atten_mask: jnp.ndarray | None = ...,
  ) -> jnp.ndarray:
    """Invoke instantiated child layer on positional `jnp.ndarray` inputs.

    Args:
        *args: Positional input `jnp.ndarray` tensors.
        atten_mask: Optional attention mask array.

    Returns:
        Output `jnp.ndarray`.
    """

class AttentionChildCallable(Protocol):
  """Callable attention child layer supporting array and tuple unpacking."""

  def __call__(
    self,
    query: jnp.ndarray,
    key: jnp.ndarray,
    value: jnp.ndarray,
    *,
    atten_mask: jnp.ndarray | None = ...,
  ) -> jnp.ndarray:
    """Invoke attention child layer on `(query, key, value)`.

    Args:
        query: Query sequence `jnp.ndarray`.
        key: Key sequence `jnp.ndarray`.
        value: Value sequence `jnp.ndarray`.
        atten_mask: Optional attention bias or mask `jnp.ndarray`.

    Returns:
        Attended `jnp.ndarray`.
    """

class HParamsProtocol(Protocol):
  """Protocol representing Praxis layer HParams configuration objects."""

  def instantiate(self) -> ChildLayerCallable:
    """Instantiate a callable Praxis layer from this configuration.

    Returns:
        Callable `ChildLayerCallable` instance.
    """

class LayerHParams:
  """Concrete HParams configuration stub for Praxis layers."""

  def instantiate(self) -> ChildLayerCallable:
    """Instantiate a callable Praxis layer from this configuration.

    Returns:
        Callable `ChildLayerCallable` instance.
    """

class BaseLayer:
  """Typed stub for `praxis.base_layer.BaseLayer`.

  Attributes:
      linear: Registered linear projection child layer.
      conv: Registered convolution child layer.
      conv1: First registered convolution child layer.
      conv2: Second registered convolution child layer.
      bn: Registered batch normalization child layer.
      bn1: First registered batch normalization child layer.
      bn2: Second registered batch normalization child layer.
      gn: Registered group normalization child layer.
      ln: Registered layer normalization child layer.
      norm1: First registered normalization child layer.
      norm2: Second registered normalization child layer.
      dropout: Registered dropout child layer.
      emb: Registered embedding child layer.
      pool: Registered pooling child layer.
      lstm_cell: Registered LSTM cell child layer.
      fc1: First registered fully connected child layer.
      fc2: Second registered fully connected child layer.
      ff1: First registered feed-forward child layer.
      ff2: Second registered feed-forward child layer.
      relu: Registered ReLU activation child layer.
      relu1: First registered ReLU activation child layer.
      relu2: Second registered ReLU activation child layer.
      mha: Registered multi-head attention child layer.
      attn: Registered attention child layer.
  """

  linear: ChildLayerCallable
  conv: ChildLayerCallable
  conv1: ChildLayerCallable
  conv2: ChildLayerCallable
  bn: ChildLayerCallable
  bn1: ChildLayerCallable
  bn2: ChildLayerCallable
  gn: ChildLayerCallable
  ln: ChildLayerCallable
  norm1: ChildLayerCallable
  norm2: ChildLayerCallable
  dropout: ChildLayerCallable
  emb: ChildLayerCallable
  pool: ChildLayerCallable
  lstm_cell: ChildLayerCallable
  fc1: ChildLayerCallable
  fc2: ChildLayerCallable
  ff1: ChildLayerCallable
  ff2: ChildLayerCallable
  relu: ChildLayerCallable
  relu1: ChildLayerCallable
  relu2: ChildLayerCallable
  mha: ChildLayerCallable
  attn: AttentionChildCallable

  def setup(self) -> None:
    """Configure child layers and trainable variables for this layer."""

  def create_child(self, name: str, params: HParamsProtocol) -> None:
    """Instantiate and register a child layer attribute on `self`.

    Args:
        name: Attribute name under which the child layer is bound.
        params: Hyperparameter configuration object for the child layer.
    """

__all__ = [
  "AttentionChildCallable",
  "BaseLayer",
  "ChildLayerCallable",
  "HParamsProtocol",
  "LayerHParams",
]
