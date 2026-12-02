"""Core Differentiable Tensor Type and Reverse-Mode Autodiff Tape for On-Device Tracing.

Defines ``_TapeEntry`` and ``OnDeviceTraceTensor``, delegating elementwise math and
shape calculations to ``ml_switcheroo.core.tensor_ops_math``.
"""

from __future__ import annotations

import itertools
import math
import typing
from collections.abc import Sequence

from ml_switcheroo_compiler.backends.algebra_linalg_nn import (
  MinimalNNPrimitives,
  NeuralNetKernelDictionary,
  derive_nn_kernel_dictionary,
)
from ml_switcheroo_compiler.backends.algebra_math import (
  ExtendedMathDictionary,
  MinimalExtendedMathPrimitives,
  derive_extended_math_dictionary,
)
from ml_switcheroo_compiler.backends.op_adt import (
  ActivationKind,
  ActivationOp,
  BinaryMathKind,
  BinaryMathOp,
  CanonicalOp,
  CreationKind,
  CreationOp,
  ReductionKind,
  ReductionOp,
  ReshapeOp,
  TransposeOp,
  UnaryMathKind,
  UnaryMathOp,
  WhereSelectOp,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  CoreEagerDictionary,
  MinimalCoreEagerPrimitives,
  derive_core_eager_dictionary,
)
from ml_switcheroo_compiler.contracts.backend_algebra import BackendAlgebraBundle
from ml_switcheroo_compiler.contracts.frontend_dialect import SpatialLayout
from ml_switcheroo_compiler.core.errors import CompilerDomainError
from ml_switcheroo_ir import Eq, Result

if typing.TYPE_CHECKING:
  from ml_switcheroo_compiler.backends.typeclasses import HostOperand

from ml_switcheroo.core.tensor_ops_math import (
  _binary_tensor_op,
  _prod,
  _resolve_reshape_dims,
)


class _TapeEntry:
  """Internal reverse-mode autodiff tape entry carrying closed ``CanonicalOp`` provenance."""

  def __init__(
    self,
    parents: list[tuple["OnDeviceTraceTensor", typing.Callable[[list[float]], list[float]]]],
    canonical_op: CanonicalOp | None = None,
  ) -> None:
    """Initialize tape entry with parent tensor VJP links and closed ``CanonicalOp`` tag.

    Args:
        parents: List of ``(parent_tensor, vjp_callable)`` pairs.
        canonical_op: Optional closed ``CanonicalOp`` algebraic operation variant.
    """
    self.parents = parents
    self.canonical_op: CanonicalOp = (
      canonical_op if canonical_op is not None else CreationOp(kind=CreationKind.ZEROS, shape=())
    )


class OnDeviceTraceTensor:
  """Pure-Python tensor with reverse-mode autodiff and shape tracking for on-device execution."""

  def __init__(
    self,
    shape: tuple[int, ...],
    data: list[float] | None = None,
    dtype: str = "float32",
    requires_grad: bool = True,
    tape_entry: _TapeEntry | None = None,
    is_dynamic: bool = False,
    dynamic_reason: str | None = None,
  ) -> None:
    """Initialize an ``OnDeviceTraceTensor``.

    Args:
        shape: Concrete tensor dimensions.
        data: Flat list of scalar values matching ``_prod(shape)``.
        dtype: Data type string.
        requires_grad: Whether reverse-mode gradients should be tracked.
        tape_entry: Optional VJP tape link to parent tensors.
        is_dynamic: Whether this tensor's shape depends on runtime values.
        dynamic_reason: Optional explanation for dynamic shape.
    """
    self._shape = tuple(int(d) for d in shape)
    numel = _prod(self._shape)
    if data is None:
      self.data = [0.1] * numel
    elif len(data) == numel:
      self.data = list(data)
    elif len(data) > numel:
      self.data = list(data[:numel])
    else:
      pad = data[-1] if data else 0.0
      self.data = list(data) + [pad] * (numel - len(data))
    self.dtype = dtype
    self.requires_grad = requires_grad
    self._tape = tape_entry
    self.grad: OnDeviceTraceTensor | None = None
    self.is_dynamic = is_dynamic
    self.dynamic_reason = dynamic_reason

  @property
  def shape(self) -> tuple[int, ...]:
    """Return the tensor shape tuple.

    Returns:
        Tuple of integer dimensions.
    """
    return self._shape

  @property
  def ndim(self) -> int:
    """Return the tensor rank.

    Returns:
        Number of dimensions.
    """
    return len(self._shape)

  def item(self) -> float:
    """Return the first scalar value as a Python float.

    Returns:
        Scalar float value.
    """
    return float(self.data[0]) if self.data else 0.0

  def sum(self) -> "OnDeviceTraceTensor":
    """Reduce all elements by summation.

    Returns:
        Scalar ``OnDeviceTraceTensor``.
    """
    n = len(self.data)
    parent = self
    return OnDeviceTraceTensor(
      shape=(),
      data=[sum(self.data)],
      dtype=self.dtype,
      requires_grad=self.requires_grad,
      tape_entry=_TapeEntry(
        parents=[(parent, lambda g: [g[0]] * n)],
        canonical_op=ReductionOp(kind=ReductionKind.SUM, axis=None, keepdims=False),
      ),
    )

  def mean(self) -> "OnDeviceTraceTensor":
    """Reduce all elements by arithmetic mean.

    Returns:
        Scalar ``OnDeviceTraceTensor``.
    """
    n = max(1, len(self.data))
    parent = self
    return OnDeviceTraceTensor(
      shape=(),
      data=[sum(self.data) / n],
      dtype=self.dtype,
      requires_grad=self.requires_grad,
      tape_entry=_TapeEntry(
        parents=[(parent, lambda g: [g[0] / n] * n)],
        canonical_op=ReductionOp(kind=ReductionKind.MEAN, axis=None, keepdims=False),
      ),
    )

  def relu(self) -> "OnDeviceTraceTensor":
    """Apply elementwise ReLU activation.

    Returns:
        Activated ``OnDeviceTraceTensor``.
    """
    parent = self
    out_data = [v if v > 0.0 else 0.0 for v in self.data]
    return OnDeviceTraceTensor(
      shape=self._shape,
      data=out_data,
      dtype=self.dtype,
      requires_grad=self.requires_grad,
      tape_entry=_TapeEntry(
        parents=[(parent, lambda g: [gv if pv > 0.0 else 0.0 for gv, pv in zip(g, parent.data, strict=False)])],
        canonical_op=ActivationOp(kind=ActivationKind.RELU),
      ),
      is_dynamic=self.is_dynamic,
      dynamic_reason=self.dynamic_reason,
    )

  def sigmoid(self) -> "OnDeviceTraceTensor":
    """Apply elementwise logistic sigmoid activation.

    Returns:
        Activated ``OnDeviceTraceTensor``.
    """
    parent = self
    sig = [1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, v)))) for v in self.data]
    return OnDeviceTraceTensor(
      shape=self._shape,
      data=sig,
      dtype=self.dtype,
      requires_grad=self.requires_grad,
      tape_entry=_TapeEntry(
        parents=[(parent, lambda g: [gv * s * (1.0 - s) for gv, s in zip(g, sig, strict=False)])],
        canonical_op=ActivationOp(kind=ActivationKind.SIGMOID),
      ),
    )

  def tanh(self) -> "OnDeviceTraceTensor":
    """Apply elementwise hyperbolic tangent activation.

    Returns:
        Activated ``OnDeviceTraceTensor``.
    """
    parent = self
    th = [math.tanh(v) for v in self.data]
    return OnDeviceTraceTensor(
      shape=self._shape,
      data=th,
      dtype=self.dtype,
      requires_grad=self.requires_grad,
      tape_entry=_TapeEntry(
        parents=[(parent, lambda g: [gv * (1.0 - t * t) for gv, t in zip(g, th, strict=False)])],
        canonical_op=UnaryMathOp(kind=UnaryMathKind.TANH),
      ),
    )

  def exp(self) -> "OnDeviceTraceTensor":
    """Apply elementwise exponential.

    Returns:
        Transformed ``OnDeviceTraceTensor``.
    """
    parent = self
    ex = [math.exp(max(-20.0, min(20.0, v))) for v in self.data]
    return OnDeviceTraceTensor(
      shape=self._shape,
      data=ex,
      dtype=self.dtype,
      requires_grad=self.requires_grad,
      tape_entry=_TapeEntry(
        parents=[(parent, lambda g: [gv * ev for gv, ev in zip(g, ex, strict=False)])],
        canonical_op=UnaryMathOp(kind=UnaryMathKind.EXP),
      ),
    )

  def flatten(self, start_dim: int = 1) -> "OnDeviceTraceTensor":
    """Flatten dimensions starting from ``start_dim``.

    Args:
        start_dim: Dimension index from which to flatten.

    Returns:
        Flattened ``OnDeviceTraceTensor``.
    """
    if len(self._shape) <= 1:
      new_shape = self._shape
    else:
      eff_start = max(0, min(len(self._shape) - 1, start_dim))
      new_shape = (*self._shape[:eff_start], _prod(self._shape[eff_start:]))
    parent = self
    return OnDeviceTraceTensor(
      shape=new_shape,
      data=list(self.data),
      dtype=self.dtype,
      requires_grad=self.requires_grad,
      tape_entry=_TapeEntry(parents=[(parent, lambda g: list(g))], canonical_op=ReshapeOp(shape=new_shape)),
    )

  def reshape(self, *dims: int | tuple[int, ...] | list[int]) -> "OnDeviceTraceTensor":
    """Reshape tensor to target dimensions, resolving ``-1`` dynamically.

    Args:
        *dims: Target dimension sizes or sequence of dimensions.

    Returns:
        Reshaped ``OnDeviceTraceTensor``.
    """
    resolved, has_neg_one = _resolve_reshape_dims(self._shape, dims)
    parent = self
    return OnDeviceTraceTensor(
      shape=resolved,
      data=list(self.data),
      dtype=self.dtype,
      requires_grad=self.requires_grad,
      tape_entry=_TapeEntry(parents=[(parent, lambda g: list(g))], canonical_op=ReshapeOp(shape=resolved)),
      is_dynamic=has_neg_one or self.is_dynamic,
      dynamic_reason="Dynamic reshape with -1 inferred on-device" if has_neg_one else self.dynamic_reason,
    )

  def view(self, *dims: int | tuple[int, ...] | list[int]) -> "OnDeviceTraceTensor":
    """Return a reshaped view of the tensor.

    Args:
        *dims: Target dimensions.

    Returns:
        Reshaped ``OnDeviceTraceTensor``.
    """
    return self.reshape(*dims)

  def transpose(self, dim0: int = 0, dim1: int = 1) -> "OnDeviceTraceTensor":
    """Swap two dimensions or permute dimensions of the tensor.

    Args:
        dim0: First dimension index.
        dim1: Second dimension index.

    Returns:
        Transposed ``OnDeviceTraceTensor``.
    """
    rank = len(self._shape)
    axes_list = list(range(rank))
    if rank >= 2:
      d0 = dim0 % rank
      d1 = dim1 % rank
      axes_list[d0], axes_list[d1] = axes_list[d1], axes_list[d0]
    axes_tuple = tuple(axes_list)
    out_shape, out_data, inv_axes = _permute_flat_buffer(self._shape, self.data, axes_tuple)
    parent = self
    return OnDeviceTraceTensor(
      shape=out_shape,
      data=out_data,
      dtype=self.dtype,
      requires_grad=self.requires_grad,
      tape_entry=_TapeEntry(
        parents=[(parent, lambda g: _permute_flat_buffer(out_shape, g, inv_axes)[1])],
        canonical_op=TransposeOp(axes=axes_tuple),
      ),
    )

  def _binary_op(
    self,
    other: "OnDeviceTraceTensor" | int | float,
    op: typing.Callable[[float, float], float],
    grad_self: typing.Callable[[float, float, float], float],
    grad_other: typing.Callable[[float, float, float], float],
    canonical_op: CanonicalOp | None = None,
  ) -> "OnDeviceTraceTensor":
    """Execute an elementwise binary operation with VJP recording.

    Args:
        other: Right-hand tensor or scalar.
        op: Forward scalar function.
        grad_self: VJP function for left operand ``(g, a, b) -> da``.
        grad_other: VJP function for right operand ``(g, a, b) -> db``.
        canonical_op: Optional closed ``CanonicalOp`` tag.

    Returns:
        Result ``OnDeviceTraceTensor``.
    """
    return _binary_tensor_op(self, other, op, grad_self, grad_other, canonical_op=canonical_op)

  def __add__(self, other: "OnDeviceTraceTensor" | int | float) -> "OnDeviceTraceTensor":
    """Elementwise addition.

    Args:
        other: Right-hand tensor or scalar.

    Returns:
        Sum tensor.
    """
    return self._binary_op(
      other,
      lambda a, b: a + b,
      lambda g, _a, _b: g,
      lambda g, _a, _b: g,
      canonical_op=BinaryMathOp(kind=BinaryMathKind.ADD),
    )

  def __radd__(self, other: "OnDeviceTraceTensor" | int | float) -> "OnDeviceTraceTensor":
    """Reverse elementwise addition.

    Args:
        other: Left-hand tensor or scalar.

    Returns:
        Sum tensor.
    """
    return self + other

  def __sub__(self, other: "OnDeviceTraceTensor" | int | float) -> "OnDeviceTraceTensor":
    """Elementwise subtraction.

    Args:
        other: Right-hand tensor or scalar.

    Returns:
        Difference tensor.
    """
    return self._binary_op(
      other,
      lambda a, b: a - b,
      lambda g, _a, _b: g,
      lambda g, _a, _b: -g,
      canonical_op=BinaryMathOp(kind=BinaryMathKind.SUBTRACT),
    )

  def __mul__(self, other: "OnDeviceTraceTensor" | int | float) -> "OnDeviceTraceTensor":
    """Elementwise multiplication.

    Args:
        other: Right-hand tensor or scalar.

    Returns:
        Product tensor.
    """
    return self._binary_op(
      other,
      lambda a, b: a * b,
      lambda g, _a, b: g * b,
      lambda g, a, _b: g * a,
      canonical_op=BinaryMathOp(kind=BinaryMathKind.MULTIPLY),
    )

  def __rmul__(self, other: "OnDeviceTraceTensor" | int | float) -> "OnDeviceTraceTensor":
    """Reverse elementwise multiplication.

    Args:
        other: Left-hand tensor or scalar.

    Returns:
        Product tensor.
    """
    return self * other

  def __truediv__(self, other: "OnDeviceTraceTensor" | int | float) -> "OnDeviceTraceTensor":
    """Elementwise true division.

    Args:
        other: Right-hand tensor or scalar.

    Returns:
        Quotient tensor.
    """
    return self._binary_op(
      other,
      lambda a, b: a / (b if abs(b) > 1e-12 else 1e-12),
      lambda g, _a, b: g / (b if abs(b) > 1e-12 else 1e-12),
      lambda g, a, b: -g * a / ((b * b) if abs(b) > 1e-6 else 1e-12),
      canonical_op=BinaryMathOp(kind=BinaryMathKind.DIVIDE),
    )

  def __gt__(self, other: "OnDeviceTraceTensor" | int | float) -> "OnDeviceTraceTensor":
    """Elementwise greater-than comparison producing a boolean mask tensor.

    Args:
        other: Threshold tensor or scalar.

    Returns:
        Boolean mask ``OnDeviceTraceTensor``.
    """
    thresh = other.item() if isinstance(other, OnDeviceTraceTensor) else float(other)
    return OnDeviceTraceTensor(
      shape=self._shape,
      data=[1.0 if v > thresh else 0.0 for v in self.data],
      dtype="bool",
      requires_grad=False,
    )

  def __lt__(self, other: "OnDeviceTraceTensor" | int | float) -> "OnDeviceTraceTensor":
    """Elementwise less-than comparison producing a boolean mask tensor.

    Args:
        other: Threshold tensor or scalar.

    Returns:
        Boolean mask ``OnDeviceTraceTensor``.
    """
    thresh = other.item() if isinstance(other, OnDeviceTraceTensor) else float(other)
    return OnDeviceTraceTensor(
      shape=self._shape,
      data=[1.0 if v < thresh else 0.0 for v in self.data],
      dtype="bool",
      requires_grad=False,
    )

  def __bool__(self) -> bool:
    """Evaluate truthiness of scalar or tensor condition for control-flow tracing.

    Returns:
        True if any element (for bool dtype) or sum of elements is positive.
    """
    if self.dtype == "bool":
      return any(v > 0.5 for v in self.data)
    return sum(self.data) > 0.0

  def __getitem__(
    self,
    index: (
      "OnDeviceTraceTensor"
      | int
      | slice[int | None, int | None, int | None]
      | tuple[int | slice[int | None, int | None, int | None], ...]
    ),
  ) -> "OnDeviceTraceTensor":
    """Index or boolean-mask a tensor, marking boolean mask outputs as dynamic.

    Args:
        index: Boolean mask tensor, integer index, or slice.

    Returns:
        Indexed ``OnDeviceTraceTensor``.
    """
    parent = self
    if isinstance(index, OnDeviceTraceTensor) and index.dtype == "bool":
      selected_indices = [i for i, m in enumerate(index.data) if m > 0.5 and i < len(self.data)]
      if not selected_indices:
        selected_indices = [0]
      selected_vals = [self.data[i] for i in selected_indices]

      def mask_vjp(g: list[float]) -> list[float]:
        """Scatter gradients back into masked positions.

        Args:
            g: Upstream gradient for masked elements.

        Returns:
            Full gradient vector matching ``parent``.
        """
        out_g = [0.0] * len(parent.data)
        for pos, gv in zip(selected_indices, g, strict=False):
          out_g[pos] += gv
        return out_g

      return OnDeviceTraceTensor(
        shape=(len(selected_vals),),
        data=selected_vals,
        dtype=self.dtype,
        requires_grad=self.requires_grad,
        tape_entry=_TapeEntry(parents=[(parent, mask_vjp)], canonical_op=WhereSelectOp()),
        is_dynamic=True,
        dynamic_reason="Data-dependent boolean mask indexing resolved on-device",
      )

    return OnDeviceTraceTensor(
      shape=self._shape,
      data=list(self.data),
      dtype=self.dtype,
      requires_grad=self.requires_grad,
      tape_entry=_TapeEntry(parents=[(parent, lambda g: list(g))], canonical_op=ReshapeOp(shape=self._shape)),
    )

  def backward(self, cotangent: list[float] | None = None) -> None:
    """Run reverse-mode automatic differentiation from this tensor back to all leaf tensors.

    Args:
        cotangent: Optional initial upstream gradient vector; defaults to ones.
    """
    topo: list[OnDeviceTraceTensor] = []
    visited: set[int] = set()

    def build_topo(node: OnDeviceTraceTensor) -> None:
      """Collect nodes in reverse topological order.

      Args:
          node: Current tensor node.
      """
      node_id = id(node)
      if node_id in visited:
        return
      visited.add(node_id)
      if node._tape is not None:
        for parent, _ in node._tape.parents:
          build_topo(parent)
      topo.append(node)

    build_topo(self)

    grads: dict[int, list[float]] = {id(self): list(cotangent) if cotangent is not None else [1.0] * len(self.data)}

    for node in reversed(topo):
      node_grad = grads.get(id(node))
      if node_grad is None:
        continue
      node.grad = OnDeviceTraceTensor(
        shape=node.shape,
        data=list(node_grad),
        dtype=node.dtype,
        requires_grad=False,
      )
      if node._tape is not None:
        for parent, vjp_fn in node._tape.parents:
          if not parent.requires_grad:
            continue
          p_grad = vjp_fn(node_grad)
          pid = id(parent)
          if pid not in grads:
            grads[pid] = p_grad
          else:
            grads[pid] = [a + b for a, b in zip(grads[pid], p_grad, strict=False)]


def _compute_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
  """Compute row-major flat strides for ``shape``.

  Args:
      shape: Tensor dimension tuple.

  Returns:
      Row-major stride tuple of matching length.
  """
  if not shape:
    return ()
  strides = [1] * len(shape)
  for idx in range(len(shape) - 2, -1, -1):
    strides[idx] = strides[idx + 1] * max(1, shape[idx + 1])
  return tuple(strides)


def _permute_flat_buffer(
  shape: tuple[int, ...],
  data: Sequence[float],
  axes: Sequence[int] | None,
) -> tuple[tuple[int, ...], list[float], tuple[int, ...]]:
  """Permute a flat row-major buffer ``data`` of ``shape`` according to ``axes``.

  Args:
      shape: Input dimension tuple.
      data: Input flat scalar buffer.
      axes: Optional permutation of ``range(len(shape))`` (defaults to reversed axes).

  Returns:
      Tuple ``(out_shape, permuted_data, inverse_axes)``.
  """
  rank = len(shape)
  if rank <= 1:
    return shape, list(data), tuple(range(rank))
  perm = tuple(axes) if axes is not None else tuple(reversed(range(rank)))
  out_shape = tuple(shape[a] for a in perm)
  in_strides = _compute_strides(shape)
  out_data: list[float] = []
  for out_coords in itertools.product(*(range(max(1, d)) for d in out_shape)):
    in_idx = sum(out_coords[pos] * in_strides[perm[pos]] for pos in range(rank))
    out_data.append(float(data[in_idx % len(data)]))
  inv = [0] * rank
  for out_pos, in_axis in enumerate(perm):
    inv[in_axis] = out_pos
  return out_shape, out_data, tuple(inv)


def _flatten_host_operand(raw: HostOperand) -> tuple[tuple[int, ...], list[float]]:
  """Recursively flatten a ``HostOperand`` scalar/sequence into ``(shape, flat_floats)``.

  Args:
      raw: Nested sequence, scalar, or ``Tensor`` operand.

  Returns:
      ``(inferred_shape, flat_values)`` pair.
  """
  if isinstance(raw, (int, float, bool)):
    return (), [float(raw)]
  if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
    if not raw:
      return (0,), []
    sub_results = [_flatten_host_operand(item) for item in raw]
    child_shape = sub_results[0][0]
    flat: list[float] = []
    for _, vals in sub_results:
      flat.extend(vals)
    return (len(sub_results), *child_shape), flat
  return (), [0.0]


def _trace_array(data: HostOperand, dtype: str | None = None) -> OnDeviceTraceTensor:
  """Construct an ``OnDeviceTraceTensor`` from a ``HostOperand``.

  Args:
      data: Scalar or nested sequence of numeric values.
      dtype: Optional dtype string.

  Returns:
      Constructed ``OnDeviceTraceTensor``.
  """
  shape, flat = _flatten_host_operand(data)
  return OnDeviceTraceTensor(shape=shape, data=flat, dtype=dtype or "float32", requires_grad=False)


def _trace_matmul(lhs: OnDeviceTraceTensor, rhs: OnDeviceTraceTensor) -> OnDeviceTraceTensor:
  """Compute standard 2D/batched matrix product ``lhs @ rhs`` over ``OnDeviceTraceTensor``.

  Args:
      lhs: Left matrix tensor of shape ``(..., M, K)``.
      rhs: Right matrix tensor of shape ``(..., K, N)``.

  Returns:
      Matrix product ``OnDeviceTraceTensor`` of shape ``(..., M, N)``.
  """
  m_dim = lhs.shape[-2] if len(lhs.shape) >= 2 else 1
  k_dim = lhs.shape[-1] if lhs.shape else 1
  n_dim = rhs.shape[-1] if len(rhs.shape) >= 2 else 1
  batch_shape = lhs.shape[:-2] if len(lhs.shape) > 2 else ()
  batch_count = _prod(batch_shape) if batch_shape else 1
  out_vals: list[float] = []
  for b in range(batch_count):
    lhs_base = b * m_dim * k_dim
    rhs_base = b * k_dim * n_dim
    for i in range(m_dim):
      for j in range(n_dim):
        acc = 0.0
        for k in range(k_dim):
          acc += (
            lhs.data[(lhs_base + i * k_dim + k) % len(lhs.data)] * rhs.data[(rhs_base + k * n_dim + j) % len(rhs.data)]
          )
        out_vals.append(acc)
  out_shape = (*batch_shape, m_dim, n_dim) if len(lhs.shape) >= 2 and len(rhs.shape) >= 2 else (m_dim,)
  return OnDeviceTraceTensor(
    shape=out_shape,
    data=out_vals,
    dtype=lhs.dtype,
    requires_grad=lhs.requires_grad or rhs.requires_grad,
    tape_entry=_TapeEntry(parents=[], canonical_op=BinaryMathOp(kind=BinaryMathKind.MATMUL)),
  )


def _trace_reduce_axes(
  x: OnDeviceTraceTensor,
  axis: Sequence[int] | int | None,
  keepdims: bool,
  *,
  op_kind: ReductionKind,
) -> OnDeviceTraceTensor:
  """Reduce ``x`` along ``axis`` by summation or mean with ``keepdims`` support.

  Args:
      x: Input ``OnDeviceTraceTensor``.
      axis: Optional axis or sequence of axes to reduce.
      keepdims: Whether reduced dimensions remain with size 1.
      op_kind: ``ReductionKind.SUM`` or ``ReductionKind.MEAN``.

  Returns:
      Reduced ``OnDeviceTraceTensor``.
  """
  rank = len(x.shape)
  if rank == 0:
    return OnDeviceTraceTensor(
      shape=(),
      data=list(x.data),
      dtype=x.dtype,
      requires_grad=x.requires_grad,
      tape_entry=_TapeEntry(parents=[], canonical_op=ReductionOp(kind=op_kind, axis=None, keepdims=keepdims)),
    )
  if axis is None:
    red_axes = set(range(rank))
  elif isinstance(axis, int):
    red_axes = {axis % rank}
  else:
    red_axes = {a % rank for a in axis}

  kept_shape = tuple(1 if i in red_axes else x.shape[i] for i in range(rank))
  out_shape = kept_shape if keepdims else tuple(x.shape[i] for i in range(rank) if i not in red_axes)
  in_strides = _compute_strides(x.shape)
  kept_strides = _compute_strides(kept_shape)
  out_len = _prod(kept_shape)
  sums = [0.0] * out_len
  counts = [0] * out_len
  for coords in itertools.product(*(range(max(1, d)) for d in x.shape)):
    in_idx = sum(coords[i] * in_strides[i] for i in range(rank))
    out_coords = tuple(0 if i in red_axes else coords[i] for i in range(rank))
    out_idx = sum(out_coords[i] * kept_strides[i] for i in range(rank)) if kept_strides else 0
    sums[out_idx] += x.data[in_idx % len(x.data)]
    counts[out_idx] += 1
  vals = [s / max(1, c) for s, c in zip(sums, counts, strict=True)] if op_kind is ReductionKind.MEAN else sums
  norm_axis: tuple[int, ...] | int | None = axis if (axis is None or isinstance(axis, int)) else tuple(axis)
  return OnDeviceTraceTensor(
    shape=out_shape,
    data=vals,
    dtype=x.dtype,
    requires_grad=x.requires_grad,
    tape_entry=_TapeEntry(parents=[], canonical_op=ReductionOp(kind=op_kind, axis=norm_axis, keepdims=keepdims)),
  )


def _trace_reduce_max(
  x: OnDeviceTraceTensor,
  axis: Sequence[int] | int | None = None,
  keepdims: bool = False,
) -> OnDeviceTraceTensor:
  """Compute axis-wise maximum over ``x`` for numerically stable softmax.

  Args:
      x: Input ``OnDeviceTraceTensor``.
      axis: Optional axis or sequence of axes along which to compute maximum.
      keepdims: Whether reduced axis is retained with extent 1.

  Returns:
      Axis-maximum ``OnDeviceTraceTensor``.
  """
  rank = len(x.shape)
  if rank == 0 or not x.data:
    return OnDeviceTraceTensor(shape=(), data=list(x.data), dtype=x.dtype, requires_grad=False)
  if axis is None:
    red_axes = set(range(rank))
  elif isinstance(axis, int):
    red_axes = {axis % rank}
  else:
    red_axes = {a % rank for a in axis}
  kept_shape = tuple(1 if i in red_axes else x.shape[i] for i in range(rank))
  out_shape = kept_shape if keepdims else tuple(x.shape[i] for i in range(rank) if i not in red_axes)
  in_strides = _compute_strides(x.shape)
  kept_strides = _compute_strides(kept_shape)
  max_vals = [-float("inf")] * _prod(kept_shape)
  for coords in itertools.product(*(range(max(1, d)) for d in x.shape)):
    in_idx = sum(coords[i] * in_strides[i] for i in range(rank))
    out_coords = tuple(0 if i in red_axes else coords[i] for i in range(rank))
    out_idx = sum(out_coords[i] * kept_strides[i] for i in range(rank)) if kept_strides else 0
    val = x.data[in_idx % len(x.data)]
    if val > max_vals[out_idx]:
      max_vals[out_idx] = val
  return OnDeviceTraceTensor(shape=out_shape, data=max_vals, dtype=x.dtype, requires_grad=False)


def _trace_unary(
  x: OnDeviceTraceTensor,
  fn: typing.Callable[[float], float],
  op: CanonicalOp,
) -> OnDeviceTraceTensor:
  """Apply pure scalar ``fn`` elementwise to ``x`` tagging ``_TapeEntry`` with ``op``.

  Args:
      x: Input ``OnDeviceTraceTensor``.
      fn: Pure scalar function ``float -> float``.
      op: Closed ``CanonicalOp`` tag.

  Returns:
      Output ``OnDeviceTraceTensor``.
  """
  return OnDeviceTraceTensor(
    shape=x.shape,
    data=[fn(v) for v in x.data],
    dtype=x.dtype,
    requires_grad=x.requires_grad,
    tape_entry=_TapeEntry(parents=[], canonical_op=op),
  )


def _broadcast_shapes(shape_a: tuple[int, ...], shape_b: tuple[int, ...]) -> tuple[int, ...]:
  """Compute NumPy-style broadcasted output shape for ``shape_a`` and ``shape_b``.

  Args:
      shape_a: Left tensor shape.
      shape_b: Right tensor shape.

  Returns:
      Broadcasted dimension tuple.
  """
  rank = max(len(shape_a), len(shape_b))
  pad_a = (1,) * (rank - len(shape_a)) + shape_a
  pad_b = (1,) * (rank - len(shape_b)) + shape_b
  return tuple(max(da, db) for da, db in zip(pad_a, pad_b, strict=True))


def _index_broadcast_operand(
  out_coords: tuple[int, ...],
  op_shape: tuple[int, ...],
  op_strides: tuple[int, ...],
  data: Sequence[float],
) -> float:
  """Read a broadcasted element from ``data`` at ``out_coords``.

  Args:
      out_coords: Coordinates in broadcasted output space.
      op_shape: Original operand shape.
      op_strides: Row-major strides for ``op_shape``.
      data: Flat operand values.

  Returns:
      Broadcasted float value.
  """
  if not op_shape:
    return float(data[0])
  offset = len(out_coords) - len(op_shape)
  idx = 0
  for ax, dim in enumerate(op_shape):
    coord = 0 if dim <= 1 else out_coords[offset + ax] % dim
    idx += coord * op_strides[ax]
  return float(data[idx % len(data)])


def _trace_binary_pure(
  lhs: OnDeviceTraceTensor,
  rhs: OnDeviceTraceTensor,
  fn: typing.Callable[[float, float], float],
  op: CanonicalOp,
  *,
  out_dtype: str | None = None,
) -> OnDeviceTraceTensor:
  """Apply broadcasted binary ``fn`` over ``(lhs, rhs)`` with closed ``CanonicalOp`` tag.

  Args:
      lhs: Left ``OnDeviceTraceTensor``.
      rhs: Right ``OnDeviceTraceTensor``.
      fn: Pure binary scalar function.
      op: Closed ``CanonicalOp`` tag.
      out_dtype: Optional override output dtype.

  Returns:
      Broadcasted output ``OnDeviceTraceTensor``.
  """
  out_shape = _broadcast_shapes(lhs.shape, rhs.shape)
  if not out_shape:
    return OnDeviceTraceTensor(
      shape=(),
      data=[fn(lhs.data[0], rhs.data[0])],
      dtype=out_dtype or lhs.dtype,
      requires_grad=False,
      tape_entry=_TapeEntry(parents=[], canonical_op=op),
    )
  s_a = _compute_strides(lhs.shape)
  s_b = _compute_strides(rhs.shape)
  vals = [
    fn(
      _index_broadcast_operand(coords, lhs.shape, s_a, lhs.data),
      _index_broadcast_operand(coords, rhs.shape, s_b, rhs.data),
    )
    for coords in itertools.product(*(range(max(1, d)) for d in out_shape))
  ]
  return OnDeviceTraceTensor(
    shape=out_shape,
    data=vals,
    dtype=out_dtype or lhs.dtype,
    requires_grad=False,
    tape_entry=_TapeEntry(parents=[], canonical_op=op),
  )


def _trace_where(
  cond: OnDeviceTraceTensor,
  x: OnDeviceTraceTensor,
  y: OnDeviceTraceTensor,
) -> OnDeviceTraceTensor:
  """Select elementwise from ``x`` where ``cond > 0.5`` else ``y``.

  Args:
      cond: Condition tensor.
      x: True-branch tensor.
      y: False-branch tensor.

  Returns:
      Selected ``OnDeviceTraceTensor``.
  """
  out_shape = _broadcast_shapes(_broadcast_shapes(cond.shape, x.shape), y.shape)
  if not out_shape:
    val = x.data[0] if cond.data[0] > 0.5 else y.data[0]
    return OnDeviceTraceTensor(
      shape=(),
      data=[val],
      dtype=x.dtype,
      requires_grad=False,
      tape_entry=_TapeEntry(parents=[], canonical_op=WhereSelectOp()),
    )
  sc = _compute_strides(cond.shape)
  sx = _compute_strides(x.shape)
  sy = _compute_strides(y.shape)
  vals = [
    (
      _index_broadcast_operand(coords, x.shape, sx, x.data)
      if _index_broadcast_operand(coords, cond.shape, sc, cond.data) > 0.5
      else _index_broadcast_operand(coords, y.shape, sy, y.data)
    )
    for coords in itertools.product(*(range(max(1, d)) for d in out_shape))
  ]
  return OnDeviceTraceTensor(
    shape=out_shape,
    data=vals,
    dtype=x.dtype,
    requires_grad=False,
    tape_entry=_TapeEntry(parents=[], canonical_op=WhereSelectOp()),
  )


ON_DEVICE_TENSOR_APPROX_EQ: Eq[OnDeviceTraceTensor] = Eq(
  eq=lambda a, b: (
    a.shape == b.shape
    and len(a.data) == len(b.data)
    and all(abs(x - y) <= 1e-4 + 1e-4 * abs(y) for x, y in zip(a.data, b.data, strict=True))
  )
)


def _trace_zeros(shape: tuple[int, ...], dtype: str | None) -> OnDeviceTraceTensor:
  """Allocate an all-zeros ``OnDeviceTraceTensor`` tagged with ``CreationOp(ZEROS)``.

  Args:
      shape: Output tensor shape.
      dtype: Optional scalar dtype string.

  Returns:
      Zero-initialized ``OnDeviceTraceTensor``.
  """
  return OnDeviceTraceTensor(
    shape=shape,
    data=[0.0] * _prod(shape),
    dtype=dtype or "float32",
    requires_grad=False,
    tape_entry=_TapeEntry(parents=[], canonical_op=CreationOp(kind=CreationKind.ZEROS, shape=shape, dtype=dtype)),
  )


def _trace_ones(shape: tuple[int, ...], dtype: str | None) -> OnDeviceTraceTensor:
  """Allocate an all-ones ``OnDeviceTraceTensor`` tagged with ``CreationOp(ONES)``.

  Args:
      shape: Output tensor shape.
      dtype: Optional scalar dtype string.

  Returns:
      One-initialized ``OnDeviceTraceTensor``.
  """
  return OnDeviceTraceTensor(
    shape=shape,
    data=[1.0] * _prod(shape),
    dtype=dtype or "float32",
    requires_grad=False,
    tape_entry=_TapeEntry(parents=[], canonical_op=CreationOp(kind=CreationKind.ONES, shape=shape, dtype=dtype)),
  )


def _trace_transpose(x: OnDeviceTraceTensor, axes: Sequence[int] | None) -> OnDeviceTraceTensor:
  """Permute dimensions of ``x`` according to ``axes`` tagged with ``TransposeOp``.

  Args:
      x: Input ``OnDeviceTraceTensor``.
      axes: Optional axis permutation sequence.

  Returns:
      Permuted ``OnDeviceTraceTensor``.
  """
  out_shape, out_data, _ = _permute_flat_buffer(x.shape, x.data, axes)
  return OnDeviceTraceTensor(
    shape=out_shape,
    data=out_data,
    dtype=x.dtype,
    requires_grad=x.requires_grad,
    tape_entry=_TapeEntry(
      parents=[],
      canonical_op=TransposeOp(axes=tuple(axes) if axes is not None else None),
    ),
  )


def _trace_sum_fn(
  x: OnDeviceTraceTensor,
  axis: Sequence[int] | int | None,
  keepdims: bool,
) -> OnDeviceTraceTensor:
  """Sum ``x`` along ``axis`` for ``MinimalCoreEagerPrimitives``.

  Args:
      x: Input ``OnDeviceTraceTensor``.
      axis: Optional axis or sequence of axes.
      keepdims: Whether reduced axes remain size 1.

  Returns:
      Sum-reduced ``OnDeviceTraceTensor``.
  """
  return _trace_reduce_axes(x, axis, keepdims, op_kind=ReductionKind.SUM)


def _trace_mean_fn(
  x: OnDeviceTraceTensor,
  axis: Sequence[int] | int | None,
  keepdims: bool,
) -> OnDeviceTraceTensor:
  """Average ``x`` along ``axis`` for ``MinimalCoreEagerPrimitives``.

  Args:
      x: Input ``OnDeviceTraceTensor``.
      axis: Optional axis or sequence of axes.
      keepdims: Whether reduced axes remain size 1.

  Returns:
      Mean-reduced ``OnDeviceTraceTensor``.
  """
  return _trace_reduce_axes(x, axis, keepdims, op_kind=ReductionKind.MEAN)


_CORE_PRIMITIVES: MinimalCoreEagerPrimitives[OnDeviceTraceTensor] = MinimalCoreEagerPrimitives(
  zeros_fn=_trace_zeros,
  ones_fn=_trace_ones,
  array_fn=_trace_array,
  exp_fn=lambda x: _trace_unary(x, math.exp, UnaryMathOp(kind=UnaryMathKind.EXP)),
  log_fn=lambda x: _trace_unary(x, lambda v: math.log(max(1e-12, v)), UnaryMathOp(kind=UnaryMathKind.LOG)),
  sin_fn=lambda x: _trace_unary(x, math.sin, UnaryMathOp(kind=UnaryMathKind.SIN)),
  cos_fn=lambda x: _trace_unary(x, math.cos, UnaryMathOp(kind=UnaryMathKind.COS)),
  add_fn=lambda a, b: _trace_binary_pure(a, b, lambda u, v: u + v, BinaryMathOp(kind=BinaryMathKind.ADD)),
  multiply_fn=lambda a, b: _trace_binary_pure(a, b, lambda u, v: u * v, BinaryMathOp(kind=BinaryMathKind.MULTIPLY)),
  divide_fn=lambda a, b: _trace_binary_pure(
    a,
    b,
    lambda u, v: u / (v if abs(v) > 1e-12 else 1e-12),
    BinaryMathOp(kind=BinaryMathKind.DIVIDE),
  ),
  matmul_fn=_trace_matmul,
  reshape_fn=lambda x, shape: x.reshape(shape),
  transpose_fn=_trace_transpose,
  sum_fn=_trace_sum_fn,
  mean_fn=_trace_mean_fn,
)

ON_DEVICE_CORE_EAGER_DICT: CoreEagerDictionary[OnDeviceTraceTensor] = derive_core_eager_dictionary(_CORE_PRIMITIVES)

ON_DEVICE_EXT_MATH_DICT: ExtendedMathDictionary[OnDeviceTraceTensor] = derive_extended_math_dictionary(
  MinimalExtendedMathPrimitives(
    core=ON_DEVICE_CORE_EAGER_DICT,
    power_fn=lambda a, b: _trace_binary_pure(
      a,
      b,
      lambda u, v: math.copysign(abs(u) ** v, u) if u < 0.0 else (u**v if u > 0.0 or v >= 0.0 else 0.0),
      BinaryMathOp(kind=BinaryMathKind.POWER),
    ),
    atan2_fn=lambda a, b: _trace_binary_pure(a, b, math.atan2, BinaryMathOp(kind=BinaryMathKind.ATAN2)),
    floor_fn=lambda x: _trace_unary(x, lambda v: float(math.floor(v)), UnaryMathOp(kind=UnaryMathKind.FLOOR)),
    ceil_fn=lambda x: _trace_unary(x, lambda v: float(math.ceil(v)), UnaryMathOp(kind=UnaryMathKind.CEIL)),
    sign_fn=lambda x: _trace_unary(
      x,
      lambda v: 1.0 if v > 0.0 else (-1.0 if v < 0.0 else 0.0),
      UnaryMathOp(kind=UnaryMathKind.SIGN),
    ),
    erf_fn=lambda x: _trace_unary(x, math.erf, UnaryMathOp(kind=UnaryMathKind.ERF)),
    where_fn=_trace_where,
    less_fn=lambda a, b: _trace_binary_pure(
      a,
      b,
      lambda u, v: 1.0 if u < v else 0.0,
      BinaryMathOp(kind=BinaryMathKind.MINIMUM),
      out_dtype="bool",
    ),
  )
)

ON_DEVICE_NN_DICT: NeuralNetKernelDictionary[OnDeviceTraceTensor] = derive_nn_kernel_dictionary(
  MinimalNNPrimitives(
    core=ON_DEVICE_CORE_EAGER_DICT,
    ext_math=ON_DEVICE_EXT_MATH_DICT,
    max_reduce_fn=_trace_reduce_max,
  )
)

ON_DEVICE_TRACE_ALGEBRA_BUNDLE: BackendAlgebraBundle[OnDeviceTraceTensor, str, str] = BackendAlgebraBundle(
  backend_name="on_device_trace",
  spatial_layout=SpatialLayout.NCHW,
  core=ON_DEVICE_CORE_EAGER_DICT,
  math_ext=ON_DEVICE_EXT_MATH_DICT,
  nn=ON_DEVICE_NN_DICT,
)


def evaluate_trace_canonical_op(
  op: CanonicalOp,
  inputs: Sequence[OnDeviceTraceTensor],
) -> Result[CompilerDomainError, OnDeviceTraceTensor]:
  """Evaluate a closed ``CanonicalOp`` over ``OnDeviceTraceTensor`` inputs via ``ON_DEVICE_TRACE_ALGEBRA_BUNDLE``.

  Args:
      op: Closed ``CanonicalOp`` variant.
      inputs: Sequence of ``OnDeviceTraceTensor`` operands.

  Returns:
      ``Ok(OnDeviceTraceTensor)`` or ``Err(CompilerDomainError)``.
  """
  return ON_DEVICE_TRACE_ALGEBRA_BUNDLE.evaluate_op(op, inputs)


__all__ = [
  "ON_DEVICE_CORE_EAGER_DICT",
  "ON_DEVICE_EXT_MATH_DICT",
  "ON_DEVICE_NN_DICT",
  "ON_DEVICE_TENSOR_APPROX_EQ",
  "ON_DEVICE_TRACE_ALGEBRA_BUNDLE",
  "OnDeviceTraceTensor",
  "_TapeEntry",
  "evaluate_trace_canonical_op",
]
