"""Pure-Python Differentiable Tensor and `BackendAlgebraBundle` Facade for On-Device Tracing.

Re-exports ``OnDeviceTraceTensor``, ``ON_DEVICE_TRACE_ALGEBRA_BUNDLE``, ``CanonicalOp``
evaluators, and reverse-mode autodiff kernels implemented across:
- ``ml_switcheroo.core.tensor_core``
- ``ml_switcheroo.core.tensor_ops_math``
- ``ml_switcheroo.core.tensor_ops_nn``
"""

from __future__ import annotations

from ml_switcheroo.core.tensor_core import (
  ON_DEVICE_CORE_EAGER_DICT,
  ON_DEVICE_EXT_MATH_DICT,
  ON_DEVICE_NN_DICT,
  ON_DEVICE_TENSOR_APPROX_EQ,
  ON_DEVICE_TRACE_ALGEBRA_BUNDLE,
  OnDeviceTraceTensor,
  _TapeEntry,
  evaluate_trace_canonical_op,
)
from ml_switcheroo.core.tensor_ops_math import (
  _generate_seeded_values,
  _l2_norm,
  _prod,
)
from ml_switcheroo.core.tensor_ops_nn import (
  _check_all_finite,
  _ChexFiniteProtocol,
  _compute_loss,
  _conv_nd,
  _matmul_2d,
)

__all__ = [
  "ON_DEVICE_CORE_EAGER_DICT",
  "ON_DEVICE_EXT_MATH_DICT",
  "ON_DEVICE_NN_DICT",
  "ON_DEVICE_TENSOR_APPROX_EQ",
  "ON_DEVICE_TRACE_ALGEBRA_BUNDLE",
  "OnDeviceTraceTensor",
  "_ChexFiniteProtocol",
  "_TapeEntry",
  "_check_all_finite",
  "_compute_loss",
  "_conv_nd",
  "_generate_seeded_values",
  "_l2_norm",
  "_matmul_2d",
  "_prod",
  "evaluate_trace_canonical_op",
]
