"""Strict type stubs for `ml_switcheroo_compiler.backends.algebra_linalg_nn` (v0.0.4)."""

import dataclasses
import typing
from collections.abc import Callable, Sequence

from ml_switcheroo_compiler.backends.algebra_math import ExtendedMathDictionary
from ml_switcheroo_compiler.backends.typeclasses import CoreEagerTypeclass
from ml_switcheroo_compiler.core.errors import CompilerDomainError
from ml_switcheroo_ir import Eq, NonEmpty, Validation

TensorT = typing.TypeVar("TensorT")

@dataclasses.dataclass(frozen=True)
class SpectralLinalgDictionary(typing.Generic[TensorT]):
  """Explicit dictionary for matrix decompositions, linear solvers, and Fourier transforms.

  Attributes:
      svd_fn: Singular value decomposition `(x, full_matrices) -> (u, s, vh)`.
      qr_fn: QR factorization `x -> (q, r)`.
      cholesky_fn: Lower-triangular Cholesky factor `x -> L`.
      eigh_fn: Hermitian eigendecomposition `x -> (eigenvalues, eigenvectors)`.
      solve_fn: Linear system solver `(a, b) -> x`.
      inv_fn: Matrix inverse `a -> a^{-1}`.
      fft_fn: 1D complex Discrete Fourier Transform `(x, n, axis) -> TensorT`.
      ifft_fn: 1D inverse complex Discrete Fourier Transform `(x, n, axis) -> TensorT`.
      rfft_fn: 1D real-input Discrete Fourier Transform `(x, n, axis) -> TensorT`.
      irfft_fn: 1D inverse real Discrete Fourier Transform `(x, n, axis) -> TensorT`.
  """

  svd_fn: Callable[[TensorT, bool], tuple[TensorT, TensorT, TensorT]]
  qr_fn: Callable[[TensorT], tuple[TensorT, TensorT]]
  cholesky_fn: Callable[[TensorT], TensorT]
  eigh_fn: Callable[[TensorT], tuple[TensorT, TensorT]]
  solve_fn: Callable[[TensorT, TensorT], TensorT]
  inv_fn: Callable[[TensorT], TensorT]
  fft_fn: Callable[[TensorT, int | None, int], TensorT]
  ifft_fn: Callable[[TensorT, int | None, int], TensorT]
  rfft_fn: Callable[[TensorT, int | None, int], TensorT]
  irfft_fn: Callable[[TensorT, int | None, int], TensorT]

@dataclasses.dataclass(frozen=True)
class MinimalNNPrimitives(typing.Generic[TensorT]):
  """Minimal Complete Definition basis deriving `NeuralNetKernelDictionary[TensorT]`.

  Attributes:
      core: Core eager dictionary over `TensorT`.
      ext_math: Extended math dictionary over `TensorT`.
      max_reduce_fn: Optional axis max reduction for numerically shifted softmax.
      relu_fn: Optional ReLU override.
      sigmoid_fn: Optional logistic sigmoid override.
      silu_fn: Optional SiLU/Swish override.
      gelu_fn: Optional exact GELU override.
      softmax_fn: Optional softmax override.
      log_softmax_fn: Optional log-softmax override.
  """

  core: CoreEagerTypeclass[TensorT]
  ext_math: ExtendedMathDictionary[TensorT]
  max_reduce_fn: Callable[[TensorT, Sequence[int] | int | None, bool], TensorT] | None = ...
  relu_fn: Callable[[TensorT], TensorT] | None = ...
  sigmoid_fn: Callable[[TensorT], TensorT] | None = ...
  silu_fn: Callable[[TensorT], TensorT] | None = ...
  gelu_fn: Callable[[TensorT], TensorT] | None = ...
  softmax_fn: Callable[[TensorT, int], TensorT] | None = ...
  log_softmax_fn: Callable[[TensorT, int], TensorT] | None = ...

@dataclasses.dataclass(frozen=True)
class NeuralNetKernelDictionary(typing.Generic[TensorT]):
  """Complete neural network activation and normalization kernel dictionary over `TensorT`.

  Attributes:
      relu_fn: Rectified Linear Unit `max(0, x)`.
      sigmoid_fn: Logistic sigmoid `1 / (1 + exp(-x))`.
      silu_fn: Sigmoid Linear Unit `x * sigmoid(x)`.
      gelu_fn: Gaussian Error Linear Unit.
      softmax_fn: Normalized exponential along `axis`.
      log_softmax_fn: Logarithm of softmax along `axis`.
  """

  relu_fn: Callable[[TensorT], TensorT]
  sigmoid_fn: Callable[[TensorT], TensorT]
  silu_fn: Callable[[TensorT], TensorT]
  gelu_fn: Callable[[TensorT], TensorT]
  softmax_fn: Callable[[TensorT, int], TensorT]
  log_softmax_fn: Callable[[TensorT, int], TensorT]

def derive_nn_kernel_dictionary(basis: MinimalNNPrimitives[TensorT]) -> NeuralNetKernelDictionary[TensorT]:
  """Derive a complete `NeuralNetKernelDictionary[TensorT]` from `MinimalNNPrimitives`.

  Args:
      basis: Minimal core + extended math basis and optional kernel overrides.

  Returns:
      Derived `NeuralNetKernelDictionary[TensorT]`.
  """

@dataclasses.dataclass(frozen=True)
class CollectivesDictionary(typing.Generic[TensorT]):
  """SPMD collective communication dictionary over `TensorT`.

  Attributes:
      all_reduce_fn: Collective all-reduce `(tensor, reduce_op) -> TensorT`.
      all_gather_fn: Collective all-gather `(tensor, axis) -> TensorT`.
      reduce_scatter_fn: Collective reduce-scatter `(tensor, reduce_op, axis) -> TensorT`.
      broadcast_fn: Collective broadcast from root rank `(tensor, root_rank) -> TensorT`.
  """

  all_reduce_fn: Callable[[TensorT, str], TensorT]
  all_gather_fn: Callable[[TensorT, int], TensorT]
  reduce_scatter_fn: Callable[[TensorT, str, int], TensorT]
  broadcast_fn: Callable[[TensorT, int], TensorT]

def verify_nn_kernel_laws(
  core: CoreEagerTypeclass[TensorT],
  nn_dict: NeuralNetKernelDictionary[TensorT],
  approx_eq: Eq[TensorT],
  label: str = ...,
) -> Validation[NonEmpty[CompilerDomainError], None]:
  """Verify ReLU idempotence, softmax partition-of-unity, and `log_softmax` consistency laws.

  Args:
      core: Core eager dictionary over `TensorT`.
      nn_dict: Neural network kernel dictionary under verification.
      approx_eq: Approximate tensor equality witness.
      label: Subsystem label included in diagnostics.

  Returns:
      `Valid(None)` when all laws hold, else `Invalid(NonEmpty[CompilerDomainError])`.
  """

__all__ = [
  "CollectivesDictionary",
  "MinimalNNPrimitives",
  "NeuralNetKernelDictionary",
  "SpectralLinalgDictionary",
  "derive_nn_kernel_dictionary",
  "verify_nn_kernel_laws",
]
