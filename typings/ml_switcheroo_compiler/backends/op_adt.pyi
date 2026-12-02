"""Strict type stubs for `ml_switcheroo_compiler.backends.op_adt` (v0.0.4)."""

import dataclasses
import enum
import typing
from collections.abc import Sequence

from ml_switcheroo_compiler.backends.algebra_linalg_nn import NeuralNetKernelDictionary
from ml_switcheroo_compiler.backends.algebra_math import (
  ComparisonAndLogicDictionary,
  ExtendedMathDictionary,
)
from ml_switcheroo_compiler.backends.algebra_shape import ShapeAndIndexingDictionary
from ml_switcheroo_compiler.backends.typeclasses import CoreEagerTypeclass
from ml_switcheroo_compiler.core.errors import CompilerDomainError
from ml_switcheroo_ir import LogicalNode, Result

TensorT = typing.TypeVar("TensorT")

class CreationKind(str, enum.Enum):
  """Closed enumeration of zero-input dense tensor creation primitives."""

  ZEROS = "Zeros"
  ONES = "Ones"

class UnaryMathKind(str, enum.Enum):
  """Closed enumeration of unary mathematical primitives."""

  ABS = "Abs"
  EXP = "Exp"
  LOG = "Log"
  SQRT = "Sqrt"
  SIN = "Sin"
  COS = "Cos"
  TANH = "Tanh"
  SIGN = "Sign"
  FLOOR = "Floor"
  CEIL = "Ceil"
  CBRT = "Cbrt"
  DEG2RAD = "Deg2Rad"
  RAD2DEG = "Rad2Deg"
  FIX = "Fix"
  EXPM1 = "Expm1"
  LOG1P = "Log1p"
  SINH = "Sinh"
  COSH = "Cosh"
  RSQRT = "Rsqrt"
  ERF = "Erf"

class BinaryMathKind(str, enum.Enum):
  """Closed enumeration of binary arithmetic and matrix primitives."""

  ADD = "Add"
  SUBTRACT = "Subtract"
  MULTIPLY = "Multiply"
  DIVIDE = "Divide"
  MATMUL = "MatMul"
  POWER = "Power"
  ATAN2 = "Atan2"
  HYPOT = "Hypot"
  MAXIMUM = "Maximum"
  MINIMUM = "Minimum"

class ReductionKind(str, enum.Enum):
  """Closed enumeration of axis reduction primitives."""

  SUM = "Sum"
  MEAN = "Mean"

class ActivationKind(str, enum.Enum):
  """Closed enumeration of elementwise neural network activation primitives."""

  RELU = "Relu"
  SIGMOID = "Sigmoid"
  SILU = "Silu"
  GELU = "Gelu"

@dataclasses.dataclass(frozen=True)
class CreationOp:
  """Constant-shape tensor allocation variant of `CanonicalOp`.

  Attributes:
      kind: Creation kind (`CreationKind.ZEROS` or `CreationKind.ONES`).
      shape: Static output dimension tuple.
      dtype: Optional scalar dtype string.
  """

  kind: CreationKind
  shape: tuple[int, ...]
  dtype: str | None = ...

@dataclasses.dataclass(frozen=True)
class UnaryMathOp:
  """Single-input elementwise math variant of `CanonicalOp`.

  Attributes:
      kind: `UnaryMathKind` discriminator.
  """

  kind: UnaryMathKind

@dataclasses.dataclass(frozen=True)
class BinaryMathOp:
  """Two-input elementwise or matrix math variant of `CanonicalOp`.

  Attributes:
      kind: `BinaryMathKind` discriminator.
  """

  kind: BinaryMathKind

@dataclasses.dataclass(frozen=True)
class WhereSelectOp:
  """Ternary elementwise `where(condition, x, y)` selection variant of `CanonicalOp`."""

@dataclasses.dataclass(frozen=True)
class ReductionOp:
  """Axis reduction (`sum` / `mean`) variant of `CanonicalOp`.

  Attributes:
      kind: `ReductionKind` discriminator.
      axis: Optional axis or tuple of axes to reduce.
      keepdims: Whether reduced axes are preserved with extent 1.
  """

  kind: ReductionKind
  axis: tuple[int, ...] | int | None = ...
  keepdims: bool = ...

@dataclasses.dataclass(frozen=True)
class ReshapeOp:
  """Static reshape variant of `CanonicalOp`.

  Attributes:
      shape: Target dimension tuple.
  """

  shape: tuple[int, ...]

@dataclasses.dataclass(frozen=True)
class TransposeOp:
  """Axis permutation variant of `CanonicalOp`.

  Attributes:
      axes: Optional explicit axis permutation tuple.
  """

  axes: tuple[int, ...] | None = ...

@dataclasses.dataclass(frozen=True)
class FlipOp:
  """Axis reversal variant of `CanonicalOp`.

  Attributes:
      axis: Optional axis or tuple of axes to reverse.
  """

  axis: tuple[int, ...] | int | None = ...

@dataclasses.dataclass(frozen=True)
class ActivationOp:
  """Elementwise neural network activation variant of `CanonicalOp`.

  Attributes:
      kind: `ActivationKind` discriminator.
  """

  kind: ActivationKind

@dataclasses.dataclass(frozen=True)
class SoftmaxOp:
  """Normalized softmax or log-softmax variant of `CanonicalOp`.

  Attributes:
      axis: Normalization axis index.
      logarithmic: When `True`, computes `log_softmax` instead of `softmax`.
  """

  axis: int = ...
  logarithmic: bool = ...

ShapeIndexOp: typing.TypeAlias = ReshapeOp | TransposeOp | FlipOp
NeuralNetOp: typing.TypeAlias = ActivationOp | SoftmaxOp
CanonicalOp: typing.TypeAlias = (
  CreationOp | UnaryMathOp | BinaryMathOp | WhereSelectOp | ReductionOp | ShapeIndexOp | NeuralNetOp
)

@dataclasses.dataclass(frozen=True)
class OpEvalDictionaries(typing.Generic[TensorT]):
  """Dictionary record bundling core and optional domain witnesses for `evaluate_canonical_op`.

  Attributes:
      backend_name: Canonical backend identifier.
      core: Mandatory `CoreEagerTypeclass[TensorT]` dictionary.
      comparison: Optional `ComparisonAndLogicDictionary[TensorT]` witness.
      math_ext: Optional `ExtendedMathDictionary[TensorT]` witness.
      shape_idx: Optional `ShapeAndIndexingDictionary[TensorT]` witness.
      nn: Optional `NeuralNetKernelDictionary[TensorT]` witness.
  """

  backend_name: str
  core: CoreEagerTypeclass[TensorT]
  comparison: ComparisonAndLogicDictionary[TensorT] | None = ...
  math_ext: ExtendedMathDictionary[TensorT] | None = ...
  shape_idx: ShapeAndIndexingDictionary[TensorT] | None = ...
  nn: NeuralNetKernelDictionary[TensorT] | None = ...

def parse_node_to_canonical_op(node: LogicalNode) -> Result[CompilerDomainError, CanonicalOp]:
  """Parse a `LogicalNode` into a closed `CanonicalOp` variant or return `Err(CompilerDomainError)`.

  Args:
      node: IR `LogicalNode` carrying `op_type` and `metadata`.

  Returns:
      `Ok(CanonicalOp)` or `Err(CompilerDomainError)`.
  """

def evaluate_canonical_op(
  dicts: OpEvalDictionaries[TensorT],
  op: CanonicalOp,
  inputs: Sequence[TensorT],
) -> Result[CompilerDomainError, TensorT]:
  """Dispatch closed `CanonicalOp` exhaustively against `dicts` over `inputs`.

  Args:
      dicts: Explicit backend evaluation dictionaries.
      op: Closed `CanonicalOp` algebraic operation value.
      inputs: Ordered input tensor sequence.

  Returns:
      `Ok(TensorT)` evaluated result or `Err(CompilerDomainError)`.
  """

__all__ = [
  "ActivationKind",
  "ActivationOp",
  "BinaryMathKind",
  "BinaryMathOp",
  "CanonicalOp",
  "CreationKind",
  "CreationOp",
  "FlipOp",
  "NeuralNetOp",
  "OpEvalDictionaries",
  "ReductionKind",
  "ReductionOp",
  "ReshapeOp",
  "ShapeIndexOp",
  "SoftmaxOp",
  "TransposeOp",
  "UnaryMathKind",
  "UnaryMathOp",
  "WhereSelectOp",
  "evaluate_canonical_op",
  "parse_node_to_canonical_op",
]
