"""Strict type stubs for `ml_switcheroo_compiler.core.dtype` (v0.0.4)."""

import enum

from ml_switcheroo_compiler.core.errors import DTypeValidationError as DTypeValidationError
from ml_switcheroo_ir import Codec, Eq, HashableWitness, Ord, Pretty, PythonExprEmit, Result

class DType(str, enum.Enum):
  """Canonical scalar data types supported by `ml-switcheroo-compiler`."""

  float64 = "float64"
  float32 = "float32"
  float16 = "float16"
  bfloat16 = "bfloat16"
  float8_e4m3b11fnuz = "float8_e4m3b11fnuz"
  float8_e4m3fn = "float8_e4m3fn"
  fp8_e4m3fn = "fp8_e4m3fn"
  float8_e4m3fnuz = "fp8_e4m3fnuz"
  fp8_e4m3fnuz = float8_e4m3fnuz
  float8_e5m2 = "float8_e5m2"
  fp8_e5m2 = "fp8_e5m2"
  float8_e5m2fnuz = "fp8_e5m2fnuz"
  fp8_e5m2fnuz = float8_e5m2fnuz
  complex64 = "complex64"
  complex128 = "complex128"
  int64 = "int64"
  int32 = "int32"
  int16 = "int16"
  int8 = "int8"
  int4 = "int4"
  int2 = "int2"
  uint64 = "uint64"
  uint32 = "uint32"
  uint16 = "uint16"
  uint8 = "uint8"
  uint4 = "uint4"
  qint8 = "qint8"
  quint8 = "quint8"
  qint4 = "qint4"
  bool = "bool"
  string = "string"
  object_ = "object"
  Float64 = float64
  Float32 = float32
  Float16 = float16
  BFloat16 = bfloat16
  Float8E4M3B11FNUZ = float8_e4m3b11fnuz
  Float8E4M3FN = float8_e4m3fn
  Float8E4M3FNUZ = fp8_e4m3fnuz
  Float8E5M2 = float8_e5m2
  Float8E5M2FNUZ = fp8_e5m2fnuz
  Complex64 = complex64
  Complex128 = complex128
  Int64 = int64
  Int32 = int32
  Int16 = int16
  Int8 = int8
  Int4 = int4
  UInt64 = uint64
  UInt32 = uint32
  UInt16 = uint16
  UInt8 = uint8
  UInt4 = uint4
  Bool = bool
  String = string
  Object = object_

  @classmethod
  def from_str(cls, val: str) -> DType:
    """Parse a canonical or framework-aliased dtype string into `DType`.

    Args:
        val: Raw dtype identifier string.

    Returns:
        Resolved `DType` enum member.
    """

class QuantDType(enum.Enum):
  """Quantized integer data types."""

  QInt8 = "qint8"
  QUInt8 = "quint8"
  QInt4 = "qint4"

def validate_dtype_for_op(op_name: str, dtype: DType | str) -> tuple[bool, str | None]:
  """Check whether `dtype` is valid for operation `op_name`.

  Args:
      op_name: Canonical operation identifier.
      dtype: Candidate `DType` or dtype string.

  Returns:
      Pair `(is_valid, error_message_or_none)`.
  """

def check_dtype_for_op(op_name: str, dtype: DType | str) -> None:
  """Assert that `dtype` is supported by operation `op_name`.

  Args:
      op_name: Canonical operation identifier.
      dtype: Candidate `DType` or dtype string.
  """

def parse_dtype_result(val: DType | str) -> Result[DTypeValidationError, DType]:
  """Parse `val` into `DType` returning a pure `Result`.

  Args:
      val: Candidate `DType` or dtype string.

  Returns:
      `Ok(DType)` on valid input or `Err(DTypeValidationError)` on failure.
  """

COMPILER_DTYPE_EQ: Eq[DType]
COMPILER_DTYPE_HASH: HashableWitness[DType]
COMPILER_DTYPE_ORD: Ord[DType]
COMPILER_DTYPE_PRETTY: Pretty[DType]
COMPILER_DTYPE_PYTHON_EMIT: PythonExprEmit[DType]
COMPILER_DTYPE_STR_CODEC: Codec[str, DType]

__all__ = [
  "COMPILER_DTYPE_EQ",
  "COMPILER_DTYPE_HASH",
  "COMPILER_DTYPE_ORD",
  "COMPILER_DTYPE_PRETTY",
  "COMPILER_DTYPE_PYTHON_EMIT",
  "COMPILER_DTYPE_STR_CODEC",
  "DType",
  "DTypeValidationError",
  "QuantDType",
  "check_dtype_for_op",
  "parse_dtype_result",
  "validate_dtype_for_op",
]
