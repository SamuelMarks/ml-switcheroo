"""Tests for the sealed MLIR type system, catamorphisms, and parser roundtrips."""

from __future__ import annotations

import pytest
from ml_switcheroo_ir import Err, Ok
from pydantic import ValidationError

from ml_switcheroo.core.mlir.types import (
  ComplexType,
  FloatType,
  FunctionType,
  IntegerType,
  MLIRType,
  TensorType,
  fold_mlir_type,
  format_mlir_tensor_type,
  parse_mlir_type,
  render_mlir_type,
)


def test_integer_float_complex_and_immutability() -> None:
  """Verify scalar MLIR types, string rendering, and frozen immutability."""
  i32 = IntegerType(32)
  assert i32.to_string() == "i32"
  assert IntegerType(1).to_string() == "i1"

  f32 = FloatType("f32")
  assert f32.to_string() == "f32"
  assert FloatType("bf16").to_string() == "bf16"

  c64 = ComplexType(FloatType("f64"))
  assert c64.to_string() == "complex<f64>"

  with pytest.raises((TypeError, ValidationError)):
    IntegerType.model_validate({"width": "not_an_int"})


def test_tensor_and_function_types() -> None:
  """Verify ``TensorType`` and ``FunctionType`` tuple normalization and rendering."""
  f32 = FloatType("f32")
  assert TensorType(f32, None).to_string() == "tensor<*xf32>"
  assert TensorType(f32, []).to_string() == "tensor<f32>"
  assert TensorType(f32, [10, 20]).shape == (10, 20)
  assert TensorType(f32, [10, 20]).to_string() == "tensor<10x20xf32>"
  assert TensorType(f32, [10, "?"]).to_string() == "tensor<10x?xf32>"

  t_f32 = TensorType(f32, None)
  t_i32 = TensorType(IntegerType(32), [10])
  assert FunctionType([], []).to_string() == "() -> ()"
  assert FunctionType([t_f32], [t_f32]).to_string() == "(tensor<*xf32>) -> tensor<*xf32>"
  assert (
    FunctionType([t_f32, t_i32], [t_i32, t_f32]).to_string()
    == "(tensor<*xf32>, tensor<10xi32>) -> (tensor<10xi32>, tensor<*xf32>)"
  )


def test_fold_and_parse_mlir_type_roundtrip_and_errors() -> None:
  """Verify ``fold_mlir_type`` and ``parse_mlir_type`` roundtrip and error paths."""
  samples: tuple[MLIRType, ...] = (
    IntegerType(1),
    IntegerType(64),
    FloatType("f16"),
    FloatType("bf16"),
    FloatType("!sw.unknown"),
    ComplexType(FloatType("f32")),
    TensorType(FloatType("f32"), None),
    TensorType(IntegerType(32), ()),
    TensorType(ComplexType(FloatType("f64")), (2, "?", -1, "N")),
    FunctionType((), ()),
    FunctionType((FloatType("f32"),), (IntegerType(32),)),
    FunctionType(
      (TensorType(FloatType("f32"), (4, 8)), FunctionType((IntegerType(8), FloatType("f16")), ())),
      (TensorType(IntegerType(1), None), ComplexType(FloatType("f32"))),
    ),
    FunctionType((FloatType("f32"),), (FunctionType((IntegerType(8),), (IntegerType(16),)),)),
  )

  for item in samples:
    rendered = render_mlir_type(item)
    assert parse_mlir_type(rendered) == Ok(item)

  node_count = fold_mlir_type(
    samples[-2],
    on_integer=lambda _i: 1,
    on_float=lambda _f: 1,
    on_complex=lambda _f, inner: 1 + inner,
    on_tensor=lambda elem, _shape: 1 + elem,
    on_function=lambda ins, outs: 1 + sum(ins) + sum(outs),
  )
  assert node_count == 10

  assert format_mlir_tensor_type([2, "N"], "int32") == "tensor<2xNxi32>"
  assert format_mlir_tensor_type(None, "float32") == "tensor<*xf32>"

  # Malformed error cases
  for invalid in (
    "",
    "f32 -> i32",
    "(bad scalar) -> i32",
    "(bad<) -> i32",
    "(f32) -> (bad<)",
    "(f32) -> bad<",
    "complex<f32",
    "complex<bad<>>",
    "complex<i32>",
    "tensor<f32",
    "tensor<>",
    "tensor<*xbad<>>",
    "tensor<2xbad<>>",
    "bad scalar",
  ):
    assert isinstance(parse_mlir_type(invalid), Err)
