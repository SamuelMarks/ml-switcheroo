"""Sealed MLIR Type System with Frozen Models, Catamorphisms, and Parser Roundtrips.

Defines the closed ``MLIRType`` sum type over five frozen Pydantic models:
- :class:`IntegerType`
- :class:`FloatType`
- :class:`ComplexType`
- :class:`TensorType`
- :class:`FunctionType`

Also provides :func:`fold_mlir_type`, :func:`render_mlir_type`, and :func:`parse_mlir_type`.
"""

from __future__ import annotations

import typing
from collections.abc import Callable, Sequence

import pydantic
from ml_switcheroo_compiler.contracts.iso import CheckedIso, codec_to_checked_iso
from ml_switcheroo_ir import Codec, CodecError, EndoRewrite, Err, Ok, RecursiveFold, Result
from typing_extensions import assert_never

from ml_switcheroo.core.compiler.ir import DimensionType, format_symbolic_dimension, is_non_bool_int

T = typing.TypeVar("T")

_DTYPE_TO_MLIR_ELEMENT: dict[str, str] = {
  "float16": "f16",
  "f16": "f16",
  "bfloat16": "bf16",
  "bf16": "bf16",
  "float32": "f32",
  "f32": "f32",
  "float64": "f64",
  "f64": "f64",
  "int8": "i8",
  "i8": "i8",
  "int16": "i16",
  "i16": "i16",
  "int32": "i32",
  "i32": "i32",
  "int64": "i64",
  "i64": "i64",
  "bool": "i1",
  "i1": "i1",
}


class IntegerType(pydantic.BaseModel):
  """Represent an MLIR Integer Type (e.g., ``i1``, ``i32``, ``i64``).

  Attributes:
      width: Bit width of the integer type (`int`).
  """

  model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

  width: int

  def __init__(self, width: int) -> None:
    """Initialize ``IntegerType``.

    Args:
        width: Bit width of the integer type.
    """
    super().__init__(width=width)

  def to_string(self) -> str:
    """Return canonical MLIR string representation (e.g., ``'i32'``).

    Returns:
        Canonical MLIR integer type string.
    """
    return render_mlir_type(self)


class FloatType(pydantic.BaseModel):
  """Represent an MLIR Float or opaque scalar dialect type (e.g., ``f32``, ``f64``, ``bf16``).

  Attributes:
      name: Canonical MLIR float/scalar type identifier (`str`).
  """

  model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

  name: str

  def __init__(self, name: str) -> None:
    """Initialize ``FloatType``.

    Args:
        name: MLIR float type name.
    """
    super().__init__(name=name)

  def to_string(self) -> str:
    """Return canonical MLIR string representation (e.g., ``'f32'``).

    Returns:
        Canonical MLIR float type string.
    """
    return render_mlir_type(self)


class ComplexType(pydantic.BaseModel):
  """Represent an MLIR Complex Type (e.g., ``complex<f32>``).

  Attributes:
      element_type: Scalar :class:`FloatType` component of the complex number.
  """

  model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

  element_type: FloatType

  def __init__(self, element_type: FloatType) -> None:
    """Initialize ``ComplexType``.

    Args:
        element_type: Element ``FloatType`` of the complex type.
    """
    super().__init__(element_type=element_type)

  def to_string(self) -> str:
    """Return canonical MLIR string representation (e.g., ``'complex<f32>'``).

    Returns:
        Canonical MLIR complex type string.
    """
    return render_mlir_type(self)


class TensorType(pydantic.BaseModel):
  """Represent an MLIR Tensor Type (e.g., ``tensor<2x?xi32>`` or ``tensor<*xf32>``).

  Attributes:
      element_type: Element ``MLIRType`` of the tensor.
      shape: Optional immutable tuple of static/symbolic dimensions (``None`` for unranked ``*``).
  """

  model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

  element_type: MLIRType
  shape: tuple[int | str, ...] | None = None

  def __init__(
    self,
    element_type: MLIRType,
    shape: Sequence[int | str] | None = None,
  ) -> None:
    """Initialize ``TensorType``.

    Args:
        element_type: Element ``MLIRType``.
        shape: Optional sequence of dimension sizes or symbols (normalized to ``tuple``).
    """
    norm_shape = tuple(shape) if shape is not None else None
    super().__init__(element_type=element_type, shape=norm_shape)

  def to_string(self) -> str:
    """Return canonical MLIR string representation (e.g., ``'tensor<2x?xf32>'``).

    Returns:
        Canonical MLIR tensor type string.
    """
    return render_mlir_type(self)


class FunctionType(pydantic.BaseModel):
  """Represent an MLIR Function Type (e.g., ``(tensor<f32>) -> tensor<f32>``).

  Attributes:
      inputs: Immutable tuple of input ``MLIRType`` specifications.
      results: Immutable tuple of result ``MLIRType`` specifications.
  """

  model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

  inputs: tuple[MLIRType, ...]
  results: tuple[MLIRType, ...]

  def __init__(self, inputs: Sequence[MLIRType], results: Sequence[MLIRType]) -> None:
    """Initialize ``FunctionType``.

    Args:
        inputs: Sequence of input ``MLIRType`` instances.
        results: Sequence of result ``MLIRType`` instances.
    """
    super().__init__(inputs=tuple(inputs), results=tuple(results))

  def to_string(self) -> str:
    """Return canonical MLIR function type string.

    Returns:
        Canonical MLIR function signature string.
    """
    return render_mlir_type(self)


MLIRType: typing.TypeAlias = IntegerType | FloatType | ComplexType | TensorType | FunctionType

TensorType.model_rebuild()
FunctionType.model_rebuild()


def _map_mlir_type_children(
  mlir_type: MLIRType,
  fn: Callable[[MLIRType], MLIRType],
) -> MLIRType:
  """Map ``fn`` across the immediate child ``MLIRType`` fields of ``mlir_type``.

  Args:
      mlir_type: Closed ``MLIRType`` instance.
      fn: Single-layer ``MLIRType`` endomorphism.

  Returns:
      Rebuilt ``MLIRType`` with immediate children mapped.
  """
  match mlir_type:
    case IntegerType() | FloatType():
      return mlir_type
    case ComplexType(element_type=elem):
      mapped_elem = fn(elem)
      return ComplexType(element_type=mapped_elem if isinstance(mapped_elem, FloatType) else elem)
    case TensorType(element_type=elem, shape=shape):
      return TensorType(element_type=fn(elem), shape=shape)
    case FunctionType(inputs=ins, results=outs):
      return FunctionType(
        inputs=tuple(fn(i) for i in ins),
        results=tuple(fn(o) for o in outs),
      )
    case _ as unreachable:
      assert_never(unreachable)


MLIR_TYPE_ENDO_REWRITE: EndoRewrite[MLIRType] = EndoRewrite(map_children=_map_mlir_type_children)


def make_mlir_type_fold(
  *,
  on_integer: Callable[[IntegerType], T],
  on_float: Callable[[FloatType], T],
  on_complex: Callable[[FloatType, T], T],
  on_tensor: Callable[[T, tuple[int | str, ...] | None], T],
  on_function: Callable[[tuple[T, ...], tuple[T, ...]], T],
) -> RecursiveFold[MLIRType, T]:
  """Construct a lawful ``RecursiveFold[MLIRType, T]`` witness from branch eliminators.

  Args:
      on_integer: Leaf handler for :class:`IntegerType`.
      on_float: Leaf handler for :class:`FloatType`.
      on_complex: Algebra for :class:`ComplexType` receiving ``(element_type, folded_element)``.
      on_tensor: Algebra for :class:`TensorType` receiving ``(folded_element, shape)``.
      on_function: Algebra for :class:`FunctionType` receiving ``(folded_inputs, folded_results)``.

  Returns:
      ``RecursiveFold[MLIRType, T]`` catamorphism witness.
  """

  def _step(curr: MLIRType, recurse: Callable[[MLIRType], T]) -> T:
    """Apply one open-recursive fold step over ``curr``.

    Args:
        curr: Current ``MLIRType`` node.
        recurse: Open-recursive sub-expression folder.

    Returns:
        Folded ``T`` result.
    """
    match curr:
      case IntegerType():
        return on_integer(curr)
      case FloatType():
        return on_float(curr)
      case ComplexType(element_type=elem):
        return on_complex(elem, recurse(elem))
      case TensorType(element_type=elem, shape=shape):
        return on_tensor(recurse(elem), shape)
      case FunctionType(inputs=ins, results=outs):
        return on_function(
          tuple(recurse(i) for i in ins),
          tuple(recurse(o) for o in outs),
        )
      case _ as unreachable:
        assert_never(unreachable)

  return RecursiveFold(fold_step=_step)


def fold_mlir_type(
  mlir_type: MLIRType,
  *,
  on_integer: Callable[[IntegerType], T],
  on_float: Callable[[FloatType], T],
  on_complex: Callable[[FloatType, T], T],
  on_tensor: Callable[[T, tuple[int | str, ...] | None], T],
  on_function: Callable[[tuple[T, ...], tuple[T, ...]], T],
) -> T:
  """Catamorphism recursively folding a closed ``MLIRType`` into ``T`` via :func:`make_mlir_type_fold`.

  Args:
      mlir_type: Closed ``MLIRType`` value to fold.
      on_integer: Leaf handler for :class:`IntegerType`.
      on_float: Leaf handler for :class:`FloatType`.
      on_complex: Algebra for :class:`ComplexType` receiving ``(element_type, folded_element)``.
      on_tensor: Algebra for :class:`TensorType` receiving ``(folded_element, shape)``.
      on_function: Algebra for :class:`FunctionType` receiving ``(folded_inputs, folded_results)``.

  Returns:
      Folded value of type ``T``.
  """
  return make_mlir_type_fold(
    on_integer=on_integer,
    on_float=on_float,
    on_complex=on_complex,
    on_tensor=on_tensor,
    on_function=on_function,
  ).fold(mlir_type)


def _render_tensor_algebra(elem_str: str, shape: tuple[int | str, ...] | None) -> str:
  """Format a folded tensor element type and shape tuple into MLIR syntax.

  Args:
      elem_str: Rendered element type string.
      shape: Optional dimension tuple.

  Returns:
      MLIR ``tensor<...>`` string.
  """
  if shape is None:
    return f"tensor<*x{elem_str}>"
  if len(shape) == 0:
    return f"tensor<{elem_str}>"
  shape_prefix = "x".join(str(dim) for dim in shape)
  return f"tensor<{shape_prefix}x{elem_str}>"


def _render_function_algebra(inputs: tuple[str, ...], results: tuple[str, ...]) -> str:
  """Format folded function input and result type tuples into MLIR syntax.

  Args:
      inputs: Rendered input type strings.
      results: Rendered result type strings.

  Returns:
      MLIR ``(...) -> ...`` function type string.
  """
  in_str = ", ".join(inputs)
  if len(results) == 0:
    out_str = "()"
  elif len(results) == 1:
    out_str = results[0]
  else:
    out_str = f"({', '.join(results)})"
  return f"({in_str}) -> {out_str}"


MLIR_TYPE_RENDER_FOLD: RecursiveFold[MLIRType, str] = make_mlir_type_fold(
  on_integer=lambda i: f"i{i.width}",
  on_float=lambda f: f.name,
  on_complex=lambda _f, inner: f"complex<{inner}>",
  on_tensor=_render_tensor_algebra,
  on_function=_render_function_algebra,
)


def _canonicalize_single_mlir_type(mlir_type: MLIRType) -> MLIRType:
  """Normalize tensor symbolic dimension tokens on a single ``MLIRType`` node.

  Args:
      mlir_type: ``MLIRType`` node after child rewrites.

  Returns:
      Canonicalized ``MLIRType`` node.
  """
  if isinstance(mlir_type, TensorType) and mlir_type.shape is not None:
    norm_dims: list[int | str] = []
    for dim in mlir_type.shape:
      if isinstance(dim, str):
        stripped = dim.strip()
        norm_dims.append(int(stripped) if stripped.isdigit() else (stripped if stripped else "?"))
      else:
        norm_dims.append(dim)
    return TensorType(element_type=mlir_type.element_type, shape=tuple(norm_dims))
  return mlir_type


def canonicalize_mlir_type(mlir_type: MLIRType) -> MLIRType:
  """Canonicalize ``mlir_type`` bottom-up via :data:`MLIR_TYPE_ENDO_REWRITE`.

  Args:
      mlir_type: Root ``MLIRType`` expression.

  Returns:
      Canonicalized ``MLIRType`` with normalized tensor dimensions.
  """
  return MLIR_TYPE_ENDO_REWRITE.bottom_up(mlir_type, _canonicalize_single_mlir_type)


def render_mlir_type(mlir_type: MLIRType) -> str:
  """Render ``mlir_type`` to its canonical MLIR syntax string via :data:`MLIR_TYPE_RENDER_FOLD`.

  Args:
      mlir_type: Closed ``MLIRType`` to render.

  Returns:
      Canonical MLIR type string.
  """
  return MLIR_TYPE_RENDER_FOLD.fold(mlir_type)


def _split_top_level(text: str, sep: str) -> list[str]:
  """Split ``text`` on ``sep`` only when outside nested ``(...)`` and ``<...>`` delimiters.

  Args:
      text: Source text to split.
      sep: Single-character delimiter.

  Returns:
      List of split segments.
  """
  parts: list[str] = []
  cur: list[str] = []
  paren_depth = 0
  angle_depth = 0
  idx = 0
  while idx < len(text):
    ch = text[idx]
    if ch == "-" and idx + 1 < len(text) and text[idx + 1] == ">":
      cur.append("->")
      idx += 2
      continue
    if ch == "(":
      paren_depth += 1
      cur.append(ch)
    elif ch == ")":
      paren_depth -= 1
      cur.append(ch)
    elif ch == "<":
      angle_depth += 1
      cur.append(ch)
    elif ch == ">":
      angle_depth -= 1
      cur.append(ch)
    elif ch == sep and paren_depth == 0 and angle_depth == 0:
      parts.append("".join(cur).strip())
      cur = []
    else:
      cur.append(ch)
    idx += 1
  parts.append("".join(cur).strip())
  return parts


def _find_top_level_arrow(text: str) -> int:
  """Locate a top-level ``->`` arrow outside nested ``<...>`` and ``(...)`` groups.

  Args:
      text: Candidate MLIR function type string.

  Returns:
      Character index of ``->``, or ``-1`` if absent at top level.
  """
  paren_depth = 0
  angle_depth = 0
  idx = 0
  while idx < len(text) - 1:
    ch = text[idx]
    if ch == "-" and text[idx + 1] == ">":
      if paren_depth == 0 and angle_depth == 0:
        return idx
      idx += 2
      continue
    if ch == "(":
      paren_depth += 1
    elif ch == ")":
      paren_depth -= 1
    elif ch == "<":
      angle_depth += 1
    elif ch == ">":
      angle_depth -= 1
    idx += 1
  return -1


def _parse_type_list(inner: str) -> Result[str, tuple[MLIRType, ...]]:
  """Parse comma-delimited top-level MLIR types inside ``(...)``.

  Args:
      inner: Inner comma-separated type string without outer parentheses.

  Returns:
      ``Ok(tuple_of_types)`` or ``Err(reason)``.
  """
  stripped = inner.strip()
  if not stripped:
    return Ok(())
  parsed_items: list[MLIRType] = []
  for part in _split_top_level(stripped, ","):
    res = parse_mlir_type(part)
    if isinstance(res, Err):
      return res
    parsed_items.append(res.value)
  return Ok(tuple(parsed_items))


def _split_tensor_dims_and_element(body: str) -> tuple[list[int | str], str]:
  """Split an MLIR ``tensor<...>`` body into dimension tokens and trailing element type string.

  Stops splitting on ``x`` as soon as the remainder begins a structured element type
  (``complex<``, ``tensor<``, or ``(``) or has no remaining ``x`` separator.

  Args:
      body: Non-empty ranked ``tensor<...>`` body text.

  Returns:
      Tuple of ``(parsed_dimensions, element_type_text)``.
  """
  dims: list[int | str] = []
  rest = body
  while not rest.startswith(("complex<", "tensor<", "(")):
    sep_idx = rest.find("x")
    if sep_idx == -1:
      break
    raw_dim = rest[:sep_idx]
    if raw_dim.isdigit() or (raw_dim.startswith("-") and raw_dim[1:].isdigit()):
      dims.append(int(raw_dim))
    else:
      dims.append(raw_dim)
    rest = rest[sep_idx + 1 :]
  return dims, rest


def _parse_function_mlir_type(clean: str, arrow_idx: int) -> Result[str, MLIRType]:
  """Parse an MLIR ``(...) -> ...`` function signature string.

  Args:
      clean: Trimmed MLIR function type text.
      arrow_idx: Character index of the top-level ``->`` arrow.

  Returns:
      ``Ok(FunctionType)`` or ``Err(reason)``.
  """
  lhs = clean[:arrow_idx].strip()
  rhs = clean[arrow_idx + 2 :].strip()
  if not (lhs.startswith("(") and lhs.endswith(")")):
    return Err(f"Invalid function input signature: '{lhs}'.")
  in_res = _parse_type_list(lhs[1:-1])
  if isinstance(in_res, Err):
    return in_res
  if rhs.startswith("(") and rhs.endswith(")") and _find_top_level_arrow(rhs) == -1:
    out_res = _parse_type_list(rhs[1:-1])
    if isinstance(out_res, Err):
      return out_res
    return Ok(FunctionType(inputs=in_res.value, results=out_res.value))
  single_out = parse_mlir_type(rhs)
  if isinstance(single_out, Err):
    return single_out
  return Ok(FunctionType(inputs=in_res.value, results=(single_out.value,)))


def _parse_complex_mlir_type(clean: str) -> Result[str, MLIRType]:
  """Parse an MLIR ``complex<...>`` type string.

  Args:
      clean: Trimmed MLIR complex type text.

  Returns:
      ``Ok(ComplexType)`` or ``Err(reason)``.
  """
  if not clean.endswith(">"):
    return Err(f"Unclosed complex type: '{clean}'.")
  elem_res = parse_mlir_type(clean[len("complex<") : -1])
  if isinstance(elem_res, Err):
    return elem_res
  if not isinstance(elem_res.value, FloatType):
    return Err(f"ComplexType requires FloatType element, got '{clean}'.")
  return Ok(ComplexType(element_type=elem_res.value))


def _parse_tensor_mlir_type(clean: str) -> Result[str, MLIRType]:
  """Parse an MLIR ``tensor<...>`` type string.

  Args:
      clean: Trimmed MLIR tensor type text.

  Returns:
      ``Ok(TensorType)`` or ``Err(reason)``.
  """
  if not clean.endswith(">"):
    return Err(f"Unclosed tensor type: '{clean}'.")
  body = clean[len("tensor<") : -1].strip()
  if not body:
    return Err("Empty tensor<> body.")
  if body.startswith("*x"):
    elem_res = parse_mlir_type(body[2:])
    if isinstance(elem_res, Err):
      return elem_res
    return Ok(TensorType(element_type=elem_res.value, shape=None))
  dims, elem_str = _split_tensor_dims_and_element(body)
  elem_res = parse_mlir_type(elem_str)
  if isinstance(elem_res, Err):
    return elem_res
  return Ok(TensorType(element_type=elem_res.value, shape=tuple(dims)))


def parse_mlir_type(text: str) -> Result[str, MLIRType]:
  """Parse a canonical MLIR type string into a closed ``MLIRType`` value.

  Args:
      text: Raw MLIR type string (e.g. ``'tensor<2x?xf32>'`` or ``'(f32) -> i32'``).

  Returns:
      ``Ok(MLIRType)`` on valid syntax, or ``Err(message)`` on malformed input.
  """
  clean = text.strip()
  if not clean:
    return Err("Empty MLIR type string.")

  arrow_idx = _find_top_level_arrow(clean)
  if arrow_idx != -1:
    return _parse_function_mlir_type(clean, arrow_idx)
  if clean.startswith("complex<"):
    return _parse_complex_mlir_type(clean)
  if clean.startswith("tensor<"):
    return _parse_tensor_mlir_type(clean)
  if clean.startswith("i") and len(clean) > 1 and clean[1:].isdigit():
    return Ok(IntegerType(width=int(clean[1:])))
  if any(ch in clean for ch in ("<", ">", "(", ")", " ")):
    return Err(f"Malformed MLIR scalar type: '{clean}'.")
  return Ok(FloatType(name=clean))


def format_mlir_tensor_type(
  shape: Sequence[DimensionType | float | None] | None,
  dtype: str = "float32",
) -> str:
  """Format a shape tuple and dtype string into an MLIR/StableHLO ``tensor<...>`` type string.

  Args:
      shape: Sequence of integer/symbolic dimensions, or ``None`` for an unranked tensor.
      dtype: Runtime dtype string (e.g. ``'float32'``, ``'int32'``, ``'bool'``).

  Returns:
      Formatted MLIR tensor type string (e.g. ``'tensor<2x16xf32>'`` or ``'tensor<*xf32>'``).
  """
  elem_str = _DTYPE_TO_MLIR_ELEMENT.get(str(dtype).lower().strip(), "f32")
  if elem_str.startswith("i"):
    elem_type: MLIRType = IntegerType(int(elem_str[1:]))
  else:
    elem_type = FloatType(elem_str)
  shape_list: list[int | str] | None = None
  if shape is not None:
    shape_list = []
    for raw_d in shape:
      proj = format_symbolic_dimension(raw_d)
      shape_list.append(proj if is_non_bool_int(proj) else str(raw_d if proj is None else proj))
  return TensorType(element_type=elem_type, shape=shape_list).to_string()


def _decode_mlir_type_str(raw: str) -> Result[CodecError, MLIRType]:
  """Decode a canonical MLIR type string into ``Result[CodecError, MLIRType]``.

  Args:
      raw: Candidate MLIR type string.

  Returns:
      ``Ok(MLIRType)`` or ``Err(CodecError)``.
  """
  parsed = parse_mlir_type(raw)
  if isinstance(parsed, Ok):
    return parsed
  return Err(
    CodecError(
      path=(),
      expected="MLIRType string",
      actual_description=repr(raw),
      message=parsed.error,
    )
  )


MLIR_TYPE_STR_CODEC: Codec[str, MLIRType] = Codec(
  encode=render_mlir_type,
  decode=_decode_mlir_type_str,
)

MLIR_TYPE_STR_ISO: CheckedIso[MLIRType, str] = codec_to_checked_iso(MLIR_TYPE_STR_CODEC)


__all__ = [
  "MLIR_TYPE_ENDO_REWRITE",
  "MLIR_TYPE_RENDER_FOLD",
  "MLIR_TYPE_STR_CODEC",
  "MLIR_TYPE_STR_ISO",
  "ComplexType",
  "FloatType",
  "FunctionType",
  "IntegerType",
  "MLIRType",
  "TensorType",
  "canonicalize_mlir_type",
  "fold_mlir_type",
  "format_mlir_tensor_type",
  "make_mlir_type_fold",
  "parse_mlir_type",
  "render_mlir_type",
]
