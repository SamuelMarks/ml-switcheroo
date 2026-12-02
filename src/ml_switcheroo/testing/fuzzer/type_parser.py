"""Type Annotation AST Parser with Sealed Frozen ADTs and Catamorphisms.

Provides an AST-based parser for Python and ODL type annotations used in the
fuzzing engine, backed by `libcst` and closed frozen algebraic data types
(`ParsedTypeExpr`) with exhaustive structural pattern matching and `fold_parsed_type`.
"""

import dataclasses
import typing

import libcst as cst
from ml_switcheroo_ir import EndoRewrite, RecursiveFold
from typing_extensions import assert_never

_FoldOutT = typing.TypeVar("_FoldOutT")


@dataclasses.dataclass(frozen=True, slots=True)
class ParsedType:
  """Frozen base class for parsed type annotation AST nodes.

  Attributes:
      cst_node: Optional originating LibCST node (`cst.CSTNode | None`), excluded from equality.
  """

  cst_node: cst.CSTNode | None = dataclasses.field(default=None, compare=False, kw_only=True)


@dataclasses.dataclass(frozen=True, slots=True)
class AnyType(ParsedType):
  """Represent ``Any`` or unconstrained opaque types."""


@dataclasses.dataclass(frozen=True, slots=True)
class NoneType(ParsedType):
  """Represent ``None`` / ``NoneType``."""


@dataclasses.dataclass(frozen=True, slots=True)
class PrimitiveType(ParsedType):
  """Represent a scalar, string, dtype, or named primitive type.

  Attributes:
      name: Canonical or raw identifier of the primitive type.
  """

  name: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class UnionType(ParsedType):
  """Represent a union of parsed type expressions (``A | B`` or ``Union[A, B]``).

  Attributes:
      types: Immutable tuple of member ``ParsedTypeExpr`` branches.
  """

  types: tuple["ParsedTypeExpr", ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class OptionalType(ParsedType):
  """Represent an optional type (``Optional[T]``).

  Attributes:
      inner: Wrapped ``ParsedTypeExpr`` value.
  """

  inner: "ParsedTypeExpr" = dataclasses.field(default_factory=AnyType)


@dataclasses.dataclass(frozen=True, slots=True)
class TupleType(ParsedType):
  """Represent a fixed-length or variadic ``Tuple`` type.

  Attributes:
      elements: Immutable tuple of element ``ParsedTypeExpr`` specifications.
      variadic: Whether the tuple was parameterized with ``...`` (homogeneous variadic).
  """

  elements: tuple["ParsedTypeExpr", ...] = ()
  variadic: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class ListType(ParsedType):
  """Represent a ``List`` or ``Sequence`` container type.

  Attributes:
      inner: Element ``ParsedTypeExpr`` specification.
  """

  inner: "ParsedTypeExpr" = dataclasses.field(default_factory=AnyType)


@dataclasses.dataclass(frozen=True, slots=True)
class DictType(ParsedType):
  """Represent a ``Dict`` or ``Mapping`` container type.

  Attributes:
      key_type: Dictionary key ``ParsedTypeExpr`` specification.
      value_type: Dictionary value ``ParsedTypeExpr`` specification.
  """

  key_type: "ParsedTypeExpr" = dataclasses.field(default_factory=AnyType)
  value_type: "ParsedTypeExpr" = dataclasses.field(default_factory=AnyType)


@dataclasses.dataclass(frozen=True, slots=True)
class TensorType(ParsedType):
  """Represent an ``Array`` or ``Tensor`` type with optional symbolic dimension labels.

  Attributes:
      dims: Immutable tuple of symbolic dimension strings, or ``None`` if unranked.
  """

  dims: tuple[str, ...] | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class CallableType(ParsedType):
  """Represent a ``Callable`` type."""


ParsedTypeExpr: typing.TypeAlias = (
  AnyType
  | NoneType
  | PrimitiveType
  | UnionType
  | OptionalType
  | TupleType
  | ListType
  | DictType
  | TensorType
  | CallableType
)


@dataclasses.dataclass(frozen=True, slots=True)
class ParsedTypeAlgebra(typing.Generic[_FoldOutT]):
  """F-algebra dictionary defining branch eliminators for :func:`fold_parsed_type`.

  Attributes:
      on_any: Leaf handler for :class:`AnyType`.
      on_none: Leaf handler for :class:`NoneType`.
      on_primitive: Leaf handler for :class:`PrimitiveType`.
      on_tensor: Leaf handler for :class:`TensorType`.
      on_callable: Leaf handler for :class:`CallableType`.
      on_optional: Recursive algebra for :class:`OptionalType`.
      on_list: Recursive algebra for :class:`ListType`.
      on_dict: Recursive algebra for :class:`DictType` receiving ``(key, value)``.
      on_tuple: Recursive algebra for :class:`TupleType` receiving ``(elements, variadic)``.
      on_union: Recursive algebra for :class:`UnionType` receiving folded ``types``.
  """

  on_any: typing.Callable[[AnyType], _FoldOutT]
  on_none: typing.Callable[[NoneType], _FoldOutT]
  on_primitive: typing.Callable[[PrimitiveType], _FoldOutT]
  on_tensor: typing.Callable[[TensorType], _FoldOutT]
  on_callable: typing.Callable[[CallableType], _FoldOutT]
  on_optional: typing.Callable[[_FoldOutT], _FoldOutT]
  on_list: typing.Callable[[_FoldOutT], _FoldOutT]
  on_dict: typing.Callable[[_FoldOutT, _FoldOutT], _FoldOutT]
  on_tuple: typing.Callable[[tuple[_FoldOutT, ...], bool], _FoldOutT]
  on_union: typing.Callable[[tuple[_FoldOutT, ...]], _FoldOutT]


def _map_parsed_type_children(
  expr: ParsedTypeExpr,
  fn: typing.Callable[[ParsedTypeExpr], ParsedTypeExpr],
) -> ParsedTypeExpr:
  """Map ``fn`` across the immediate child ``ParsedTypeExpr`` fields of ``expr``.

  Args:
      expr: Closed ``ParsedTypeExpr`` node.
      fn: Single-layer ``ParsedTypeExpr`` endomorphism.

  Returns:
      Rebuilt ``ParsedTypeExpr`` with immediate children mapped.
  """
  match expr:
    case AnyType() | NoneType() | PrimitiveType() | TensorType() | CallableType():
      return expr
    case OptionalType(inner=inner):
      return OptionalType(inner=fn(inner), cst_node=expr.cst_node)
    case ListType(inner=inner):
      return ListType(inner=fn(inner), cst_node=expr.cst_node)
    case DictType(key_type=key_t, value_type=val_t):
      return DictType(key_type=fn(key_t), value_type=fn(val_t), cst_node=expr.cst_node)
    case TupleType(elements=elts, variadic=variadic):
      return TupleType(elements=tuple(fn(e) for e in elts), variadic=variadic, cst_node=expr.cst_node)
    case UnionType(types=members):
      return UnionType(types=tuple(fn(m) for m in members), cst_node=expr.cst_node)
    case _ as unreachable:
      assert_never(unreachable)


PARSED_TYPE_ENDO_REWRITE: EndoRewrite[ParsedTypeExpr] = EndoRewrite(map_children=_map_parsed_type_children)


def make_parsed_type_fold(
  algebra: ParsedTypeAlgebra[_FoldOutT],
) -> RecursiveFold[ParsedTypeExpr, _FoldOutT]:
  """Construct a lawful ``RecursiveFold[ParsedTypeExpr, _FoldOutT]`` witness from ``algebra``.

  Args:
      algebra: Frozen :class:`ParsedTypeAlgebra` providing branch handlers.

  Returns:
      ``RecursiveFold[ParsedTypeExpr, _FoldOutT]`` catamorphism witness.
  """

  def _step(
    curr: ParsedTypeExpr,
    recurse: typing.Callable[[ParsedTypeExpr], _FoldOutT],
  ) -> _FoldOutT:
    """Apply one open-recursive fold step over ``curr``.

    Args:
        curr: Current ``ParsedTypeExpr`` node.
        recurse: Open-recursive sub-expression folder.

    Returns:
        Folded ``_FoldOutT`` value.
    """
    match curr:
      case AnyType():
        return algebra.on_any(curr)
      case NoneType():
        return algebra.on_none(curr)
      case PrimitiveType():
        return algebra.on_primitive(curr)
      case TensorType():
        return algebra.on_tensor(curr)
      case CallableType():
        return algebra.on_callable(curr)
      case OptionalType(inner=inner):
        return algebra.on_optional(recurse(inner))
      case ListType(inner=inner):
        return algebra.on_list(recurse(inner))
      case DictType(key_type=key_t, value_type=val_t):
        return algebra.on_dict(recurse(key_t), recurse(val_t))
      case TupleType(elements=elts, variadic=variadic):
        return algebra.on_tuple(tuple(recurse(e) for e in elts), variadic)
      case UnionType(types=members):
        return algebra.on_union(tuple(recurse(m) for m in members))
      case _ as unreachable:
        assert_never(unreachable)

  return RecursiveFold(fold_step=_step)


def fold_parsed_type(
  expr: ParsedTypeExpr,
  algebra: ParsedTypeAlgebra[_FoldOutT],
) -> _FoldOutT:
  """Catamorphism recursively folding ``expr`` into ``_FoldOutT`` via :func:`make_parsed_type_fold`.

  Args:
      expr: Closed ``ParsedTypeExpr`` node to fold.
      algebra: Frozen :class:`ParsedTypeAlgebra` providing branch handlers.

  Returns:
      Folded value of type ``_FoldOutT``.
  """
  return make_parsed_type_fold(algebra).fold(expr)


def _render_tuple_type(elts: tuple[str, ...], variadic: bool) -> str:
  """Render folded ``TupleType`` elements into canonical Python annotation syntax.

  Args:
      elts: Rendered element strings.
      variadic: Whether the tuple is variadic (``...``).

  Returns:
      Canonical ``Tuple[...]`` annotation string.
  """
  if variadic:
    if not elts:
      return "Tuple[...]"
    return f"Tuple[{', '.join(elts)}, ...]"
  return f"Tuple[{', '.join(elts)}]"


PARSED_TYPE_RENDER_FOLD: RecursiveFold[ParsedTypeExpr, str] = make_parsed_type_fold(
  ParsedTypeAlgebra(
    on_any=lambda _a: "Any",
    on_none=lambda _n: "None",
    on_primitive=lambda p: p.name if p.name else "Unknown",
    on_tensor=lambda t: f"Array[{', '.join(repr(d) for d in t.dims)}]" if t.dims else "Array",
    on_callable=lambda _c: "Callable",
    on_optional=lambda inner: f"Optional[{inner}]",
    on_list=lambda inner: f"List[{inner}]",
    on_dict=lambda k, v: f"Dict[{k}, {v}]",
    on_tuple=_render_tuple_type,
    on_union=lambda members: f"Union[{', '.join(members)}]",
  )
)


def _canonicalize_single_parsed_type(expr: ParsedTypeExpr) -> ParsedTypeExpr:
  """Normalize nested ``UnionType`` and ``OptionalType(NoneType())`` nodes on one layer.

  Args:
      expr: ``ParsedTypeExpr`` node after child rewrites.

  Returns:
      Canonicalized ``ParsedTypeExpr``.
  """
  if isinstance(expr, OptionalType) and isinstance(expr.inner, NoneType):
    return NoneType(cst_node=expr.cst_node)
  if isinstance(expr, UnionType):
    flattened: list[ParsedTypeExpr] = []
    for member in expr.types:
      if isinstance(member, UnionType):
        flattened.extend(member.types)
      else:
        flattened.append(member)
    if len(flattened) == 1:
      return flattened[0]
    return UnionType(types=tuple(flattened), cst_node=expr.cst_node)
  return expr


def canonicalize_parsed_type(expr: ParsedTypeExpr) -> ParsedTypeExpr:
  """Canonicalize ``expr`` bottom-up via :data:`PARSED_TYPE_ENDO_REWRITE`.

  Args:
      expr: Root ``ParsedTypeExpr`` node.

  Returns:
      Canonicalized ``ParsedTypeExpr`` with flattened unions and collapsed ``Optional[None]``.
  """
  return PARSED_TYPE_ENDO_REWRITE.bottom_up(expr, _canonicalize_single_parsed_type)


def render_parsed_type(expr: ParsedTypeExpr) -> str:
  """Render ``expr`` back to a canonical type annotation string via :data:`PARSED_TYPE_RENDER_FOLD`.

  Args:
      expr: Closed ``ParsedTypeExpr`` to format.

  Returns:
      Canonical ODL/Python type annotation string.
  """
  return PARSED_TYPE_RENDER_FOLD.fold(expr)


@typing.runtime_checkable
class _ValueNodeProtocol(typing.Protocol):
  """Protocol for CST nodes exposing a `value` attribute.

  Attributes:
      value: The value (`str | cst.CSTNode`).
  """

  value: str | cst.CSTNode


class TypeAnnotationParser:
  """Parse type annotation strings into frozen ``ParsedTypeExpr`` AST nodes using ``libcst``."""

  def parse(self, type_str: str) -> ParsedTypeExpr:
    """Parse a type annotation string.

    Args:
        type_str: The type annotation string (e.g., 'List[int]', 'Optional[Dict[str, Any]]').

    Returns:
        A closed ``ParsedTypeExpr`` representing the structured type.
    """
    if not type_str or type_str.strip() == "":
      return AnyType()

    type_str = type_str.strip()

    try:
      tree = cst.parse_expression(type_str)
      return self.visit(tree)
    except cst.ParserSyntaxError:
      return PrimitiveType(name=type_str)

  def visit(self, node: cst.CSTNode) -> ParsedTypeExpr:
    """Visit a CST node and convert it to a frozen ``ParsedTypeExpr``.

    Args:
        node: The CSTNode representing a component of the type annotation.

    Returns:
        A ``ParsedTypeExpr`` representation of the visited node.
    """
    if isinstance(node, cst.Name):
      return self.visit_Name(node)
    if isinstance(node, (cst.Integer, cst.Float, cst.SimpleString)):
      return self.visit_Constant(node)
    if isinstance(node, cst.Attribute):
      return self.visit_Attribute(node)
    if isinstance(node, cst.Subscript):
      return self.visit_Subscript(node)
    if isinstance(node, cst.BinaryOperation):
      return self.visit_BinOp(node)
    if isinstance(node, cst.Ellipsis):
      return PrimitiveType(name="Ellipsis", cst_node=node)

    return PrimitiveType(name="Unknown", cst_node=node)

  def visit_Name(self, node: cst.Name) -> ParsedTypeExpr:
    """Visit a simple name node.

    Args:
        node: The CST Name node representing a simple type identifier.

    Returns:
        A ``ParsedTypeExpr`` representing the parsed name identifier.
    """
    name = node.value
    if name in ("Any",):
      return AnyType(cst_node=node)
    if name in ("None", "NoneType"):
      return NoneType(cst_node=node)
    if name in ("int", "integer", "float", "double", "number", "bool", "boolean", "str", "string"):
      return PrimitiveType(name=name, cst_node=node)
    if name in ("Array", "Tensor", "ndarray"):
      return TensorType(dims=None, cst_node=node)
    if name in ("Callable", "func", "function"):
      return CallableType(cst_node=node)
    if name in ("List", "Sequence"):
      return ListType(inner=AnyType(), cst_node=node)
    if name in ("Dict", "Mapping"):
      return DictType(key_type=AnyType(), value_type=AnyType(), cst_node=node)
    if name in ("Tuple",):
      return TupleType(elements=(AnyType(),), variadic=True, cst_node=node)
    if name in ("Optional",):
      return OptionalType(inner=AnyType(), cst_node=node)
    return PrimitiveType(name=name, cst_node=node)

  def visit_Constant(self, node: cst.CSTNode) -> ParsedTypeExpr:
    """Visit a constant node.

    Args:
        node: The CSTNode representing a constant literal expression.

    Returns:
        A ``PrimitiveType`` capturing the constant value.
    """
    val = ""
    if isinstance(node, cst.SimpleString):
      val = node.value.strip("'").strip('"')
    elif isinstance(node, _ValueNodeProtocol):
      val = str(node.value)

    return PrimitiveType(name=val, cst_node=node)

  def visit_Attribute(self, node: cst.Attribute) -> ParsedTypeExpr:
    """Visit an attribute node (e.g., ``np.ndarray``).

    Args:
        node: The CST Attribute node representing a dotted attribute access.

    Returns:
        A ``ParsedTypeExpr`` representing the attribute path.
    """
    full_name = self._get_full_name(node)
    if full_name == "np.ndarray":
      return TensorType(dims=None, cst_node=node)
    return PrimitiveType(name=full_name, cst_node=node)

  def _get_full_name(self, node: cst.CSTNode) -> str:
    """Get the full dotted name string recursively from a Name or Attribute node.

    Args:
        node: The CSTNode representation of a Name or Attribute path.

    Returns:
        The full dotted name as a string.
    """
    if isinstance(node, cst.Name):
      return node.value
    if isinstance(node, cst.Attribute):
      return f"{self._get_full_name(node.value)}.{node.attr.value}"
    return ""

  def _extract_subscript_slice_args(
    self,
    node: cst.Subscript,
  ) -> tuple[list[ParsedTypeExpr], bool, list[str]]:
    """Extract parsed argument types, variadic flag, and dimension labels from ``node.slice``.

    Args:
        node: Subscript CST node under analysis.

    Returns:
        Tuple of ``(args, is_variadic, raw_dims)``.
    """
    args: list[ParsedTypeExpr] = []
    is_variadic = False
    raw_dims: list[str] = []

    for sub_el in node.slice:
      elt = sub_el.slice
      val: cst.BaseExpression
      if isinstance(elt, cst.Index):
        val = elt.value
      elif isinstance(elt, cst.BaseExpression):
        val = elt
      else:
        continue

      if isinstance(val, cst.Ellipsis):
        is_variadic = True
      elif isinstance(val, cst.SimpleString):
        raw_dims.append(val.value.strip("'").strip('"'))
      elif isinstance(val, cst.Name) and val.value != "Ellipsis":
        raw_dims.append(val.value)

      args.append(self.visit(val))

    return args, is_variadic, raw_dims

  def visit_Subscript(self, node: cst.Subscript) -> ParsedTypeExpr:
    """Visit a subscripted node (e.g., ``List[int]``).

    Args:
        node: The CST Subscript node representing a generic or parameterized type.

    Returns:
        A ``ParsedTypeExpr`` containing the base type and its parameterized arguments.
    """
    base = self.visit(node.value)
    args, is_variadic, raw_dims = self._extract_subscript_slice_args(node)

    match base:
      case OptionalType():
        return OptionalType(inner=args[0] if args else AnyType(), cst_node=node)
      case ListType():
        return ListType(inner=args[0] if args else AnyType(), cst_node=node)
      case TupleType():
        elements = tuple(a for a in args if not (isinstance(a, PrimitiveType) and a.name == "Ellipsis"))
        return TupleType(elements=elements, variadic=is_variadic, cst_node=node)
      case DictType():
        if len(args) == 2:
          return DictType(key_type=args[0], value_type=args[1], cst_node=node)
        return DictType(key_type=AnyType(), value_type=AnyType(), cst_node=node)
      case TensorType():
        return TensorType(dims=tuple(raw_dims) if raw_dims else None, cst_node=node)
      case PrimitiveType(name="Union"):
        return UnionType(types=tuple(args), cst_node=node)
      case AnyType() | NoneType() | CallableType() | UnionType() | PrimitiveType():
        return dataclasses.replace(base, cst_node=node)
      case _ as unreachable:
        assert_never(unreachable)

  def visit_BinOp(self, node: cst.BinaryOperation) -> ParsedTypeExpr:
    """Visit a binary operation (e.g., ``A | B`` for Unions).

    Args:
        node: The CST BinaryOperation node representing the operation.

    Returns:
        A ``UnionType`` if ``BitOr``, else ``PrimitiveType("Unknown")``.
    """
    if isinstance(node.operator, cst.BitOr):
      left = self.visit(node.left)
      right = self.visit(node.right)

      types: list[ParsedTypeExpr] = []
      if isinstance(left, UnionType):
        types.extend(left.types)
      else:
        types.append(left)

      if isinstance(right, UnionType):
        types.extend(right.types)
      else:
        types.append(right)

      return UnionType(types=tuple(types), cst_node=node)

    return PrimitiveType(name="Unknown", cst_node=node)


def parse_type_annotation(type_str: str) -> ParsedTypeExpr:
  """Parse a type annotation string into a frozen ``ParsedTypeExpr`` value.

  Args:
      type_str: The type annotation string.

  Returns:
      The structured ``ParsedTypeExpr`` representation.
  """
  parser = TypeAnnotationParser()
  return parser.parse(type_str)
