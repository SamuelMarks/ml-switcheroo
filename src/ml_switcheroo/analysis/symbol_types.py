"""Sealed algebraic data types, `BoundedLattice`, catamorphisms, and scopes for static symbol analysis.

Defines the closed ``SymbolType`` sum type over six frozen, slotted variants:
- :class:`UnknownSymbolType` (`name="Unknown"` acts as bounded lattice `bottom`)
- :class:`TensorSymbolType` (validated :data:`FrameworkId`)
- :class:`ModuleSymbolType` (validated :data:`SymbolPath`)
- :class:`FunctionSymbolType` (validated :data:`ApiPath`)
- :class:`UnionSymbolType` (flattened non-empty join of distinct atoms)
- :class:`TopSymbolType` (bounded lattice greatest element `top`)

Exports :data:`SYMBOL_TYPE_BOUNDED_LATTICE` conforming to :class:`ml_switcheroo_ir.BoundedLattice`,
alongside :func:`join_symbol_types`, :func:`meet_symbol_types`, :func:`union_symbol_types`,
and the exhaustive catamorphism :func:`fold_symbol_type`.
"""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Callable, Iterable

from ml_switcheroo_ir import BoundedLattice, Eq, Ok, Pretty
from typing_extensions import override

from ml_switcheroo.types import (
  ApiPath,
  FrameworkId,
  SymbolPath,
  parse_api_path,
  parse_framework_id,
  parse_symbol_path,
)

T = typing.TypeVar("T")
_DEFAULT_UNKNOWN_FRAMEWORK_ID: FrameworkId = FrameworkId("unknown")


@dataclasses.dataclass(frozen=True, slots=True)
class UnknownSymbolType:
  """Represent an unresolved or opaque non-framework symbol type.

  When ``name == "Unknown"``, acts as the `bottom` identity element of
  :data:`SYMBOL_TYPE_BOUNDED_LATTICE`.

  Attributes:
      name: Type label string (defaults to ``'Unknown'``).
  """

  name: str = "Unknown"

  @override
  def __str__(self) -> str:
    """Render this symbol type to its canonical string representation.

    Returns:
        Canonical string representation.
    """
    return render_symbol_type(self)


@dataclasses.dataclass(frozen=True, slots=True)
class TensorSymbolType:
  """Represent an N-dimensional array or tensor associated with a validated ``FrameworkId``.

  Attributes:
      framework: Validated ``FrameworkId`` (or raw string fallback when empty) owning this tensor.
  """

  framework: FrameworkId | str = _DEFAULT_UNKNOWN_FRAMEWORK_ID

  @property
  def name(self) -> str:
    """Return the canonical symbol category name ``'Tensor'``.

    Returns:
        ``'Tensor'``.
    """
    return "Tensor"

  @override
  def __str__(self) -> str:
    """Render this tensor symbol type to its canonical string representation.

    Returns:
        Canonical string representation.
    """
    return render_symbol_type(self)


@dataclasses.dataclass(frozen=True, slots=True)
class ModuleSymbolType:
  """Represent an imported module or sub-module namespace carrying ``SymbolPath``.

  Attributes:
      path: Validated ``SymbolPath`` (or raw string fallback when empty).
  """

  path: SymbolPath | str = ""

  @property
  def name(self) -> str:
    """Return the canonical symbol category name ``'Module'``.

    Returns:
        ``'Module'``.
    """
    return "Module"

  @override
  def __str__(self) -> str:
    """Render this module symbol type to its canonical string representation.

    Returns:
        Canonical string representation.
    """
    return render_symbol_type(self)


@dataclasses.dataclass(frozen=True, slots=True)
class FunctionSymbolType:
  """Represent a resolved callable or function definition carrying ``ApiPath``.

  Attributes:
      qualified_name: Validated ``ApiPath`` (or raw string fallback when empty).
  """

  qualified_name: ApiPath | str = ""

  @property
  def name(self) -> str:
    """Return the canonical symbol category name ``'Function'``.

    Returns:
        ``'Function'``.
    """
    return "Function"

  @override
  def __str__(self) -> str:
    """Render this function symbol type to its canonical string representation.

    Returns:
        Canonical string representation.
    """
    return render_symbol_type(self)


@dataclasses.dataclass(frozen=True, slots=True)
class UnionSymbolType:
  """Represent a flattened, order-independent union of distinct atomic symbol types.

  Attributes:
      members: Immutable frozenset of member ``SymbolType`` instances in the union.
  """

  members: frozenset[SymbolType]

  @property
  def name(self) -> str:
    """Return the canonical symbol category name ``'Union'``.

    Returns:
        ``'Union'``.
    """
    return "Union"

  @property
  def types(self) -> tuple[SymbolType, ...]:
    """Return deterministically ordered member types in the union.

    Returns:
        Sorted tuple of member ``SymbolType`` instances.
    """
    return tuple(sorted(self.members, key=render_symbol_type))

  @override
  def __str__(self) -> str:
    """Render this union symbol type to its canonical string representation.

    Returns:
        Canonical ``Union[...]`` string representation.
    """
    return render_symbol_type(self)


@dataclasses.dataclass(frozen=True, slots=True)
class TopSymbolType:
  """Greatest element (``top``) of :data:`SYMBOL_TYPE_BOUNDED_LATTICE` representing over-constrained/universal type."""

  @property
  def name(self) -> str:
    """Return the canonical symbol category name ``'Top'``.

    Returns:
        ``'Top'``.
    """
    return "Top"

  @override
  def __str__(self) -> str:
    """Render ``TopSymbolType`` to its canonical string ``'Top'``.

    Returns:
        ``'Top'``.
    """
    return render_symbol_type(self)


SymbolType: typing.TypeAlias = (
  UnknownSymbolType | TensorSymbolType | ModuleSymbolType | FunctionSymbolType | UnionSymbolType | TopSymbolType
)

TensorType: typing.TypeAlias = TensorSymbolType
ModuleType: typing.TypeAlias = ModuleSymbolType
UnionType: typing.TypeAlias = UnionSymbolType


def make_tensor_symbol_type(raw_framework: str = "unknown") -> TensorSymbolType:
  """Construct a ``TensorSymbolType`` normalizing ``raw_framework`` via ``parse_framework_id`` when valid.

  Args:
      raw_framework: Candidate framework identifier string.

  Returns:
      ``TensorSymbolType`` carrying validated ``FrameworkId`` or stripped string fallback.
  """
  parsed = parse_framework_id(raw_framework)
  if isinstance(parsed, Ok):
    return TensorSymbolType(framework=parsed.value)
  return TensorSymbolType(framework=raw_framework.strip())


def make_module_symbol_type(raw_path: str) -> ModuleSymbolType:
  """Construct a ``ModuleSymbolType`` normalizing ``raw_path`` via ``parse_symbol_path`` when valid.

  Args:
      raw_path: Candidate dotted module path string.

  Returns:
      ``ModuleSymbolType`` carrying validated ``SymbolPath`` or stripped string fallback.
  """
  parsed = parse_symbol_path(raw_path)
  if isinstance(parsed, Ok):
    return ModuleSymbolType(path=parsed.value)
  return ModuleSymbolType(path=raw_path.strip())


def make_function_symbol_type(raw_qualified_name: str) -> FunctionSymbolType:
  """Construct a ``FunctionSymbolType`` normalizing ``raw_qualified_name`` via ``parse_api_path`` when valid.

  Args:
      raw_qualified_name: Candidate qualified callable name string.

  Returns:
      ``FunctionSymbolType`` carrying validated ``ApiPath`` or stripped string fallback.
  """
  parsed = parse_api_path(raw_qualified_name)
  if isinstance(parsed, Ok):
    return FunctionSymbolType(qualified_name=parsed.value)
  return FunctionSymbolType(qualified_name=raw_qualified_name.strip())


def _canonicalize_atom(sym: SymbolType) -> SymbolType:
  """Normalize leaf identifier wrappers so ``FrameworkId('torch')`` and ``'torch'`` canonicalize identically.

  Args:
      sym: Atomic non-union, non-top ``SymbolType``.

  Returns:
      Canonicalized atomic ``SymbolType``.
  """
  match sym:
    case TensorSymbolType(framework=fw):
      return make_tensor_symbol_type(str(fw)) if fw else TensorSymbolType(framework="")
    case ModuleSymbolType(path=p):
      return make_module_symbol_type(str(p)) if p else ModuleSymbolType(path="")
    case FunctionSymbolType(qualified_name=qn):
      return make_function_symbol_type(str(qn)) if qn else FunctionSymbolType(qualified_name="")
    case UnknownSymbolType() | UnionSymbolType() | TopSymbolType():
      return sym
    case _ as unreachable:
      typing.assert_never(unreachable)


def _flatten_non_bottom_members(sym: SymbolType) -> tuple[bool, frozenset[SymbolType]]:
  """Decompose ``sym`` into ``(has_top, non_bottom_atomic_members)``.

  Args:
      sym: Input ``SymbolType`` element.

  Returns:
      Pair ``(is_top, atomic_frozenset)`` where ``is_top`` is ``True`` iff ``TopSymbolType`` appears.
  """
  match sym:
    case TopSymbolType():
      return True, frozenset()
    case UnionSymbolType(members=members):
      acc: set[SymbolType] = set()
      for member in members:
        is_top, sub = _flatten_non_bottom_members(member)
        if is_top:
          return True, frozenset()
        acc.update(sub)
      return False, frozenset(acc)
    case UnknownSymbolType(name="Unknown"):
      return False, frozenset()
    case UnknownSymbolType() | TensorSymbolType() | ModuleSymbolType() | FunctionSymbolType():
      return False, frozenset({_canonicalize_atom(sym)})
    case _ as unreachable:
      typing.assert_never(unreachable)


def _from_atom_set(atoms: frozenset[SymbolType]) -> SymbolType:
  """Reconstruct canonical ``SymbolType`` from a finite set of non-bottom atomic types.

  Args:
      atoms: Frozenset of canonical non-bottom leaf ``SymbolType`` values.

  Returns:
      ``UnknownSymbolType()`` if empty, sole atom if singleton, else ``UnionSymbolType(atoms)``.
  """
  if not atoms:
    return UnknownSymbolType()
  if len(atoms) == 1:
    return next(iter(atoms))
  return UnionSymbolType(members=atoms)


def union_symbol_types(types: Iterable[SymbolType]) -> SymbolType:
  """Combine ``types`` into a canonical ``SymbolType`` satisfying bounded join-semilattice laws.

  Args:
      types: Iterable of ``SymbolType`` values to join.

  Returns:
      Canonical least upper bound ``SymbolType``.
  """
  acc: set[SymbolType] = set()
  for item in types:
    is_top, sub = _flatten_non_bottom_members(item)
    if is_top:
      return TopSymbolType()
    acc.update(sub)
  return _from_atom_set(frozenset(acc))


def join_symbol_types(lhs: SymbolType, rhs: SymbolType) -> SymbolType:
  """Compute the least upper bound (``lhs ⊔ rhs``) in ``SYMBOL_TYPE_BOUNDED_LATTICE``.

  Args:
      lhs: Left ``SymbolType`` operand.
      rhs: Right ``SymbolType`` operand.

  Returns:
      Least upper bound ``SymbolType``.
  """
  return union_symbol_types((lhs, rhs))


def meet_symbol_types(lhs: SymbolType, rhs: SymbolType) -> SymbolType:
  """Compute the greatest lower bound (``lhs ⊓ rhs``) in ``SYMBOL_TYPE_BOUNDED_LATTICE``.

  Args:
      lhs: Left ``SymbolType`` operand.
      rhs: Right ``SymbolType`` operand.

  Returns:
      Greatest lower bound ``SymbolType``.
  """
  lhs_top, lhs_atoms = _flatten_non_bottom_members(lhs)
  rhs_top, rhs_atoms = _flatten_non_bottom_members(rhs)
  if lhs_top and rhs_top:
    return TopSymbolType()
  if lhs_top:
    return _from_atom_set(rhs_atoms)
  if rhs_top:
    return _from_atom_set(lhs_atoms)
  return _from_atom_set(lhs_atoms & rhs_atoms)


def fold_symbol_type(
  sym: SymbolType,
  *,
  on_unknown: Callable[[UnknownSymbolType], T],
  on_tensor: Callable[[TensorSymbolType], T],
  on_module: Callable[[ModuleSymbolType], T],
  on_function: Callable[[FunctionSymbolType], T],
  on_union: Callable[[frozenset[T]], T],
  on_top: Callable[[TopSymbolType], T] | None = None,
) -> T:
  """Catamorphism recursively folding a closed ``SymbolType`` value into ``T``.

  Args:
      sym: Closed ``SymbolType`` value to fold.
      on_unknown: Handler for :class:`UnknownSymbolType`.
      on_tensor: Handler for :class:`TensorSymbolType`.
      on_module: Handler for :class:`ModuleSymbolType`.
      on_function: Handler for :class:`FunctionSymbolType`.
      on_union: Algebra combining folded results of :class:`UnionSymbolType` members.
      on_top: Optional handler for :class:`TopSymbolType` (defaults to ``on_unknown(UnknownSymbolType('Top'))``).

  Returns:
      Folded result of type ``T``.
  """
  match sym:
    case UnknownSymbolType():
      return on_unknown(sym)
    case TensorSymbolType():
      return on_tensor(sym)
    case ModuleSymbolType():
      return on_module(sym)
    case FunctionSymbolType():
      return on_function(sym)
    case TopSymbolType():
      if on_top is not None:
        return on_top(sym)
      return on_unknown(UnknownSymbolType(name="Top"))
    case UnionSymbolType(members=members):
      folded_members = frozenset(
        fold_symbol_type(
          member,
          on_unknown=on_unknown,
          on_tensor=on_tensor,
          on_module=on_module,
          on_function=on_function,
          on_union=on_union,
          on_top=on_top,
        )
        for member in members
      )
      return on_union(folded_members)
    case _ as unreachable:
      typing.assert_never(unreachable)


def render_symbol_type(sym: SymbolType) -> str:
  """Render ``sym`` to a canonical injective string via :func:`fold_symbol_type`.

  Args:
      sym: ``SymbolType`` to format.

  Returns:
      Canonical human-readable string representation.
  """
  return fold_symbol_type(
    sym,
    on_unknown=lambda u: u.name,
    on_tensor=lambda t: f"Tensor[{t.framework}]" if t.framework else "Tensor",
    on_module=lambda m: f"Module[{m.path}]" if m.path else "Module",
    on_function=lambda f: f"Function[{f.qualified_name}]" if f.qualified_name else "Function",
    on_union=lambda parts: f"Union[{', '.join(sorted(parts))}]",
    on_top=lambda _top: "Top",
  )


def symbol_types_equal(lhs: SymbolType, rhs: SymbolType) -> bool:
  """Check canonical lattice equality between two ``SymbolType`` values.

  Args:
      lhs: Left-hand ``SymbolType``.
      rhs: Right-hand ``SymbolType``.

  Returns:
      ``True`` when ``lhs`` and ``rhs`` denote the same element in ``SYMBOL_TYPE_BOUNDED_LATTICE``.
  """
  lhs_norm = TopSymbolType() if isinstance(lhs, TopSymbolType) else union_symbol_types((lhs,))
  rhs_norm = TopSymbolType() if isinstance(rhs, TopSymbolType) else union_symbol_types((rhs,))
  return lhs_norm == rhs_norm and render_symbol_type(lhs_norm) == render_symbol_type(rhs_norm)


def contains_tensor_symbol(sym: SymbolType) -> bool:
  """Determine whether ``sym`` is a tensor, top, or a union containing a tensor.

  Args:
      sym: ``SymbolType`` to inspect.

  Returns:
      ``True`` if ``sym`` is :class:`TensorSymbolType`, :class:`TopSymbolType`, or a union containing one.
  """
  return fold_symbol_type(
    sym,
    on_unknown=lambda _u: False,
    on_tensor=lambda _t: True,
    on_module=lambda _m: False,
    on_function=lambda _f: False,
    on_union=lambda flags: any(flags),
    on_top=lambda _top: True,
  )


def _combine_frameworks(candidates: frozenset[str | None]) -> str | None:
  """Pick the lexicographically first non-empty framework identifier from ``candidates``.

  Args:
      candidates: Set of optional framework names from folded union branches.

  Returns:
      First sorted framework identifier if present, else ``None``.
  """
  valid = sorted(fw for fw in candidates if fw is not None)
  return valid[0] if valid else None


def resolve_tensor_framework(sym: SymbolType) -> str | None:
  """Extract the deterministic tensor framework identifier from ``sym``, if present.

  Args:
      sym: ``SymbolType`` to inspect.

  Returns:
      Non-empty framework identifier string if ``sym`` carries tensor type metadata, else ``None``.
  """
  return fold_symbol_type(
    sym,
    on_unknown=lambda _u: None,
    on_tensor=lambda t: str(t.framework) if t.framework else None,
    on_module=lambda _m: None,
    on_function=lambda _f: None,
    on_union=_combine_frameworks,
    on_top=lambda _top: None,
  )


EQ_SYMBOL_TYPE: Eq[SymbolType] = Eq(eq=symbol_types_equal)
PRETTY_SYMBOL_TYPE: Pretty[SymbolType] = Pretty(render=render_symbol_type)
SYMBOL_TYPE_BOUNDED_LATTICE: BoundedLattice[SymbolType] = BoundedLattice(
  eq_witness=EQ_SYMBOL_TYPE,
  bottom=UnknownSymbolType,
  top=TopSymbolType,
  join=join_symbol_types,
  meet=meet_symbol_types,
)


class Scope:
  """Hierarchical lexical scope mapping variable names to ``SymbolType`` instances.

  Attributes:
      parent: Enclosing parent ``Scope`` or ``None`` for the global scope.
      name: Human-readable scope name (e.g., ``'global'``, ``'class_Net'``).
      symbols: Mutable mapping of local variable names to ``SymbolType`` values.
  """

  def __init__(self, parent: Scope | None = None, name: str = "<module>") -> None:
    """Initialize a lexical ``Scope``.

    Args:
        parent: Optional enclosing parent scope.
        name: Identifier label for debugging and qualified name construction.
    """
    self.parent: Scope | None = parent
    self.name: str = name
    self.symbols: dict[str, SymbolType] = {}

  def set(self, name: str, sym_type: SymbolType) -> None:
    """Bind ``name`` to ``sym_type`` in this local scope.

    Args:
        name: Variable identifier.
        sym_type: Inferred ``SymbolType``.
    """
    self.symbols[name] = sym_type

  def get(self, name: str) -> SymbolType | None:
    """Resolve ``name`` in this scope or recursively in enclosing parent scopes.

    Args:
        name: Variable identifier to resolve.

    Returns:
        Bound ``SymbolType`` if found in the scope chain, else ``None``.
    """
    if name in self.symbols:
      return self.symbols[name]
    if self.parent is not None:
      return self.parent.get(name)
    return None

  def snapshot(self) -> dict[str, SymbolType]:
    """Return a shallow copy of local ``symbols`` for branch/loop dataflow snapshots.

    Returns:
        Copied dictionary of local variable bindings.
    """
    return dict(self.symbols)


__all__ = [
  "EQ_SYMBOL_TYPE",
  "PRETTY_SYMBOL_TYPE",
  "SYMBOL_TYPE_BOUNDED_LATTICE",
  "FunctionSymbolType",
  "ModuleSymbolType",
  "ModuleType",
  "Scope",
  "SymbolType",
  "TensorSymbolType",
  "TensorType",
  "TopSymbolType",
  "UnionSymbolType",
  "UnionType",
  "UnknownSymbolType",
  "contains_tensor_symbol",
  "fold_symbol_type",
  "join_symbol_types",
  "make_function_symbol_type",
  "make_module_symbol_type",
  "make_tensor_symbol_type",
  "meet_symbol_types",
  "render_symbol_type",
  "resolve_tensor_framework",
  "symbol_types_equal",
  "union_symbol_types",
]
