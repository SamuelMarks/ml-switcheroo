"""Sealed algebraic data types, catamorphisms, and scopes for static symbol analysis.

Defines the closed ``SymbolType`` sum type over five frozen, slotted variants:
- :class:`UnknownSymbolType`
- :class:`TensorSymbolType`
- :class:`ModuleSymbolType`
- :class:`FunctionSymbolType`
- :class:`UnionSymbolType`

Also provides the bounded join-semilattice constructor :func:`union_symbol_types`
and the exhaustive catamorphism :func:`fold_symbol_type`.
"""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Callable, Iterable

from ml_switcheroo_ir import Eq, Pretty
from typing_extensions import assert_never

T = typing.TypeVar("T")


@dataclasses.dataclass(frozen=True, slots=True)
class UnknownSymbolType:
  """Represent an unresolved or opaque non-framework symbol type.

  When ``name == "Unknown"``, acts as the bottom identity element of the
  :func:`union_symbol_types` bounded join-semilattice.

  Attributes:
      name: Type label string (defaults to ``'Unknown'``).
  """

  name: str = "Unknown"

  def __str__(self) -> str:
    """Render this symbol type to its canonical string representation.

    Returns:
        Canonical string representation.
    """
    return render_symbol_type(self)


@dataclasses.dataclass(frozen=True, slots=True)
class TensorSymbolType:
  """Represent an N-dimensional array or tensor associated with a specific framework.

  Attributes:
      framework: Framework key (e.g., ``'torch'`` or ``'jax'``) responsible for this tensor.
  """

  framework: str = "unknown"

  @property
  def name(self) -> str:
    """Return the canonical symbol category name ``'Tensor'``.

    Returns:
        ``'Tensor'``.
    """
    return "Tensor"

  def __str__(self) -> str:
    """Render this tensor symbol type to its canonical string representation.

    Returns:
        Canonical string representation.
    """
    return render_symbol_type(self)


@dataclasses.dataclass(frozen=True, slots=True)
class ModuleSymbolType:
  """Represent an imported module or sub-module namespace.

  Attributes:
      path: Fully qualified module path string (e.g., ``'torch.nn'``).
  """

  path: str = ""

  @property
  def name(self) -> str:
    """Return the canonical symbol category name ``'Module'``.

    Returns:
        ``'Module'``.
    """
    return "Module"

  def __str__(self) -> str:
    """Render this module symbol type to its canonical string representation.

    Returns:
        Canonical string representation.
    """
    return render_symbol_type(self)


@dataclasses.dataclass(frozen=True, slots=True)
class FunctionSymbolType:
  """Represent a resolved callable or function definition.

  Attributes:
      qualified_name: Fully qualified callable path (e.g., ``'torch.sin'`` or ``'Model.forward'``).
  """

  qualified_name: str = ""

  @property
  def name(self) -> str:
    """Return the canonical symbol category name ``'Function'``.

    Returns:
        ``'Function'``.
    """
    return "Function"

  def __str__(self) -> str:
    """Render this function symbol type to its canonical string representation.

    Returns:
        Canonical string representation.
    """
    return render_symbol_type(self)


@dataclasses.dataclass(frozen=True, slots=True)
class UnionSymbolType:
  """Represent a flattened, order-independent union of distinct symbol types.

  Attributes:
      members: Immutable set of member ``SymbolType`` instances in the union.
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

  def __str__(self) -> str:
    """Render this union symbol type to its canonical string representation.

    Returns:
        Canonical ``Union[...]`` string representation.
    """
    return render_symbol_type(self)


SymbolType: typing.TypeAlias = (
  UnknownSymbolType | TensorSymbolType | ModuleSymbolType | FunctionSymbolType | UnionSymbolType
)

TensorType: typing.TypeAlias = TensorSymbolType
ModuleType: typing.TypeAlias = ModuleSymbolType
UnionType: typing.TypeAlias = UnionSymbolType


def _flatten_non_bottom_members(sym: SymbolType, acc: list[SymbolType]) -> None:
  """Collect flattened leaf symbol types excluding the lattice bottom ``UnknownSymbolType()``.

  Args:
      sym: Input ``SymbolType`` to flatten.
      acc: Mutable accumulator list for non-bottom leaf symbol types.
  """
  match sym:
    case UnionSymbolType(members=members):
      for member in members:
        _flatten_non_bottom_members(member, acc)
    case UnknownSymbolType(name="Unknown"):
      return
    case UnknownSymbolType() | TensorSymbolType() | ModuleSymbolType() | FunctionSymbolType():
      acc.append(sym)
    case _ as unreachable:  # pragma: no cover
      assert_never(unreachable)


def union_symbol_types(types: Iterable[SymbolType]) -> SymbolType:
  """Combine ``types`` into a canonical ``SymbolType`` satisfying join-semilattice laws.

  Enforces:
  - Nested :class:`UnionSymbolType` flattening,
  - Identity absorption of bottom ``UnknownSymbolType()``,
  - Order-independent deduplication via ``frozenset``, and
  - Empty / singleton collapse.

  Args:
      types: Iterable of ``SymbolType`` values to merge.

  Returns:
      Canonical merged ``SymbolType``.
  """
  leaves: list[SymbolType] = []
  for item in types:
    _flatten_non_bottom_members(item, leaves)

  unique_members = frozenset(leaves)
  if not unique_members:
    return UnknownSymbolType()
  if len(unique_members) == 1:
    return next(iter(unique_members))
  return UnionSymbolType(members=unique_members)


def fold_symbol_type(
  sym: SymbolType,
  *,
  on_unknown: Callable[[UnknownSymbolType], T],
  on_tensor: Callable[[TensorSymbolType], T],
  on_module: Callable[[ModuleSymbolType], T],
  on_function: Callable[[FunctionSymbolType], T],
  on_union: Callable[[frozenset[T]], T],
) -> T:
  """Catamorphism recursively folding a closed ``SymbolType`` value into ``T``.

  Args:
      sym: Closed ``SymbolType`` value to fold.
      on_unknown: Handler for :class:`UnknownSymbolType`.
      on_tensor: Handler for :class:`TensorSymbolType`.
      on_module: Handler for :class:`ModuleSymbolType`.
      on_function: Handler for :class:`FunctionSymbolType`.
      on_union: Algebra combining folded results of :class:`UnionSymbolType` members.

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
    case UnionSymbolType(members=members):
      folded_members = frozenset(
        fold_symbol_type(
          member,
          on_unknown=on_unknown,
          on_tensor=on_tensor,
          on_module=on_module,
          on_function=on_function,
          on_union=on_union,
        )
        for member in members
      )
      return on_union(folded_members)
    case _ as unreachable:  # pragma: no cover
      assert_never(unreachable)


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
  )


def symbol_types_equal(lhs: SymbolType, rhs: SymbolType) -> bool:
  """Check structural equality between two ``SymbolType`` values via catamorphism.

  Args:
      lhs: Left-hand ``SymbolType``.
      rhs: Right-hand ``SymbolType``.

  Returns:
      ``True`` when ``lhs`` and ``rhs`` denote the exact same algebraic symbol type.
  """
  return lhs == rhs and render_symbol_type(lhs) == render_symbol_type(rhs)


def contains_tensor_symbol(sym: SymbolType) -> bool:
  """Determine whether ``sym`` is a tensor or a union containing a tensor.

  Args:
      sym: ``SymbolType`` to inspect.

  Returns:
      ``True`` if ``sym`` is :class:`TensorSymbolType` or a :class:`UnionSymbolType` containing one.
  """
  return fold_symbol_type(
    sym,
    on_unknown=lambda _u: False,
    on_tensor=lambda _t: True,
    on_module=lambda _m: False,
    on_function=lambda _f: False,
    on_union=lambda flags: any(flags),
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
    on_tensor=lambda t: t.framework if t.framework else None,
    on_module=lambda _m: None,
    on_function=lambda _f: None,
    on_union=_combine_frameworks,
  )


PRETTY_SYMBOL_TYPE: Pretty[SymbolType] = Pretty(render=render_symbol_type)
EQ_SYMBOL_TYPE: Eq[SymbolType] = Eq(eq=symbol_types_equal)


@dataclasses.dataclass
class Scope:
  """Represent a lexical variable scope (Global, Class, or Function).

  Attributes:
      parent: Enclosing ``Scope`` (``None`` for global scope).
      name: Debug label for the scope (``str``).
      symbols: Mapping from variable identifier to inferred ``SymbolType``.
  """

  parent: Scope | None = None
  name: str = "<root>"
  symbols: dict[str, SymbolType] = dataclasses.field(default_factory=dict)

  def set(self, name: str, sym_type: SymbolType) -> None:
    """Register a symbol in the current scope.

    Args:
        name: Variable identifier.
        sym_type: Inferred ``SymbolType`` instance.
    """
    self.symbols[name] = sym_type

  def get(self, name: str) -> SymbolType | None:
    """Resolve a symbol, traversing parent scopes when not defined locally.

    Args:
        name: Variable identifier to look up.

    Returns:
        The ``SymbolType`` if found, otherwise ``None``.
    """
    if name in self.symbols:
      return self.symbols[name]
    if self.parent is not None:
      return self.parent.get(name)
    return None

  def snapshot(self) -> dict[str, SymbolType]:
    """Return a shallow copy of the current local symbol table for branching.

    Returns:
        A dictionary mapping symbol names to their types in the current scope.
    """
    return self.symbols.copy()


__all__ = [
  "EQ_SYMBOL_TYPE",
  "PRETTY_SYMBOL_TYPE",
  "FunctionSymbolType",
  "ModuleSymbolType",
  "ModuleType",
  "Scope",
  "SymbolType",
  "TensorSymbolType",
  "TensorType",
  "UnionSymbolType",
  "UnionType",
  "UnknownSymbolType",
  "contains_tensor_symbol",
  "fold_symbol_type",
  "render_symbol_type",
  "resolve_tensor_framework",
  "symbol_types_equal",
  "union_symbol_types",
]
