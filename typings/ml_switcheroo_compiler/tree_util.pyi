"""Strict type stubs for `ml_switcheroo_compiler.tree_util` (v0.0.4)."""

import dataclasses
import typing
from collections.abc import Callable, Iterable, Mapping, Sequence

from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.serialization.codecs import FrozenTensorArchive
from ml_switcheroo_ir import (
  Eq,
  HashableWitness,
  Monoid,
  Pretty,
  Result,
  Semigroup,
  Validation,
)
from ml_switcheroo_ir.typeclasses import (
  BOOL_ALL_MONOID as BOOL_ALL_MONOID,
)
from ml_switcheroo_ir.typeclasses import (
  BOOL_ANY_MONOID as BOOL_ANY_MONOID,
)

_P = typing.ParamSpec("_P")
_NodeT = typing.TypeVar("_NodeT")
_LeafA = typing.TypeVar("_LeafA")
_LeafB = typing.TypeVar("_LeafB")
_M = typing.TypeVar("_M")
_E = typing.TypeVar("_E")

AuxKey: typing.TypeAlias = str | int
AuxData: typing.TypeAlias = str | int | tuple[AuxKey, ...] | None

@typing.runtime_checkable
class CustomPyTreeNodeProtocol(typing.Protocol):
  """Protocol matching custom Python container instances registered with `PyTreeNodeTypeclass`.

  Attributes:
      __module__: Defining Python module name.
  """

  __module__: str

PyTreeLeaf: typing.TypeAlias = Tensor | float | int | bool | str | bytes | None
PyTree: typing.TypeAlias = (
  PyTreeLeaf | FrozenTensorArchive | CustomPyTreeNodeProtocol | Sequence["PyTree"] | Mapping[str, "PyTree"] | "TreeDef"
)

class TreeDef:
  """Structural descriptor of a flattened PyTree container hierarchy.

  Attributes:
      children_defs: Structural descriptors of immediate child subtrees.
      keys: Optional sorted dictionary keys when representing a mapping node.
      aux_data: Optional static auxiliary metadata for registered custom nodes.
  """

  children_defs: list[TreeDef]
  keys: list[str | int] | None
  aux_data: AuxData

  def __init__(
    self,
    node_type: type[_NodeT],
    children_defs: list[TreeDef] | None = ...,
    keys: list[str | int] | None = ...,
    aux_data: AuxData = ...,
  ) -> None:
    """Initialize a `TreeDef` container descriptor.

    Args:
        node_type: Container class for internal nodes or `type(None)` for leaves.
        children_defs: Immediate child `TreeDef` descriptors.
        keys: Optional mapping key list.
        aux_data: Optional auxiliary metadata for custom `PyTreeNodeTypeclass` nodes.
    """

TREE_DEF_EQ: Eq[TreeDef]
TREE_DEF_HASH: HashableWitness[TreeDef]
TREE_DEF_PRETTY: Pretty[TreeDef]

@dataclasses.dataclass(frozen=True)
class PyTreeNodeTypeclass(typing.Generic[_NodeT]):
  """Open typeclass witness registering `_NodeT` as a flattenable PyTree container.

  Attributes:
      node_type: Concrete container class `_NodeT`.
      flatten_fn: Function decomposing `_NodeT` into `(child_pytrees, aux_data)`.
      unflatten_fn: Function reconstructing `_NodeT` from `(aux_data, child_pytrees)`.
  """

  node_type: type[_NodeT]
  flatten_fn: Callable[[_NodeT], tuple[Sequence[PyTree], AuxData]]
  unflatten_fn: Callable[[AuxData, Sequence[PyTree]], _NodeT]

def register_pytree_node(
  node_cls: type[_NodeT],
  flatten_fn: Callable[[_NodeT], tuple[Sequence[PyTree], AuxData]],
  unflatten_fn: Callable[[AuxData, Sequence[PyTree]], _NodeT],
) -> PyTreeNodeTypeclass[_NodeT]:
  """Register `node_cls` with explicit `flatten_fn` and `unflatten_fn` combinators.

  Args:
      node_cls: Custom container class to register.
      flatten_fn: Child extraction and auxiliary metadata function.
      unflatten_fn: Container reconstruction function.

  Returns:
      Registered `PyTreeNodeTypeclass[_NodeT]` witness.
  """

def is_registered_pytree_node(node_cls: type[_NodeT]) -> bool:
  """Check whether `node_cls` has a registered `PyTreeNodeTypeclass` witness.

  Args:
      node_cls: Candidate container class.

  Returns:
      True when `node_cls` is registered as a custom PyTree node.
  """

def tree_flatten(tree: _NodeT) -> tuple[list[PyTreeLeaf], TreeDef]:
  """Flatten `tree` into an ordered list of leaves and its structural `TreeDef`.

  Args:
      tree: Arbitrary PyTree value or registered container.

  Returns:
      Pair `(leaves, treedef)`.
  """

def tree_unflatten(treedef: TreeDef, leaves: Iterable[_LeafA]) -> PyTree:
  """Reconstruct a PyTree from `treedef` and an iterable of `leaves`.

  Args:
      treedef: Structural `TreeDef` descriptor.
      leaves: Leaf sequence matching `treedef` arity.

  Returns:
      Reconstructed PyTree value.
  """

def tree_unflatten_result(treedef: TreeDef, leaves: Iterable[_LeafA]) -> Result[ValueError, PyTree]:
  """Reconstruct a PyTree returning `Result[ValueError, PyTree]` instead of raising.

  Args:
      treedef: Structural `TreeDef` descriptor.
      leaves: Leaf sequence matching `treedef` arity.

  Returns:
      `Ok(PyTree)` when leaf count and reconstruction succeed, else `Err(ValueError)`.
  """

def tree_map(f: Callable[_P, _LeafB], tree: PyTree, *rest: PyTree) -> PyTree:
  """Apply `f` elementwise across corresponding leaves of `tree` and `rest`.

  Args:
      f: Leaf transformation callable.
      tree: Primary PyTree structure.
      rest: Additional congruently structured PyTree arguments.

  Returns:
      Mapped PyTree preserving `tree` structure.
  """

def tree_map_result(f: Callable[_P, _LeafB], tree: PyTree, *rest: PyTree) -> Result[ValueError, PyTree]:
  """Apply `f` across congruent PyTrees returning `Result[ValueError, PyTree]`.

  Args:
      f: Leaf transformation callable.
      tree: Primary PyTree structure.
      rest: Additional congruently structured PyTree arguments.

  Returns:
      `Ok` mapped PyTree or `Err(ValueError)` on structure mismatch.
  """

def tree_leaves(tree: _NodeT) -> list[PyTreeLeaf]:
  """Extract the ordered leaf list of `tree`.

  Args:
      tree: Input PyTree or registered container.

  Returns:
      Ordered list of leaf values.
  """

def tree_structure(tree: _NodeT) -> TreeDef:
  """Extract the `TreeDef` structural descriptor of `tree`.

  Args:
      tree: Input PyTree or registered container.

  Returns:
      Structural `TreeDef` of `tree`.
  """

def tree_fold_map(monoid: Monoid[_M], fn: Callable[[PyTreeLeaf], _M], tree: _NodeT) -> _M:
  """Fold `tree` leaves into `_M` using `fn` and `monoid`.

  Args:
      monoid: Target `Monoid[_M]` algebra.
      fn: Leaf projection into `_M`.
      tree: Input PyTree structure.

  Returns:
      Accumulated monoidal value `_M`.
  """

def tree_all(tree: PyTree) -> bool:
  """Return `True` when all leaves of `tree` are truthy.

  Args:
      tree: Input PyTree structure.

  Returns:
      Conjunction over all leaf truth values.
  """

def tree_any(tree: PyTree) -> bool:
  """Return `True` when at least one leaf of `tree` is truthy.

  Args:
      tree: Input PyTree structure.

  Returns:
      Disjunction over all leaf truth values.
  """

def tree_all_by(pred: Callable[[PyTreeLeaf], bool], tree: _NodeT) -> bool:
  """Return `True` when `pred(leaf)` holds for every leaf of `tree`.

  Args:
      pred: Leaf predicate function.
      tree: Input PyTree structure.

  Returns:
      True when all leaves satisfy `pred`.
  """

def tree_any_by(pred: Callable[[PyTreeLeaf], bool], tree: _NodeT) -> bool:
  """Return `True` when `pred(leaf)` holds for at least one leaf of `tree`.

  Args:
      pred: Leaf predicate function.
      tree: Input PyTree structure.

  Returns:
      True when any leaf satisfies `pred`.
  """

def tree_traverse_result(
  fn: Callable[[PyTreeLeaf], Result[_E, PyTreeLeaf]],
  tree: PyTree,
) -> Result[_E, PyTree]:
  """Traverse `tree` leaves short-circuiting on the first `Err(_E)`.

  Args:
      fn: Effectful leaf function returning `Result[_E, PyTreeLeaf]`.
      tree: Input PyTree structure.

  Returns:
      `Ok` reconstructed PyTree or first `Err(_E)`.
  """

def tree_traverse_validation(
  sg: Semigroup[_E],
  fn: Callable[[PyTreeLeaf], Validation[_E, PyTreeLeaf]],
  tree: PyTree,
) -> Validation[_E, PyTree]:
  """Traverse `tree` leaves accumulating all errors via `Semigroup[_E]`.

  Args:
      sg: Error accumulation `Semigroup[_E]`.
      fn: Applicative leaf validator returning `Validation[_E, PyTreeLeaf]`.
      tree: Input PyTree structure.

  Returns:
      `Valid` reconstructed PyTree or `Invalid` accumulated errors.
  """

def tree_reduce(
  f: Callable[[PyTreeLeaf, PyTreeLeaf], PyTreeLeaf],
  tree: PyTree,
  initializer: PyTreeLeaf = ...,
) -> PyTreeLeaf:
  """Left-fold `tree` leaves using binary operator `f`.

  Args:
      f: Binary reduction callable over leaves.
      tree: Input PyTree structure.
      initializer: Optional initial accumulator value.

  Returns:
      Reduced leaf result.
  """

def tree_transpose(
  outer_treedef: TreeDef,
  inner_treedef: TreeDef,
  pytree_to_transpose: PyTree,
) -> PyTree:
  """Transpose nested PyTree structure `(outer_treedef, inner_treedef)` to `(inner_treedef, outer_treedef)`.

  Args:
      outer_treedef: Outer structural `TreeDef`.
      inner_treedef: Inner structural `TreeDef`.
      pytree_to_transpose: Nested PyTree value to transpose.

  Returns:
      Transposed nested PyTree value.
  """

__all__ = [
  "BOOL_ALL_MONOID",
  "BOOL_ANY_MONOID",
  "TREE_DEF_EQ",
  "TREE_DEF_HASH",
  "TREE_DEF_PRETTY",
  "AuxData",
  "AuxKey",
  "CustomPyTreeNodeProtocol",
  "PyTree",
  "PyTreeLeaf",
  "PyTreeNodeTypeclass",
  "TreeDef",
  "is_registered_pytree_node",
  "register_pytree_node",
  "tree_all",
  "tree_all_by",
  "tree_any",
  "tree_any_by",
  "tree_flatten",
  "tree_fold_map",
  "tree_leaves",
  "tree_map",
  "tree_map_result",
  "tree_reduce",
  "tree_structure",
  "tree_transpose",
  "tree_traverse_result",
  "tree_traverse_validation",
  "tree_unflatten",
  "tree_unflatten_result",
]
