"""Test module for sealed SymbolType algebraic data types, catamorphisms, and Scope."""

from __future__ import annotations

import dataclasses

from ml_switcheroo.analysis.symbol_types import (
  EQ_SYMBOL_TYPE,
  PRETTY_SYMBOL_TYPE,
  FunctionSymbolType,
  ModuleSymbolType,
  Scope,
  SymbolType,
  TensorSymbolType,
  UnionSymbolType,
  UnknownSymbolType,
  contains_tensor_symbol,
  fold_symbol_type,
  render_symbol_type,
  resolve_tensor_framework,
  symbol_types_equal,
  union_symbol_types,
)


def test_unknown_symbol_type_and_immutability() -> None:
  """Verify ``UnknownSymbolType`` defaults, string rendering, equality, and immutability."""
  sym1 = UnknownSymbolType()
  sym2 = UnknownSymbolType(name="Unknown")
  sym3 = UnknownSymbolType(name="int")

  assert sym1.name == "Unknown"
  assert str(sym1) == "Unknown"
  assert str(sym3) == "int"
  assert sym1 == sym2
  assert sym1 != sym3
  assert symbol_types_equal(sym1, sym2) is True
  assert symbol_types_equal(sym1, sym3) is False
  assert EQ_SYMBOL_TYPE.eq(sym1, sym2) is True
  assert PRETTY_SYMBOL_TYPE.render(sym3) == "int"
  assert dataclasses.replace(sym1, name="ok") == UnknownSymbolType(name="ok")
  assert hash(sym1) == hash(sym2)


def test_tensor_module_and_function_symbol_types() -> None:
  """Verify ``TensorSymbolType``, ``ModuleSymbolType``, and ``FunctionSymbolType`` invariants."""
  t_torch = TensorSymbolType(framework="torch")
  t_jax = TensorSymbolType(framework="jax")
  t_empty = TensorSymbolType(framework="")

  assert t_torch.name == "Tensor"
  assert str(t_torch) == "Tensor[torch]"
  assert str(t_empty) == "Tensor"
  assert t_torch != t_jax

  m_nn = ModuleSymbolType(path="torch.nn")
  m_empty = ModuleSymbolType(path="")
  assert m_nn.name == "Module"
  assert str(m_nn) == "Module[torch.nn]"
  assert str(m_empty) == "Module"

  f_sin = FunctionSymbolType(qualified_name="torch.sin")
  f_empty = FunctionSymbolType(qualified_name="")
  assert f_sin.name == "Function"
  assert str(f_sin) == "Function[torch.sin]"
  assert str(f_empty) == "Function"


def test_union_symbol_types_semilattice_laws() -> None:
  """Verify flattening, bottom absorption, deduplication, and singleton collapse."""
  bot = UnknownSymbolType()
  t_torch = TensorSymbolType(framework="torch")
  t_jax = TensorSymbolType(framework="jax")
  m_nn = ModuleSymbolType(path="torch.nn")
  custom = UnknownSymbolType(name="int")

  assert union_symbol_types(()) == bot
  assert union_symbol_types((bot, bot)) == bot
  assert union_symbol_types((bot, t_torch)) == t_torch
  assert union_symbol_types((t_torch, bot)) == t_torch
  assert union_symbol_types((t_torch, t_torch)) == t_torch

  u_ab = union_symbol_types((t_torch, t_jax))
  u_ba = union_symbol_types((t_jax, t_torch))
  assert isinstance(u_ab, UnionSymbolType)
  assert u_ab.name == "Union"
  assert u_ab == u_ba
  assert u_ab.types == (t_jax, t_torch)
  assert str(u_ab) == "Union[Tensor[jax], Tensor[torch]]"

  # Associativity & nested union flattening
  u_left = union_symbol_types((union_symbol_types((t_torch, m_nn)), custom))
  u_right = union_symbol_types((t_torch, union_symbol_types((m_nn, custom))))
  assert u_left == u_right
  assert isinstance(u_left, UnionSymbolType)
  assert len(u_left.members) == 3


def test_fold_contains_tensor_and_resolve_framework() -> None:
  """Verify ``fold_symbol_type``, ``contains_tensor_symbol``, and ``resolve_tensor_framework``."""
  t_torch = TensorSymbolType(framework="torch")
  t_jax = TensorSymbolType(framework="jax")
  t_empty = TensorSymbolType(framework="")
  m_nn = ModuleSymbolType(path="torch.nn")
  f_fn = FunctionSymbolType(qualified_name="pkg.fn")
  u_no_tensor = union_symbol_types((m_nn, f_fn))
  u_with_tensor = union_symbol_types((t_torch, t_jax, m_nn))

  assert contains_tensor_symbol(UnknownSymbolType()) is False
  assert contains_tensor_symbol(m_nn) is False
  assert contains_tensor_symbol(f_fn) is False
  assert contains_tensor_symbol(t_torch) is True
  assert contains_tensor_symbol(u_no_tensor) is False
  assert contains_tensor_symbol(u_with_tensor) is True

  assert resolve_tensor_framework(UnknownSymbolType()) is None
  assert resolve_tensor_framework(t_empty) is None
  assert resolve_tensor_framework(m_nn) is None
  assert resolve_tensor_framework(f_fn) is None
  assert resolve_tensor_framework(u_no_tensor) is None
  assert resolve_tensor_framework(t_torch) == "torch"
  assert resolve_tensor_framework(u_with_tensor) == "jax"

  depth = fold_symbol_type(
    u_with_tensor,
    on_unknown=lambda _u: 1,
    on_tensor=lambda _t: 1,
    on_module=lambda _m: 1,
    on_function=lambda _f: 1,
    on_union=lambda child_depths: 1 + max(child_depths),
  )
  assert depth == 2
  assert render_symbol_type(f_fn) == "Function[pkg.fn]"


def test_scope_hierarchy_and_snapshot() -> None:
  """Verify lexical ``Scope`` lookup, parent delegation, and local ``snapshot()``."""
  root = Scope(name="root")
  root.set("x", TensorSymbolType(framework="torch"))

  child = Scope(parent=root, name="child")
  child.set("y", TensorSymbolType(framework="jax"))

  assert root.get("x") == TensorSymbolType(framework="torch")
  assert root.get("y") is None

  assert child.get("x") == TensorSymbolType(framework="torch")
  assert child.get("y") == TensorSymbolType(framework="jax")
  assert child.get("z") is None

  snap: dict[str, SymbolType] = child.snapshot()
  assert snap == {"y": TensorSymbolType(framework="jax")}
