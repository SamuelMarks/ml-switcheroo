"""Branch-completion unit tests for `v0.0.9` / `v0.0.4` algebraic modules."""

from __future__ import annotations

import libcst as cst
import ml_ecosystem_snapshots.compliance as snap_compliance
import numpy as np
import pytest
from ml_ecosystem_snapshots.errors import SnapshotEnvelopeFault
from ml_switcheroo_compiler.backends.op_adt import ReductionKind
from ml_switcheroo_compiler.core.errors import BackendEmitFault
from ml_switcheroo_ir import Err, Ok
from pydantic import JsonValue

import ml_switcheroo.frameworks.base as fw_base
import ml_switcheroo.frameworks.dialect_contracts as dialect_contracts
from ml_switcheroo.analysis.symbol_table import SymbolTable
from ml_switcheroo.analysis.symbol_types import TopSymbolType
from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.compiler.isa.cst import IsaComment, IsaInstruction, canonicalize_isa_node
from ml_switcheroo.core.compiler.sharding import estimate_tensor_memory
from ml_switcheroo.core.hooks import HookContext
from ml_switcheroo.core.strategies import unify_symbolic_reshape_dims
from ml_switcheroo.core.tensor_core import OnDeviceTraceTensor, _trace_reduce_axes, _trace_reduce_max
from ml_switcheroo.discovery.consensus import ConsensusEngine
from ml_switcheroo.frameworks.base import FrameworkSnapshot
from ml_switcheroo.testing.runner import EquivalenceRunner


def test_canonicalize_isa_node_already_normalized_opcode() -> None:
  """Verify `canonicalize_isa_node` handles already-normalized opcodes and non-instruction `IsaNode`s."""
  inst_lower = IsaInstruction(opcode="v_add_f32")
  assert canonicalize_isa_node(inst_lower, upper_case_opcode=False) == inst_lower
  inst_upper = IsaInstruction(opcode="FADD")
  assert canonicalize_isa_node(inst_upper, upper_case_opcode=True) == inst_upper
  comment = IsaComment(text="header")
  assert canonicalize_isa_node(comment) == comment


def test_estimate_tensor_memory_unrecognized_dtype_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `estimate_tensor_memory` falls back to bit-width heuristic when `estimate_tensor_memory_bytes` returns `Err`.

  Args:
      monkeypatch: Pytest monkeypatch fixture.
  """

  def _fail_est(_shape: list[int], _dtype: str) -> Err[str]:
    """Return `Err` to exercise local bit-width fallback.

    Args:
        _shape: Resolved shape list.
        _dtype: Dtype string.

    Returns:
        `Err(str)`.
    """
    return Err("unsupported")

  monkeypatch.setattr(snap_compliance, "estimate_tensor_memory_bytes", _fail_est)
  assert estimate_tensor_memory([4, 2], dtype="custom_mystery_64") == 64.0


def test_hook_context_resolve_type_top_symbol() -> None:
  """Verify `HookContext.resolve_type` renders `TopSymbolType` lattice element."""
  sym_table = SymbolTable()
  target_node = cst.Name("x")
  sym_table.record_type(target_node, TopSymbolType())
  ctx = HookContext(semantics=None, config=RuntimeConfig(), symbol_table=sym_table)
  assert ctx.resolve_type(target_node) == "Top"


def test_unify_symbolic_reshape_dims_invalid_target_expr() -> None:
  """Verify `unify_symbolic_reshape_dims` propagates `Err(ShapeUnificationError)` on unparseable target dimension."""
  res = unify_symbolic_reshape_dims([2, 6], ["bad @@ expr"])
  assert isinstance(res, Err)


def test_trace_reduce_max_none_and_tuple_axes() -> None:
  """Verify `_trace_reduce_max` handles `axis=None` and multi-axis `Sequence[int]`."""
  tensor = OnDeviceTraceTensor(shape=(2, 3), data=[1.0, 5.0, 2.0, 4.0, 3.0, 6.0])
  reduced_all = _trace_reduce_max(tensor, axis=None)
  assert reduced_all.shape == ()
  assert reduced_all.data == [6.0]

  reduced_seq = _trace_reduce_max(tensor, axis=(0, 1), keepdims=True)
  assert reduced_seq.shape == (1, 1)
  assert reduced_seq.data == [6.0]

  sum_all = _trace_reduce_axes(tensor, axis=None, keepdims=False, op_kind=ReductionKind.SUM)
  assert sum_all.shape == ()
  assert sum_all.data == [21.0]


def test_consensus_discover_clusters_monadic_ok_branch() -> None:
  """Verify `ConsensusEngine.discover_clusters_monadic` merges `Ok` framework vocabularies."""
  engine = ConsensusEngine(frameworks=["json"])
  step_res = engine.discover_clusters_monadic(threshold=0.5).run(None)
  assert isinstance(step_res.outcome, Ok)
  assert len(engine.vocabulary) > 0


def test_framework_snapshot_from_raw_missing_api_path_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `FrameworkSnapshot.from_raw` backfills missing `api_path` and handles `hydrate_ghost_ref` `Err`.

  Args:
      monkeypatch: Pytest monkeypatch fixture.
  """
  raw_no_api: dict[str, JsonValue] = {
    "version": "1.0",
    "categories": {
      "math": [
        {"name": "math.sin", "kind": "function"},
      ]
    },
  }
  snap1 = FrameworkSnapshot.from_raw(raw_no_api)
  assert snap1.categories["math"][0].api_path == "math.sin"

  def _fail_hydrate(_payload: JsonValue) -> Err[SnapshotEnvelopeFault]:
    """Return `Err` to exercise `GhostRef.model_validate` fallback.

    Args:
        _payload: Ignored raw payload.

    Returns:
        `Err(SnapshotEnvelopeFault)`.
    """
    return Err(SnapshotEnvelopeFault(reason="forced"))

  monkeypatch.setattr(fw_base, "hydrate_ghost_ref", _fail_hydrate)
  raw_with_api: dict[str, JsonValue] = {
    "version": "1.0",
    "categories": {
      "math": [
        {"name": "cos", "api_path": "math.cos", "kind": "function"},
      ]
    },
  }
  snap2 = FrameworkSnapshot.from_raw(raw_with_api)
  assert snap2.categories["math"][0].api_path == "math.cos"


def test_align_dialect_tensor_err_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `EquivalenceRunner.align_dialect_tensor` returns input `arr` when conversion returns `Err`.

  Args:
      monkeypatch: Pytest monkeypatch fixture.
  """

  def _fail_convert(
    _src: dialect_contracts.ExecutableDialectContract,
    _dst: dialect_contracts.ExecutableDialectContract,
    _tensor: dialect_contracts.DialectTensor,
    *,
    adapt_spatial_layout: bool = True,
  ) -> Err[BackendEmitFault]:
    """Return `Err(BackendEmitFault)` to test fallback return.

    Args:
        _src: Source dialect contract.
        _dst: Target dialect contract.
        _tensor: Input dialect tensor.
        adapt_spatial_layout: Spatial layout flag.

    Returns:
        `Err(BackendEmitFault)`.
    """
    _ = adapt_spatial_layout
    return Err(BackendEmitFault(backend="jax", node_id=None, op_type=None, reason="forced"))

  monkeypatch.setattr(dialect_contracts, "convert_tensor_between_dialects", _fail_convert)
  runner = EquivalenceRunner()
  arr = np.ones((2, 2), dtype=np.float32)
  out = runner.align_dialect_tensor("torch", "jax", arr)
  assert out is arr
