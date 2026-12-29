"""Snapshot grounding gate and semantics standard tests for NVIDIA SASS (`sm_80` - `sm_100`)."""

from __future__ import annotations

from ml_ecosystem_snapshots.grounding.hardware import validate_sass_instruction
from ml_switcheroo_ir import Ok, prove_acyclic_sorted
from ml_switcheroo_types.ghost import get_sass_encoding_forms

from ml_switcheroo.core.compiler.backends.nvidia_sass.arch_profiles import (
  SmArchName,
  verify_canonical_sass_instruction,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass.backend import NvidiaSassBackend
from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import NvidiaSassInstruction
from ml_switcheroo.core.compiler.frontends.nvidia_sass.parser import NvidiaSassParser
from ml_switcheroo.core.compiler.isa import load_nvidia_sass_isa_catalog
from ml_switcheroo.core.graph import LogicalEdge, LogicalGraph, LogicalNode
from ml_switcheroo.frameworks.nvidia_sass import NvidiaSassAdapter
from ml_switcheroo.semantics.manager import SemanticsManager


def test_neural_ops_sass_variants() -> None:
  """Verify `SemanticsManager` resolves neural operations SASS macro variants."""
  mgr = SemanticsManager()
  variant = mgr.resolve_variant("Conv2d", "nvidia_sass")
  assert variant is not None
  assert variant["api"] == "Macro.Conv2d"

  variant_linear = mgr.resolve_variant("Linear", "nvidia_sass")
  assert variant_linear is not None
  assert variant_linear["api"] == "Macro.Linear"


def test_math_ops_sass_variants() -> None:
  """Verify `SemanticsManager` resolves math operations to canonical hardware SASS mnemonics."""
  mgr = SemanticsManager()

  variant_add = mgr.resolve_variant("Add", "nvidia_sass")
  assert variant_add is not None
  assert variant_add["api"] == "FADD"

  variant_mul = mgr.resolve_variant("Mul", "nvidia_sass")
  assert variant_mul is not None
  assert variant_mul["api"] == "FMUL"


def test_no_dummy_instructions_in_nvidia_sass() -> None:
  """Verify zero dummy placeholder instructions exist in the NVIDIA SASS ISA catalog."""
  data = load_nvidia_sass_isa_catalog()
  for k in data:
    assert not k.startswith("DUMMY_NVIDIA_SASS_INST"), f"Found dummy instruction: {k}"
  assert "FFMA" in data
  assert "LDG" in data
  assert len(get_sass_encoding_forms("sm_100")) == 2


def _assert_sass_source_fully_grounded(sass_code: str, sm_arch: SmArchName) -> int:
  """Parse `sass_code` and assert every `NvidiaSassInstruction` passes canonical and snapshot grounding.

  Args:
      sass_code: Textual NVIDIA SASS kernel listing.
      sm_arch: Target SM architecture (`'sm_80'`, `'sm_89'`, `'sm_90'`, `'sm_100'`).

  Returns:
      Count of verified `NvidiaSassInstruction` nodes.
  """
  module = NvidiaSassParser(sass_code).parse()
  inst_count = 0
  for node in module.statements:
    if not isinstance(node, NvidiaSassInstruction):
      continue
    inst_count += 1
    op_texts = [op.to_text().strip() for op in node.operands]
    canon_res = verify_canonical_sass_instruction(node.opcode, op_texts, sm_arch=sm_arch)
    assert isinstance(canon_res, Ok), f"Canonical verification failed for {node.to_text()} on {sm_arch}: {canon_res}"
    assert not canon_res.value.has_errors

    snap_rep = validate_sass_instruction(node.opcode, sm_arch, op_texts)
    assert not snap_rep.has_errors, (
      f"Snapshot grounding error on '{node.to_text().strip()}' ({sm_arch}): {snap_rep.diagnostics}"
    )
  return inst_count


def test_tiered_examples_and_multi_sm_synthesized_macros_pass_grounding() -> None:
  """Verify every instruction emitted across tiered examples and multi-SM macros is 100% grounded."""
  adapter = NvidiaSassAdapter()
  for tier_key, code in adapter.get_tiered_examples().items():
    verified = _assert_sass_source_fully_grounded(code, "sm_80")
    assert verified >= 4, f"Expected >= 4 hardware instructions in {tier_key}"

  # Build representative multi-op graph exercising SIMT, warp reductions, and Tensor Core GEMM
  graph = LogicalGraph(
    nodes=[
      LogicalNode("x", "Input", attributes={"shape": "[64, 16]", "dtype": "float16"}),
      LogicalNode("w", "Input", attributes={"shape": "[16, 64]", "dtype": "float16"}),
      LogicalNode("mm", "Linear", attributes={"in_features": 16, "out_features": 64, "dtype": "float16"}),
      LogicalNode("abs_n", "Abs"),
      LogicalNode("act", "ReLU"),
      LogicalNode("ln", "LayerNorm", attributes={"normalized_shape": 64}),
      LogicalNode("out", "Output"),
    ],
    edges=[
      LogicalEdge(source="x", target="mm"),
      LogicalEdge(source="w", target="mm"),
      LogicalEdge(source="mm", target="abs_n"),
      LogicalEdge(source="abs_n", target="act"),
      LogicalEdge(source="act", target="ln"),
      LogicalEdge(source="ln", target="out"),
    ],
  )
  proven = prove_acyclic_sorted(graph)
  assert isinstance(proven, Ok)

  archs: tuple[SmArchName, ...] = ("sm_80", "sm_89", "sm_90", "sm_100")
  for sm_arch in archs:
    backend = NvidiaSassBackend(target_arch=sm_arch)
    sass_text = backend.compile_proven(proven.value)
    count = _assert_sass_source_fully_grounded(sass_text, sm_arch)
    assert count >= 15
