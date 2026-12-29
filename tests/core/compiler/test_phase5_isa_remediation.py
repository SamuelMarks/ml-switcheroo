"""Comprehensive Phase 5 tests for remediated NVIDIA SASS and AMD RDNA ISA backends and frontends."""

from __future__ import annotations

import pytest

from ml_switcheroo.core.compiler.backends.nvidia_sass.backend import NvidiaSassBackend
from ml_switcheroo.core.compiler.backends.nvidia_sass.macros import (
  expand_batchnorm2d,
  expand_crossentropyloss,
  expand_generic_activation,
  expand_generic_dropout,
  expand_generic_loss,
  expand_gru,
  expand_lstm,
  expand_mean,
  expand_mseloss,
  expand_multiheadattention,
  expand_rnn,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass.macros import expand_conv2d as sass_expand_conv2d
from ml_switcheroo.core.compiler.backends.nvidia_sass.macros import expand_dropout as sass_expand_dropout
from ml_switcheroo.core.compiler.backends.nvidia_sass.macros import expand_flatten as sass_expand_flatten
from ml_switcheroo.core.compiler.backends.nvidia_sass.macros import expand_gelu as sass_expand_gelu
from ml_switcheroo.core.compiler.backends.nvidia_sass.macros import expand_generic_linalg as sass_expand_generic_linalg
from ml_switcheroo.core.compiler.backends.nvidia_sass.macros import expand_generic_norm as sass_expand_generic_norm
from ml_switcheroo.core.compiler.backends.nvidia_sass.macros import (
  expand_generic_reduction as sass_expand_generic_reduction,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass.macros import expand_linear as sass_expand_linear
from ml_switcheroo.core.compiler.backends.nvidia_sass.macros import expand_relu as sass_expand_relu
from ml_switcheroo.core.compiler.backends.nvidia_sass.macros import expand_reshape as sass_expand_reshape
from ml_switcheroo.core.compiler.backends.nvidia_sass.macros import expand_sigmoid as sass_expand_sigmoid
from ml_switcheroo.core.compiler.backends.nvidia_sass.macros import expand_tanh as sass_expand_tanh
from ml_switcheroo.core.compiler.backends.nvidia_sass.printer import NvidiaSassPrinter
from ml_switcheroo.core.compiler.backends.nvidia_sass.synthesizer import NvidiaSassSynthesizer
from ml_switcheroo.core.compiler.backends.rdna.macros import expand_conv2d as rdna_expand_conv2d
from ml_switcheroo.core.compiler.backends.rdna.macros import expand_conv3d as rdna_expand_conv3d
from ml_switcheroo.core.compiler.backends.rdna.macros import expand_gelu as rdna_expand_gelu
from ml_switcheroo.core.compiler.backends.rdna.macros import expand_generic_norm as rdna_expand_generic_norm
from ml_switcheroo.core.compiler.backends.rdna.macros import expand_layernorm
from ml_switcheroo.core.compiler.backends.rdna.macros import expand_linear as rdna_expand_linear
from ml_switcheroo.core.compiler.backends.rdna.macros import expand_relu as rdna_expand_relu
from ml_switcheroo.core.compiler.backends.rdna.printer import RdnaPrinter
from ml_switcheroo.core.compiler.backends.rdna.synthesizer import RdnaBackend, RdnaDualRegisterAllocator
from ml_switcheroo.core.compiler.frontends.nvidia_sass.analysis import NvidiaSassAnalyzer
from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassImmediate,
  NvidiaSassInstruction,
  NvidiaSassLabelRef,
  NvidiaSassPredicate,
  NvidiaSassRegister,
)
from ml_switcheroo.core.compiler.frontends.nvidia_sass.lifter import NvidiaSassLifter
from ml_switcheroo.core.compiler.frontends.nvidia_sass.parser import NvidiaSassParser
from ml_switcheroo.core.compiler.frontends.rdna.analysis import RdnaAnalyzer
from ml_switcheroo.core.compiler.frontends.rdna.cst import RdnaComment, RdnaImmediate, RdnaInstruction, RdnaVGPR
from ml_switcheroo.core.compiler.frontends.rdna.lifter import RdnaLifter
from ml_switcheroo.core.compiler.frontends.rdna.parser import RdnaParser
from ml_switcheroo.core.compiler.ir import LogicalEdge, LogicalGraph, LogicalNode
from ml_switcheroo.core.compiler.isa.allocator import GenericRegisterAllocator
from ml_switcheroo.core.escape_hatch import EscapeHatch


def test_generic_register_allocator_reserved_abi_free_temp_and_temp_scope() -> None:
  """Verify `reserved_ids`, `abi_input_ids`, `free_temp`, and `temp_scope` recycling."""
  alloc = GenericRegisterAllocator(
    16,
    lambda idx: NvidiaSassRegister(name=f"R{idx}"),
    reserved_ids=frozenset(range(4)),
    abi_input_ids=(0, 1),
  )
  # ABI inputs draw from (0, 1), then overflow into unreserved general pool (4..)
  assert alloc.get_abi_input_register("in0").name == "R0"
  assert alloc.get_abi_input_register("in0").name == "R0"
  assert alloc.get_abi_input_register("in1").name == "R1"
  assert alloc.get_abi_input_register("in2").name == "R4"

  # Freeing a reserved ABI register never leaks it into the general `_free_pool`
  alloc.free_register("in0")
  assert 0 not in alloc._free_pool

  # `free_temp` recycles matching temp and ignores unknown temp registers
  t1 = alloc.allocate_temp()
  assert t1.name == "R5"
  alloc.free_temp(NvidiaSassRegister(name="R999"))
  alloc.free_temp(t1)
  assert 5 in alloc._free_pool

  # `temp_scope` recycles scores of temps so multi-layer loops never overflow small pools
  for _layer in range(25):
    with alloc.temp_scope():
      temps = [alloc.allocate_temp() for _ in range(6)]
      assert len({r.name for r in temps}) == 6


def test_rdna_dual_register_allocator_sgpr_and_even_64bit_vgpr_pairs() -> None:
  """Verify `RdnaDualRegisterAllocator` SGPR pool, even-aligned 64-bit `v[2k:2k+1]` pairs, and overflow."""
  dual = RdnaDualRegisterAllocator(max_vgprs=6, max_sgprs=8)
  s_named = dual.get_scalar_register("loop_bound")
  assert s_named.index == 2  # s[0:1] reserved for AMDHSA kernarg pointer
  assert dual.get_scalar_register("loop_bound").index == 2
  s_tmp = dual.allocate_scalar_temp()
  assert s_tmp.index == 3

  v0 = dual.get_register("x")
  assert v0.index == 0
  # Next even-aligned contiguous pair must skip (0,1) and allocate v[2:3]
  pair1 = dual.allocate_addr_pair()
  assert pair1.index == 2
  assert pair1.count == 2
  assert pair1.to_text() == "v[2:3]"

  with dual.temp_scope():
    pair2 = dual.allocate_addr_pair()
    assert pair2.to_text() == "v[4:5]"
    with pytest.raises(ValueError, match="even-aligned 64-bit VGPR pair"):
      dual.allocate_addr_pair()

  # `pair2` was recycled on `temp_scope` exit!
  pair2_reused = dual.allocate_addr_pair()
  assert pair2_reused.to_text() == "v[4:5]"

  dual.reset()
  assert dual.peak_vgpr_count == 1
  assert dual.peak_sgpr_count == 2


def test_nvidia_sass_fixes_negation_mufu_labelref_cuobjdump_comments_and_escape_hatches() -> None:
  """Verify SASS uppercase mnemonics, single `@P0`, `NvidiaSassLabelRef`, `/*...*/`, and escape hatches."""
  printer = NvidiaSassPrinter()
  lbl_ref = NvidiaSassLabelRef(name="L_TARGET")
  assert lbl_ref.to_text() == "L_TARGET"

  # Guarded and unguarded predicates both render with a single `@P0`
  inst_guarded = NvidiaSassInstruction(
    opcode="bra",
    operands=[lbl_ref],
    predicate=NvidiaSassPredicate(name="P0", is_guard=True),
  )
  inst_unguarded = NvidiaSassInstruction(
    opcode="bra",
    operands=[lbl_ref],
    predicate=NvidiaSassPredicate(name="P0", is_guard=False),
  )
  assert "@@P0" not in printer.emit([inst_guarded, inst_unguarded])
  assert "@P0 BRA" in printer.emit([inst_guarded])
  assert "@P0 bra" in inst_unguarded.to_text()

  # Case-insensitive loop bound recovery
  lower_cmp = NvidiaSassInstruction(
    opcode="isetp.lt.and",
    operands=[
      NvidiaSassPredicate(name="P0"),
      NvidiaSassRegister(name="PT"),
      NvidiaSassRegister(name="R8"),
      NvidiaSassImmediate(value=7),
      NvidiaSassRegister(name="PT"),
    ],
  )
  assert NvidiaSassAnalyzer.analyze_block("Conv2d", [lower_cmp])["kernel_size"] == 7

  # `cuobjdump -sass` inline `/*0000*/` block comments parse cleanly
  cuobjdump_code = "/*0000*/ MOV R8, R0; /* 0x00000a00 */\n/*0010*/ @P0 BRA L_END;\nL_END:\n/*0020*/ EXIT;\n"
  parsed_sass = NvidiaSassParser(cuobjdump_code).parse()
  assert any(isinstance(s, NvidiaSassInstruction) and s.opcode == "MOV" for s in parsed_sass.statements)
  raw_lifted = NvidiaSassLifter(mode="raw").lift(parsed_sass.statements)
  assert len(raw_lifted.nodes) == 2  # MOV + BRA; trailing EXIT skipped when nodes non-empty

  # Check subtracted operands (`-R...`), `MUFU.*`, 4-byte `IMAD`, `input_regs`, and generic escape hatches
  alloc = GenericRegisterAllocator(64, lambda idx: NvidiaSassRegister(name=f"R{idx}"), reserved_ids=frozenset(range(8)))
  in_r0 = NvidiaSassRegister(name="R0")
  in_r1 = NvidiaSassRegister(name="R1")

  with alloc.temp_scope():
    bn_text = printer.emit(expand_batchnorm2d(alloc, "bn", {"eps": 1e-5}, (in_r0,)))
  assert "MUFU.RSQ" in bn_text
  assert "-R" in bn_text

  with alloc.temp_scope():
    mse_text = printer.emit(expand_mseloss(alloc, "mse", {"elements": 16}, (in_r0, in_r1)))
  assert "-R" in mse_text

  with alloc.temp_scope():
    ce_text = printer.emit(expand_crossentropyloss(alloc, "ce", {"elements": 16}, (in_r0,)))
  assert "MUFU.LG2" in ce_text
  assert "-R" in ce_text

  with alloc.temp_scope():
    conv_text = printer.emit(sass_expand_conv2d(alloc, "cv", {"k": 3}, (in_r0, in_r1)))
  assert ", 4," in conv_text
  assert "L_KX_cv;" in conv_text  # no `L_KX_cv:;`

  # Exercise remaining 4-arg input_regs branches & generic manifest escape hatches
  # Wrapping each call in `alloc.temp_scope()` also proves 12+ macros fit inside 64 registers without leaking!
  for fn in (
    sass_expand_linear,
    sass_expand_dropout,
    sass_expand_flatten,
    sass_expand_reshape,
    sass_expand_relu,
    sass_expand_sigmoid,
    sass_expand_tanh,
    sass_expand_gelu,
    expand_mean,
    expand_rnn,
    expand_lstm,
    expand_gru,
  ):
    with alloc.temp_scope():
      assert len(fn(alloc, "op", {}, (in_r0, in_r1))) >= 3

  for stub_fn in (
    expand_multiheadattention,
    sass_expand_generic_reduction,
    expand_generic_dropout,
    expand_generic_loss,
    sass_expand_generic_linalg,
    sass_expand_generic_norm,
    expand_generic_activation,
  ):
    with alloc.temp_scope():
      stub_text = printer.emit(stub_fn(alloc, "stub", {}))
    assert "<SWITCHEROO_FAILED_TO_TRANS>" in stub_text

  # Custom `// Macro.*` and `// comment` opcodes in `NvidiaSassSynthesizer._handle_custom_opcode`
  synth = NvidiaSassSynthesizer()
  assert any("BEGIN ReLU" in str(n) for n in (synth._handle_custom_opcode("// Macro.ReLU", "r1", {}, (in_r0,)) or []))
  unk_macro = synth._handle_custom_opcode("Macro.NonExistentSassMacro", "u1", {}) or []
  assert any("<SWITCHEROO_FAILED_TO_TRANS>" in str(n) for n in unk_macro)
  cmt_op = synth._handle_custom_opcode("// custom comment op", "u2", {}) or []
  assert any("<SWITCHEROO_FAILED_TO_TRANS>" in str(n) for n in cmt_op)


def test_rdna_amdhsa_envelope_dual_alloc_comments_conv_fixes_and_escape_hatches() -> None:
  """Verify RDNA AMDHSA kernel directives, `s_endpgm`, `//` + `/*...*/` comments, Conv2d/3d, and escape hatches."""
  backend = RdnaBackend()
  g = LogicalGraph(
    name="RdnaTest",
    nodes={
      "x": LogicalNode("x", "Input", attributes={"name": "x"}),
      "c2": LogicalNode("c2", "Conv2d", attributes={"k": 3}),
      "c3": LogicalNode("c3", "Conv3d", attributes={"k": 3}),
      "fc": LogicalNode("fc", "Linear", attributes={"in_features": 16, "bias": True}),
      "act": LogicalNode("act", "ReLU"),
      "ln": LogicalNode("ln", "LayerNorm"),
      "gelu": LogicalNode("gelu", "GELU"),
      "out": LogicalNode("out", "Output"),
    },
    edges=[
      LogicalEdge("x", "c2"),
      LogicalEdge("c2", "c3"),
      LogicalEdge("c3", "fc"),
      LogicalEdge("fc", "act"),
      LogicalEdge("act", "ln"),
      LogicalEdge("ln", "gelu"),
      LogicalEdge("gelu", "out"),
    ],
  )
  asm = backend.compile(g)
  assert '.amdgcn_target "amdgcn-amd-amdhsa--gfx1030"' in asm
  assert ".amdhsa_kernel switcheroo_kernel" in asm
  assert ".end_amdhsa_kernel" in asm
  assert "s_endpgm" in asm
  assert "s_cbranch_vccnz" not in asm
  assert "v_add_f32       v" not in asm.split("BEGIN Linear")[0]  # no float pointer math in Conv2d
  assert EscapeHatch.count_hatches_any_dialect(asm) == 0

  # Roundtrip parse & lift of full AMDHSA output + `//` and multi-line `/* ... */` comments
  extra_comments = "// C-style RDNA line comment\n/* Multi-line\n   block comment */\n"
  parsed = RdnaParser(extra_comments + asm).parse()
  assert any(isinstance(s, RdnaComment) and s.prefix == "//" for s in parsed.statements)
  lifted = RdnaLifter().lift(parsed.statements)
  assert {"x", "c2", "c3", "fc", "act", "ln", "gelu", "output"} <= set(lifted.nodes.keys())
  assert lifted.nodes["c3"].attributes["kernel_size"] == 3

  # Unclosed trailing `/*` block comment raises SyntaxParseError cleanly through `_parse_chunk`
  from ml_switcheroo.exceptions import SyntaxParseError

  with pytest.raises(SyntaxParseError):
    RdnaParser("v_nop\n/* unclosed").parse()

  # Uppercase cmp opcode in RdnaAnalyzer
  up_cmp = RdnaInstruction(opcode="S_CMP_LT_I32", operands=[RdnaVGPR(index=0), RdnaImmediate(value=5)])
  assert RdnaAnalyzer.analyze_block("Conv2d", [up_cmp])["k"] == 5

  # Direct macro checks with `input_regs`
  dual = RdnaDualRegisterAllocator()
  printer = RdnaPrinter()
  in_v0 = RdnaVGPR(index=0)
  assert "s_lshl_b32" in printer.emit(rdna_expand_conv2d(dual, "cv2", {"k": 3}, (in_v0,)))
  assert "L_KZ_cv3:" in printer.emit(rdna_expand_conv3d(dual, "cv3", {"k": 3}, (in_v0,)))
  assert "global_load_dword" in printer.emit(rdna_expand_linear(dual, "lin", {"bias": True}, (in_v0,)))
  assert "v_max_f32" in printer.emit(rdna_expand_relu(dual, "rl", {}, (in_v0,)))
  assert "v_add_f32_dpp" in printer.emit(expand_layernorm(dual, "ln", {}, (in_v0,)))
  assert "v_exp_f32" in printer.emit(rdna_expand_gelu(dual, "gl", {}, (in_v0,)))
  assert "<SWITCHEROO_FAILED_TO_TRANS>" in printer.emit(rdna_expand_generic_norm(dual, "gn", {}, (in_v0,)))

  # Full SASS backend compile check with headerflags and EXIT;
  sass_asm = NvidiaSassBackend().compile(
    LogicalGraph(
      nodes={
        "x": LogicalNode("x", "Input"),
        "r": LogicalNode("r", "ReLU"),
        "out": LogicalNode("out", "Output"),
      },
      edges=[LogicalEdge("x", "r"), LogicalEdge("r", "out")],
    )
  )
  assert '.headerflags @"' in sass_asm
  assert "EF_CUDA_SM80" in sass_asm
  assert "EXIT;" in sass_asm
  sass_roundtrip = NvidiaSassLifter().lift(NvidiaSassParser(sass_asm).parse().statements)
  assert {"x", "r", "output"} == set(sass_roundtrip.nodes.keys())

  # Exercise `to_python` escape-hatch comment filtering, base synthesizer hooks, and duplicate block source lifting
  import libcst as cst
  from typing_extensions import override

  from ml_switcheroo.core.compiler.backends.nvidia_sass import macros as sass_macros_mod
  from ml_switcheroo.core.compiler.backends.rdna.synthesizer import RdnaSynthesizer
  from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import NvidiaSassComment, NvidiaSassNode
  from ml_switcheroo.core.compiler.frontends.nvidia_sass.lifter import SassFrontend
  from ml_switcheroo.core.compiler.frontends.rdna.lifter import RdnaFrontend
  from ml_switcheroo.core.compiler.isa.cst import IsaInstruction, IsaNode, canonicalize_isa_node
  from ml_switcheroo.core.compiler.isa.synthesizer import IsaSynthesizer
  from ml_switcheroo.exceptions import BackendEmissionError

  rdna_synth = RdnaSynthesizer()
  assert super(RdnaSynthesizer, rdna_synth)._handle_custom_opcode("v_add_f32", "n1", {}) is None
  py_mod = NvidiaSassSynthesizer().to_python(
    [
      NvidiaSassComment(text="<SWITCHEROO_FAILED_TO_TRANS>"),
      NvidiaSassComment(text="user note"),
      NvidiaSassInstruction(opcode="NOP"),
    ]
  )
  assert "user note" in py_mod.code
  assert "<SWITCHEROO_FAILED_TO_TRANS>" not in py_mod.code

  from typing import TypeGuard

  class _RejectingSynth(NvidiaSassSynthesizer):
    """Subclass exercising BaseIsaSynthesizer guard branches."""

    @override
    def _is_target_node(self, node: IsaNode) -> TypeGuard[NvidiaSassNode]:
      """Return False to exercise `_append_node` `BackendEmissionError`.

      Args:
          node: Candidate ISA node.

      Returns:
          Always `False`.
      """
      _ = node
      return False

  sass_alloc = GenericRegisterAllocator(16, lambda idx: NvidiaSassRegister(name=f"R{idx}"))

  class _NullSemSynth(IsaSynthesizer[NvidiaSassNode, NvidiaSassRegister]):
    """Concrete `IsaSynthesizer` forwarding `semantics=None` via `super().__init__`."""

    def __init__(self) -> None:
      """Invoke `IsaSynthesizer` constructor with `semantics=None`."""
      super().__init__(
        semantics=None,
        allocator=sass_alloc,
        macros_yaml_path="",
        macros_json_path="",
        macro_module=sass_macros_mod,
      )

    @override
    def _convert_instruction_to_py(self, inst: IsaInstruction) -> cst.SimpleStatementLine:
      """Stub conversion never reached because constructor raises `BackendEmissionError`.

      Args:
          inst: Instruction node.

      Returns:
          No-op `pass` statement.
      """
      _ = inst
      return cst.SimpleStatementLine(body=[cst.Pass()])

  with pytest.raises(BackendEmissionError):
    _NullSemSynth()
  with pytest.raises(BackendEmissionError):
    _RejectingSynth()._append_node([], NvidiaSassComment(text="x"))

  dup_src_asm = (
    "; Input x -> v0\n; Input y -> v1\n; BEGIN Add (a1)\nv_add_f32 v2, v0, v1\nv_mul_f32 v3, v0, v2\n; END Add (a1)\n"
  )
  lifted_dup = RdnaFrontend(dup_src_asm).parse_to_graph()
  assert "a1" in lifted_dup.nodes
  assert RdnaFrontend(dup_src_asm).lift_to_proven_graph().is_ok()
  assert RdnaFrontend("/* unclosed").lift_to_proven_graph().is_err()
  assert SassFrontend(sass_asm).lift_to_proven_graph().is_ok()
  assert SassFrontend("/* unclosed").lift_to_proven_graph().is_err()
  assert canonicalize_isa_node(NvidiaSassInstruction(opcode="mov"), upper_case_opcode=True).opcode == "MOV"

  from unittest.mock import patch

  from ml_switcheroo_ir import Err, NonEmpty, SchemaValidationBatchError
  from ml_switcheroo_ir.validation.core import ValidationError, ValidationLevel

  schema_err = Err(
    SchemaValidationBatchError(
      diagnostics=NonEmpty(head=ValidationError(node_id="a", attribute="op", message="bad", level=ValidationLevel.ERROR))
    )
  )
  with patch("ml_switcheroo.core.compiler.frontends.rdna.lifter.lift_schema_valid", return_value=schema_err):
    assert RdnaFrontend("v_nop").lift_to_proven_graph().is_err()
  with patch("ml_switcheroo.core.compiler.frontends.nvidia_sass.lifter.lift_schema_valid", return_value=schema_err):
    assert SassFrontend("NOP;").lift_to_proven_graph().is_err()
