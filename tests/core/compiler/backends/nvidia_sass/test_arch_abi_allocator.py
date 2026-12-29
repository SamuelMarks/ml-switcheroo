"""Unit tests for SASS SM profiles, Constant Bank 0 ABI, Multi-Bank Allocator, and Backend validation."""

from __future__ import annotations

import pytest
from ml_switcheroo_ir import Err, LogicalEdge, LogicalGraph, LogicalNode, Ok
from typing_extensions import override

from ml_switcheroo.core.compiler.backend import coerce_to_acyclic_proven
from ml_switcheroo.core.compiler.backends.nvidia_sass.abi import (
  SassKernelParamSpec,
  emit_input_param_marshal,
  emit_output_store_epilogue,
  emit_simt_prologue,
  plan_kernel_abi,
  sanitize_kernel_symbol,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass.allocator import (
  SassMultiBankAllocator,
  allocate_64bit_gpr_pair,
  as_addr64_reg,
  emit_64bit_base_plus_offset,
  emit_64bit_ptr_advance,
  emit_64bit_ptr_init,
  resolve_64bit_base_pair,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass.arch_profiles import (
  SM_ARCH_PROFILES,
  build_canonical_ghost_isa_refs,
  get_sm_arch_profile,
  verify_canonical_sass_instruction,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass.backend import NvidiaSassBackend
from ml_switcheroo.core.compiler.backends.nvidia_sass.gemm import expand_linear
from ml_switcheroo.core.compiler.backends.nvidia_sass.synthesizer import NvidiaSassSynthesizer
from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassComment,
  NvidiaSassInstruction,
  NvidiaSassMemory,
  NvidiaSassRegister,
)
from ml_switcheroo.core.compiler.isa.allocator import GenericRegisterAllocator, RegisterAllocatorProtocol


class _MinimalLegacyAllocator(RegisterAllocatorProtocol[NvidiaSassRegister]):
  """Minimal non-aligned `RegisterAllocatorProtocol` stub testing legacy fallback branches."""

  def __init__(self) -> None:
    """Initialize sequential counter."""
    self._idx = 1

  @override
  def get_register(self, var_name: str) -> NvidiaSassRegister:
    """Allocate sequential GPR for `var_name`.

    Args:
        var_name: Logical variable name.

    Returns:
        Allocated `NvidiaSassRegister`.
    """
    _ = var_name
    reg = NvidiaSassRegister(name=f"R{self._idx}")
    self._idx += 1
    return reg

  @override
  def allocate_temp(self) -> NvidiaSassRegister:
    """Allocate sequential temporary GPR.

    Returns:
        Temporary `NvidiaSassRegister`.
    """
    reg = NvidiaSassRegister(name=f"R{self._idx}")
    self._idx += 1
    return reg

  def reset(self) -> None:
    """Reset sequential counter."""
    self._idx = 1

  def build_liveness(self, graph: LogicalGraph) -> None:
    """No-op liveness hook.

    Args:
        graph: Input logical graph.
    """
    _ = graph

  def record_usage(self, var_name: str) -> None:
    """No-op usage hook.

    Args:
        var_name: Used variable name.
    """
    _ = var_name


def test_generic_and_sass_multi_bank_allocator_edges() -> None:
  """Verify `GenericRegisterAllocator` aligned blocks and `SassMultiBankAllocator` across all 6 banks."""
  alloc = GenericRegisterAllocator(8, lambda idx: NvidiaSassRegister(name=f"R{idx}"), reserved_ids=frozenset({0}))
  assert alloc.peak_allocated_count == 0

  with pytest.raises(ValueError, match="must be positive"):
    alloc.get_aligned_block("bad", width=0)

  # R1 is odd, so width=2 skips R1 and picks (R2, R3); repeat lookup returns cached block
  pair = alloc.get_aligned_block("ptr_a", width=2)
  assert (pair[0].name, pair[1].name) == ("R2", "R3")
  assert alloc.get_aligned_block("ptr_a", width=2) == pair

  # Pre-populate one member in _free_pool before freeing block to hit duplicate-guard branch
  alloc._free_pool.append(2)
  alloc.free_register("ptr_a")

  # Exhaust aligned pairs to hit aligned overflow ValueError
  _ = alloc.get_aligned_block("p1", width=4)
  with pytest.raises(ValueError, match="No 4-aligned block"):
    alloc.get_aligned_block("p2", width=4)

  # Non-aligned legacy protocol fallback in `allocate_64bit_gpr_pair`
  legacy = _MinimalLegacyAllocator()
  named_lo, named_hi = allocate_64bit_gpr_pair(legacy, "buf")
  assert (named_lo.name, named_hi.name) == ("R1", "R2")
  tmp_lo, tmp_hi = allocate_64bit_gpr_pair(legacy)
  assert (tmp_lo.name, tmp_hi.name) == ("R3", "R4")

  # Helper functions for 64-bit addressing modes across even, odd, and non-GPR names
  assert as_addr64_reg(NvidiaSassRegister(name="R4")).to_text() == "R4.64"
  assert as_addr64_reg(NvidiaSassRegister(name="R5")).to_text() == "R5"
  assert as_addr64_reg(NvidiaSassRegister(name="UR4")).to_text() == "UR4"

  assert [r.name for r in resolve_64bit_base_pair(NvidiaSassRegister(name="R4"))] == ["R4", "R5"]
  assert [r.name for r in resolve_64bit_base_pair(NvidiaSassRegister(name="R5"))] == ["R5", "RZ"]
  assert [r.name for r in resolve_64bit_base_pair(NvidiaSassRegister(name="UR4"))] == ["UR4", "RZ"]

  assert (
    len(emit_64bit_ptr_init(NvidiaSassRegister(name="R8"), NvidiaSassRegister(name="R9"), NvidiaSassRegister(name="R4")))
    == 2
  )
  assert len(emit_64bit_ptr_advance(NvidiaSassRegister(name="R8"), NvidiaSassRegister(name="R9"), 16)) == 2
  ea_nodes = emit_64bit_base_plus_offset(
    NvidiaSassRegister(name="R8"),
    NvidiaSassRegister(name="R9"),
    NvidiaSassRegister(name="R4"),
    NvidiaSassRegister(name="R10"),
  )
  assert [n.opcode for n in ea_nodes if isinstance(n, NvidiaSassInstruction)] == ["IADD3", "IADD3.X"]

  # Full `SassMultiBankAllocator` exercise
  banks = SassMultiBankAllocator()
  g = LogicalGraph(
    nodes={"x": LogicalNode("x", "Input"), "y": LogicalNode("y", "ReLU")},
    edges=[LogicalEdge("x", "y")],
  )
  banks.build_liveness(g)
  r_x = banks.get_register("x")
  assert r_x.name.startswith("R")
  banks.record_usage("x")
  with banks.temp_scope():
    t_s = banks.allocate_temp()
    t_pair = banks.allocate_aligned_temp(width=2)
    b_pair = banks.get_aligned_block("blk", width=2)
    u_pair = banks.get_uniform_pair("u_param")
    _ = banks.barrier.get_register("bar0")
    assert t_s.name.startswith("R")
    assert len(t_pair) == 2
    assert len(b_pair) == 2
    assert (u_pair[0].name, u_pair[1].name) == ("UR4", "UR5")
  assert banks.used_gpr_count >= 10
  assert banks.used_barrier_count == 1
  banks.reset()
  assert banks.used_barrier_count == 0


def test_abi_planning_marshaling_and_multi_sm_prologues() -> None:
  """Verify `sanitize_kernel_symbol`, `plan_kernel_abi`, `emit_simt_prologue`, and param marshaling."""
  assert sanitize_kernel_symbol("   ") == "switcheroo_sass_kernel"
  assert sanitize_kernel_symbol("9model-v1") == "switcheroo_9model_v1"
  assert sanitize_kernel_symbol("valid_kernel") == "valid_kernel"

  # Multi-output + duplicate source + empty Output + empty Input name
  nodes = [
    LogicalNode("in0", "Input", attributes={"name": ""}),
    LogicalNode("op0", "ReLU"),
    LogicalNode("op1", "Abs"),
    LogicalNode("out_empty", "Output"),
    LogicalNode("out0", "Output"),
    LogicalNode("out0_dup", "Output"),
    LogicalNode("out1", "Output"),
  ]
  in_map = {"op0": ["in0"], "op1": ["op0"], "out0": ["op0"], "out0_dup": ["op0"], "out1": ["op1"]}
  plan90 = plan_kernel_abi("", nodes, in_map, SM_ARCH_PROFILES["sm_90"])
  assert plan90.kernel_name == "switcheroo_sass_kernel"
  assert plan90.input_params["in0"].cbank_offset == 0x210
  assert len(plan90.output_params) == 2

  # Graph with only Input (no Output and no compute ops)
  plan_in_only = plan_kernel_abi("k_in", [LogicalNode("x", "Input")], {}, SM_ARCH_PROFILES["sm_100"])
  assert plan_in_only.output_params == {}
  assert plan_in_only.input_params["x"].cbank_offset == 0x380

  pro90 = emit_simt_prologue(plan90)
  assert any(isinstance(n, NvidiaSassInstruction) and n.opcode == "S2UR" for n in pro90)

  banks = SassMultiBankAllocator()
  p_spec: SassKernelParamSpec = plan90.input_params["in0"]
  val_reg, val_nodes = emit_input_param_marshal(p_spec, banks, load_scalar_value=True)
  assert val_reg.name.startswith("R")
  assert any(isinstance(n, NvidiaSassInstruction) and n.opcode == "LDG.E" for n in val_nodes)

  ptr_reg, ptr_nodes = emit_input_param_marshal(p_spec, banks, load_scalar_value=False)
  assert ptr_reg.name.startswith("R")
  assert any(isinstance(n, NvidiaSassInstruction) and n.opcode == "IMAD.WIDE" for n in ptr_nodes)

  ep_with_ret = emit_output_store_epilogue(plan90.output_params["op0"], val_reg, emit_return_comment=True)
  assert any(isinstance(n, NvidiaSassComment) and n.text.startswith("Return:") for n in ep_with_ret)


def test_arch_profiles_and_verify_canonical_sass_instruction_branches() -> None:
  """Verify `get_sm_arch_profile`, `build_canonical_ghost_isa_refs`, and all `verify_canonical_sass_instruction` errors."""
  assert isinstance(get_sm_arch_profile("sm_90a"), Ok)
  assert isinstance(get_sm_arch_profile("sm_999"), Err)
  assert SM_ARCH_PROFILES["sm_80"].elf_e_flags > 0

  ghost_refs = build_canonical_ghost_isa_refs()
  assert "HMMA.16816.F32" in ghost_refs
  assert "UTCMMA" in ghost_refs

  # Valid instruction with control_codes and modifiers (.X4 / .reuse / cbank / label)
  ok_res = verify_canonical_sass_instruction(
    "LDTM.32DP32BIT.X4",
    ["R8", "[TMEM0]"],
    sm_arch="sm_100",
    control_codes={"stall_count": 4, "write_barrier": 0},
  )
  assert isinstance(ok_res, Ok)

  ok_fadd = verify_canonical_sass_instruction("FADD", ["R8", "R4.reuse", "c[0x0][0x160]"], sm_arch="sm_80")
  assert isinstance(ok_fadd, Ok)

  # Error branches: bad arch, unknown mnemonic, wrong SM arch, bad arity, illegal modifier, upstream modifier conflict,
  # dest directionality (writing to RZ/imm), >1 cbank on non-dest op, odd [R3.64], out-of-range reg, bad control code
  assert isinstance(verify_canonical_sass_instruction("FADD", ["R8", "R4", "R6"], sm_arch="sm_12"), Err)
  assert isinstance(verify_canonical_sass_instruction("FABS", ["R8", "R4"], sm_arch="sm_80"), Err)
  assert isinstance(
    verify_canonical_sass_instruction("WGMMA.MMA_ASYNC", ["R8", "UR4", "UR6", "PT"], sm_arch="sm_80"), Err
  )
  assert isinstance(verify_canonical_sass_instruction("FADD", ["R8", "R4"], sm_arch="sm_80"), Err)
  assert isinstance(verify_canonical_sass_instruction("FADD.BOGUS", ["R8", "R4", "R6"], sm_arch="sm_80"), Err)
  assert isinstance(verify_canonical_sass_instruction("FADD.RN.RZ", ["R8", "R4", "R6"], sm_arch="sm_80"), Err)
  assert isinstance(verify_canonical_sass_instruction("LDG.E.64.128", ["R8", "[R4.64]"], sm_arch="sm_80"), Err)
  assert isinstance(verify_canonical_sass_instruction("FADD", ["0x10", "R4", "R6"], sm_arch="sm_80"), Err)
  assert isinstance(verify_canonical_sass_instruction("STG.E", ["c[0x0][0x160]", "c[0x0][0x168]"], sm_arch="sm_80"), Err)
  assert isinstance(verify_canonical_sass_instruction("LDG.E", ["R8", "[R3.64]"], sm_arch="sm_80"), Err)
  assert isinstance(verify_canonical_sass_instruction("LDG.E", ["R999.64", "[R4.64]"], sm_arch="sm_80"), Err)
  assert isinstance(verify_canonical_sass_instruction("FADD", ["R999", "R4", "R6"], sm_arch="sm_80"), Err)
  assert isinstance(
    verify_canonical_sass_instruction("FADD", ["R8", "R4", "R6"], sm_arch="sm_80", control_codes={"stall_count": 99}),
    Err,
  )


def test_backend_synthesizer_and_gemm_remaining_branches(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `NvidiaSassBackend`, `NvidiaSassSynthesizer`, and `gemm.py` edge branches.

  Args:
      monkeypatch: Pytest monkeypatch fixture.
  """
  # Unknown target_arch fallback in _resolve_profile + Err in compile_cubin
  bad_arch_backend = NvidiaSassBackend(target_arch="sm_777")
  g_empty = LogicalGraph(name="empty")
  assert bad_arch_backend.compile_proven(coerce_to_acyclic_proven(g_empty)).strip() == ""

  g_lazy = LogicalGraph(
    name="lazy_net",
    nodes={
      "x": LogicalNode("x", "Input"),
      "fc": LogicalNode(
        "fc",
        "LazyLinear",
        attributes={"in_features": 16, "out_features": 8, "num_elements": 16},
      ),
    },
    edges=[LogicalEdge("x", "fc")],
  )
  pg_lazy = coerce_to_acyclic_proven(g_lazy)
  assert "[on-device shape]" in bad_arch_backend.compile_proven(pg_lazy)
  assert isinstance(bad_arch_backend.compile_cubin(pg_lazy), Err)

  # Graph whose body ends in `asm.EXIT` and has no `// Return:` comment
  g_exit = LogicalGraph(
    name="raw_exit",
    nodes={
      "i0": LogicalNode("i0", "asm.MOV", attributes={"arg_0": "R8", "arg_1": "0x1"}),
      "i1": LogicalNode("i1", "asm.EXIT", attributes={}),
    },
    edges=[LogicalEdge("i0", "i1")],
  )
  b80 = NvidiaSassBackend(target_arch="sm_80")
  b80.configure_emission(emit_trivia_comments=False)
  txt_exit = b80.compile_proven(coerce_to_acyclic_proven(g_exit))
  assert "EXIT;" in txt_exit

  # compile_cubin with explicit shared_mem_bytes and BAR.SYNC
  g_tc = LogicalGraph(
    name="tc80",
    nodes={
      "x": LogicalNode("x", "Input"),
      "fc": LogicalNode("fc", "Linear", attributes={"in_features": 32, "tensor_core": "hmma"}),
      "out": LogicalNode("out", "Output"),
    },
    edges=[LogicalEdge("x", "fc"), LogicalEdge("fc", "out")],
  )
  cubin_ok = NvidiaSassBackend(target_arch="sm_80").compile_cubin(
    coerce_to_acyclic_proven(g_tc),
    shared_mem_bytes=8192,
  )
  assert isinstance(cubin_ok, Ok)

  # Unmapped-only graph (no inputs, no body instructions -> tests comment-only pipeline branches)
  g_unmapped = LogicalGraph(name="unmapped_only", nodes={"u": LogicalNode("u", "UnknownUnmappedOp")})
  assert "EXIT;" in b80.compile_proven(coerce_to_acyclic_proven(g_unmapped))
  g_only_exit = LogicalGraph(name="only_exit", nodes={"e": LogicalNode("e", "asm.EXIT")})
  assert "EXIT;" in b80.compile_proven(coerce_to_acyclic_proven(g_only_exit))
  assert b80._extract_io_reg_names([NvidiaSassComment(text="Input  -> "), NvidiaSassComment(text="Return:   ")]) == (
    {},
    None,
  )

  # compile_cubin propagates scoreboard hazard Err & verification Err when _assemble_kernel_pipeline is patched
  b_haz = NvidiaSassBackend(target_arch="sm_80")
  orig_assemble = b_haz._assemble_kernel_pipeline
  plan_h, nodes_h, gprs_h = orig_assemble(coerce_to_acyclic_proven(g_tc))
  unsched = [n.model_copy(update={"control_code": None}) if isinstance(n, NvidiaSassInstruction) else n for n in nodes_h]
  monkeypatch.setattr(b_haz, "_assemble_kernel_pipeline", lambda _p: (plan_h, unsched, gprs_h))
  assert isinstance(b_haz.compile_cubin(coerce_to_acyclic_proven(g_tc)), Err)

  b_bad = NvidiaSassBackend(target_arch="sm_80")
  bad_nodes = [
    NvidiaSassInstruction(
      opcode="LDG.E",
      operands=[NvidiaSassRegister(name="R8"), NvidiaSassMemory(base=NvidiaSassRegister(name="R3", mode_suffix=".64"))],
    )
  ]
  monkeypatch.setattr(b_bad, "_assemble_kernel_pipeline", lambda _p: (plan_h, bad_nodes, gprs_h))
  assert isinstance(b_bad.compile_cubin(coerce_to_acyclic_proven(g_tc)), Err)

  # validate_instruction across canonical Ok, canonical Err fallback, and operands=None
  assert b80.validate_instruction("FMNMX", "sm_80", ["R8", "R4", "RZ", "!PT"]) is not None
  assert b80.validate_instruction("FADD", "sm_80", ["R8", "R4"]) is not None
  assert b80.validate_instruction("FADD", "sm_80") is not None

  # Direct gemm Tensor Core explicit modes ("wgmma", "utcmma", "hmma")
  s_alloc = GenericRegisterAllocator(64, lambda i: NvidiaSassRegister(name=f"R{i}"), reserved_ids=frozenset(range(8)))
  with s_alloc.temp_scope():
    assert any("WGMMA" in n.to_text() for n in expand_linear(s_alloc, "l1", {"tensor_core": "wgmma"}))
  with s_alloc.temp_scope():
    assert any("UTCMMA" in n.to_text() for n in expand_linear(s_alloc, "l2", {"tensor_core": "utcmma"}))

  # Synthesizer orphan restoration & pseudo-ALU legalization & store/dot-opcode `to_python`
  synth = NvidiaSassSynthesizer()
  r4 = NvidiaSassRegister(name="R4")
  r6 = NvidiaSassRegister(name="R6")
  assert synth._try_restore_orphan_operands("FADD", {}) is None
  assert synth._try_restore_orphan_operands("FADD", {"arg_0": "@@@invalid@@@"}) is None
  assert synth._try_restore_orphan_operands("FABS", {"arg_0": "R8", "arg_1": "R4"}) is None
  restored = synth._try_restore_orphan_operands("FADD", {"arg_0": "R8", "arg_1": "R4", "arg_2": "R6"})
  assert restored is not None
  assert len(restored) == 1
  assert synth._handle_custom_opcode("FADD", "n_orp", {"arg_0": "R8", "arg_1": "R4", "arg_2": "R6"}, ()) is not None
  assert synth._handle_custom_opcode("FABS", "n_p_orp", {"arg_0": "R8", "arg_1": "R4"}, ()) is not None
  assert synth._handle_custom_opcode("BAD OP", "n_sp", {}, (r4,)) is None

  for pseudo, ins in (
    ("FABS", (r4,)),
    ("FNEG", (r4,)),
    ("FSUB", (r4, r6)),
    ("FMAX", (r4, r6)),
    ("FMIN", (r4,)),
    ("FADD", (r4,)),
    ("FMUL", (r4,)),
  ):
    legal = synth._legalize_pseudo_or_short_alu(pseudo, f"id_{pseudo}", ins)
    assert legal is not None
    assert len(legal) == 1
  assert synth._legalize_pseudo_or_short_alu("FADD", "id_full", (r4, r6)) is None

  # `to_python` on dotted store instruction (`STG.E.SYS [R2.64], R8`)
  stg_inst = NvidiaSassInstruction(
    opcode="STG.E.SYS",
    operands=[NvidiaSassMemory(base=as_addr64_reg(NvidiaSassRegister(name="R2"))), NvidiaSassRegister(name="R8")],
  )
  py_mod = synth.to_python([stg_inst])
  assert "nvidia_sass.STG_E_SYS" in py_mod.code
