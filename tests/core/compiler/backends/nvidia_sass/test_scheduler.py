"""Unit tests for the `SB0..SB5` Scoreboard Scheduler, Stall Solver, and Hazard Verifier."""

from __future__ import annotations

from ml_switcheroo_ir import Err, Ok

from ml_switcheroo.core.compiler.backends.nvidia_sass.scheduler import (
  _expand_reg_footprint,
  schedule_sass_nodes,
  verify_schedule_hazard_free,
)
from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassComment,
  NvidiaSassControlCode,
  NvidiaSassImmediate,
  NvidiaSassInstruction,
  NvidiaSassLabel,
  NvidiaSassLabelRef,
  NvidiaSassMemory,
  NvidiaSassNode,
  NvidiaSassPredicate,
  NvidiaSassRegister,
)
from ml_switcheroo.core.compiler.isa.cst import IsaImmediate


def test_scheduler_footprints_reuse_loops_and_barrier_drains() -> None:
  """Verify register footprint expansion, `.reuse` hints, loop back-edges, and `BAR.SYNC` drains."""
  assert _expand_reg_footprint("RZ", "", "FADD") == ()
  assert _expand_reg_footprint("SR_TID.X", "", "S2R") == ()
  assert _expand_reg_footprint("R4", ".64", "LDG.E") == ("R4", "R5")
  assert _expand_reg_footprint("R8", "", "LDG.E.128") == ("R8", "R9", "R10", "R11")
  assert _expand_reg_footprint("UR4", "", "ULDC.64") == ("UR4", "UR5")
  assert _expand_reg_footprint("P0", "", "ISETP") == ("P0",)

  p0_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  p0_dst = NvidiaSassPredicate(name="P0", is_guard=False)
  r4_64 = NvidiaSassRegister(name="R4", mode_suffix=".64")
  ur2 = NvidiaSassRegister(name="UR2")

  program: list[NvidiaSassNode] = [
    NvidiaSassComment(text="Kernel with branches, loops, >6 variable-latency ops, and reuse"),
    # No variable-latency branch first
    NvidiaSassLabel(name="L_ENTRY"),
    NvidiaSassInstruction(
      opcode="LDG.E.64",
      operands=[NvidiaSassRegister(name="R8"), NvidiaSassMemory(base=r4_64, index_reg=ur2)],
    ),
    NvidiaSassInstruction(
      opcode="LDG.E",
      operands=[NvidiaSassRegister(name="R10"), NvidiaSassMemory(base=r4_64, offset=8)],
    ),
    NvidiaSassInstruction(
      opcode="LDG.E",
      operands=[NvidiaSassRegister(name="R11"), NvidiaSassMemory(base=r4_64, offset=12)],
    ),
    NvidiaSassInstruction(
      opcode="LDG.E",
      operands=[NvidiaSassRegister(name="R12"), NvidiaSassMemory(base=r4_64, offset=16)],
    ),
    NvidiaSassInstruction(
      opcode="LDG.E",
      operands=[NvidiaSassRegister(name="R13"), NvidiaSassMemory(base=r4_64, offset=20)],
    ),
    NvidiaSassInstruction(
      opcode="LDG.E",
      operands=[NvidiaSassRegister(name="R14"), NvidiaSassMemory(base=r4_64, offset=24)],
    ),
    NvidiaSassInstruction(
      opcode="LDG.E",
      operands=[NvidiaSassRegister(name="R15"), NvidiaSassMemory(base=r4_64, offset=28)],
    ),
    # Consecutive same-slot reads of R10 (pre-marked reuse=True) and R11 trigger `.reuse`
    NvidiaSassInstruction(
      opcode="FADD",
      operands=[
        NvidiaSassRegister(name="R16"),
        NvidiaSassRegister(name="R10", reuse=True),
        NvidiaSassRegister(name="R11"),
      ],
    ),
    NvidiaSassInstruction(
      opcode="FMUL",
      operands=[NvidiaSassRegister(name="R17"), NvidiaSassRegister(name="R10"), NvidiaSassRegister(name="R11")],
    ),
    # 5-op carry IADD3 + LabelRef predicate + exotic IsaImmediate operand
    NvidiaSassInstruction(
      opcode="IADD3",
      operands=[
        NvidiaSassRegister(name="R18"),
        NvidiaSassLabelRef(name="P1"),
        NvidiaSassRegister(name="R16"),
        NvidiaSassImmediate(value=4),
        NvidiaSassRegister(name="RZ"),
      ],
    ),
    NvidiaSassInstruction(
      opcode="ISETP.LT.AND",
      operands=[
        p0_dst,
        NvidiaSassLabelRef(name="PT"),
        NvidiaSassRegister(name="R18"),
        IsaImmediate(value=32),
        NvidiaSassLabelRef(name="PT"),
      ],
    ),
    NvidiaSassInstruction(opcode="BRA", operands=[NvidiaSassLabelRef(name="L_ENTRY")], predicate=p0_guard),
    NvidiaSassInstruction(opcode="BAR.SYNC", operands=[NvidiaSassImmediate(value=0, is_hex=True)]),
    NvidiaSassInstruction(opcode="BRA", operands=[NvidiaSassLabelRef(name="L_EXIT")]),
    NvidiaSassLabel(name="L_UNREACHABLE_RET"),
    NvidiaSassInstruction(opcode="RET", operands=[]),
    NvidiaSassLabel(name="L_EXIT"),
    NvidiaSassInstruction(opcode="STG.E.SYS", operands=[NvidiaSassMemory(base=r4_64), NvidiaSassRegister(name="R17")]),
    NvidiaSassInstruction(opcode="EXIT", operands=[]),
  ]

  # Schedule with unknown sm_arch fallback and reuse enabled
  scheduled = schedule_sass_nodes(program, sm_arch="sm_unknown", apply_reuse=True)
  assert isinstance(verify_schedule_hazard_free(scheduled, sm_arch="sm_80"), Ok)

  # Check that FADD picked up `.reuse` on R10 and R11 (retaining them in operand collector for FMUL)
  fadd_inst = next(n for n in scheduled if isinstance(n, NvidiaSassInstruction) and n.opcode == "FADD")
  assert isinstance(fadd_inst.operands[1], NvidiaSassRegister)
  assert fadd_inst.operands[1].reuse is True
  assert isinstance(fadd_inst.operands[2], NvidiaSassRegister)
  assert fadd_inst.operands[2].reuse is True

  # Pure ALU program (no variable-latency ops -> empty barrier universe) with apply_reuse=False and BRA without label
  pure_alu: list[NvidiaSassNode] = [
    NvidiaSassInstruction(
      opcode="FADD",
      operands=[NvidiaSassRegister(name="R8"), NvidiaSassRegister(name="R4"), NvidiaSassRegister(name="R6")],
    ),
    NvidiaSassInstruction(opcode="BRA", operands=[NvidiaSassImmediate(value=16, is_hex=True)]),
    NvidiaSassInstruction(opcode="CUSTOM_UNKNOWN", operands=[NvidiaSassRegister(name="R9")]),
  ]
  sched_alu = schedule_sass_nodes(pure_alu, sm_arch="sm_80", apply_reuse=False)
  assert isinstance(verify_schedule_hazard_free(sched_alu, sm_arch="sm_80"), Ok)


def test_verify_schedule_hazard_free_detects_all_hazard_classes() -> None:
  """Verify `verify_schedule_hazard_free` returns `Err(IsaBinaryCodecFault)` on every hazard class."""
  r4_64 = NvidiaSassRegister(name="R4", mode_suffix=".64")

  # 1. Invalid SM architecture
  assert isinstance(verify_schedule_hazard_free([], sm_arch="sm_42"), Err)

  # 2. Missing control_code
  unsched = [NvidiaSassInstruction(opcode="EXIT", operands=[])]
  assert isinstance(verify_schedule_hazard_free(unsched, sm_arch="sm_80"), Err)

  # 3. Missing write_barrier on variable-latency LDG.E
  no_wbar = [
    NvidiaSassInstruction(
      opcode="LDG.E",
      operands=[NvidiaSassRegister(name="R8"), NvidiaSassMemory(base=r4_64)],
      control_code=NvidiaSassControlCode(stall_count=1, write_barrier=None),
    )
  ]
  assert isinstance(verify_schedule_hazard_free(no_wbar, sm_arch="sm_80"), Err)

  # 4. Missing read_barrier on variable-latency STG.E
  no_rbar = [
    NvidiaSassInstruction(
      opcode="STG.E",
      operands=[NvidiaSassMemory(base=r4_64), NvidiaSassRegister(name="R8")],
      control_code=NvidiaSassControlCode(stall_count=1, read_barrier=None),
    )
  ]
  assert isinstance(verify_schedule_hazard_free(no_rbar, sm_arch="sm_80"), Err)

  # 5. Unawaited scoreboard barrier SB0 RAW hazard (LDG.E writes R8 on W0, FADD reads R8 without B0)
  sb_hazard = [
    NvidiaSassInstruction(
      opcode="LDG.E",
      operands=[NvidiaSassRegister(name="R8"), NvidiaSassMemory(base=r4_64)],
      control_code=NvidiaSassControlCode(stall_count=1, write_barrier=0),
    ),
    NvidiaSassInstruction(
      opcode="FADD",
      operands=[NvidiaSassRegister(name="R9"), NvidiaSassRegister(name="R8"), NvidiaSassRegister(name="RZ")],
      control_code=NvidiaSassControlCode(stall_count=1, wait_barrier_mask=0),
    ),
  ]
  assert isinstance(verify_schedule_hazard_free(sb_hazard, sm_arch="sm_80"), Err)

  # 6. Fixed-pipe RAW stall hazard (FADD has 4-cycle latency, consumer stalls only 1 cycle)
  stall_hazard = [
    NvidiaSassInstruction(
      opcode="FADD",
      operands=[NvidiaSassRegister(name="R8"), NvidiaSassRegister(name="R4"), NvidiaSassRegister(name="R6")],
      control_code=NvidiaSassControlCode(stall_count=1),
    ),
    NvidiaSassInstruction(
      opcode="FMUL",
      operands=[NvidiaSassRegister(name="R9"), NvidiaSassRegister(name="R8"), NvidiaSassRegister(name="R6")],
      control_code=NvidiaSassControlCode(stall_count=1),
    ),
  ]
  assert isinstance(verify_schedule_hazard_free(stall_hazard, sm_arch="sm_80"), Err)
