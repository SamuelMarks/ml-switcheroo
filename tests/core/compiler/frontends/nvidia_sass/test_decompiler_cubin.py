"""Unit tests for raw `nvdisasm` & binary `.cubin` SASS decompilation, `SassFrontend`, adapter, and importer."""

from __future__ import annotations

import pathlib

import pytest
from ml_switcheroo_ir import Err, LogicalEdge, LogicalGraph, LogicalNode, Ok

from ml_switcheroo.core.compiler.backend import coerce_to_acyclic_proven
from ml_switcheroo.core.compiler.backends.nvidia_sass.abi import SassKernelParamSpec
from ml_switcheroo.core.compiler.backends.nvidia_sass.arch_profiles import verify_canonical_sass_instruction
from ml_switcheroo.core.compiler.backends.nvidia_sass.backend import NvidiaSassBackend
from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassComment,
  NvidiaSassInstruction,
  NvidiaSassLabel,
  NvidiaSassLabelRef,
  NvidiaSassMemory,
  NvidiaSassPredicate,
  NvidiaSassRegister,
)
from ml_switcheroo.core.compiler.frontends.nvidia_sass.decompiler import (
  decompile_cubin_bytes,
  decompile_raw_sass_nodes,
  is_hardware_sass_kernel,
)
from ml_switcheroo.core.compiler.frontends.nvidia_sass.lifter import NvidiaSassLifter, SassFrontend
from ml_switcheroo.core.compiler.frontends.nvidia_sass.parser import NvidiaSassParser
from ml_switcheroo.exceptions import MLSwitcherooError
from ml_switcheroo.frameworks.nvidia_sass import NvidiaSassAdapter
from ml_switcheroo.importers.nvidia_sass_reader import NvidiaSassSpecImporter


def test_end_to_end_cubin_and_raw_nvdisasm_decompilation_multi_arch() -> None:
  """Verify `compile_cubin -> SassFrontend / decompile_cubin_bytes -> LogicalGraph` across `sm_80`..`sm_100`."""
  cases: tuple[tuple[str, str, dict[str, str | int], str], ...] = (
    ("sm_80", "Linear", {"in_features": 32, "tensor_core": "hmma"}, "Linear"),
    ("sm_90", "Linear", {"in_features": 32, "tensor_core": "wgmma"}, "Linear"),
    ("sm_100", "Linear", {"in_features": 32, "tensor_core": "utcmma"}, "Linear"),
    ("sm_80", "Linear", {"in_features": 16, "tensor_core": "off"}, "Linear"),
    ("sm_80", "Conv2d", {"kernel_size": 3}, "Conv2d"),
    ("sm_80", "Conv3d", {"kernel_size": 2}, "Conv3d"),
    ("sm_80", "MaxPool2d", {"kernel_size": 2}, "MaxPool2d"),
    ("sm_80", "Mean", {"elements": 32}, "Mean"),
    ("sm_80", "Softmax", {}, "Softmax"),
    ("sm_80", "LayerNorm", {}, "LayerNorm"),
    ("sm_80", "RMSNorm", {}, "RMSNorm"),
    ("sm_80", "ReLU", {}, "ReLU"),
    ("sm_80", "Abs", {}, "Abs"),
    ("sm_80", "Tanh", {}, "Tanh"),
  )

  for arch, op_type, attrs, expected_op in cases:
    g = LogicalGraph(
      name=f"k_{arch}_{op_type}",
      nodes={
        "x": LogicalNode("x", "Input"),
        "op": LogicalNode("op", op_type, attributes=attrs),
        "out": LogicalNode("out", "Output"),
      },
      edges=[LogicalEdge("x", "op"), LogicalEdge("op", "out")],
    )
    cubin_res = NvidiaSassBackend(target_arch=arch).compile_cubin(coerce_to_acyclic_proven(g))
    assert isinstance(cubin_res, Ok)

    # 1. Direct binary bytes via SassFrontend
    fe_bytes = SassFrontend(cubin_res.value)
    lifted_g = fe_bytes.parse_to_graph()
    op_types = {n.op_type for n in lifted_g.nodes.values()}
    assert "Input" in op_types
    assert expected_op in op_types
    assert "Output" in op_types
    assert isinstance(fe_bytes.lift_to_proven_graph(), Ok)

  # 2. Hex-encoded `.cubin` string and latin-1 `\x7fELF...` string via SassFrontend
  sample_cubin = NvidiaSassBackend(target_arch="sm_80").compile_cubin(
    coerce_to_acyclic_proven(
      LogicalGraph(
        name="hex_test",
        nodes={"x": LogicalNode("x", "Input"), "r": LogicalNode("r", "ReLU"), "o": LogicalNode("o", "Output")},
        edges=[LogicalEdge("x", "r"), LogicalEdge("r", "o")],
      )
    )
  )
  assert isinstance(sample_cubin, Ok)
  hex_fe = SassFrontend(sample_cubin.value.hex())
  assert "ReLU" in {n.op_type for n in hex_fe.parse_to_graph().nodes.values()}
  latin_fe = SassFrontend(sample_cubin.value.decode("latin-1"))
  assert "ReLU" in {n.op_type for n in latin_fe.parse_to_graph().nodes.values()}


def test_raw_decompiler_idioms_params_and_frontend_error_branches() -> None:
  """Verify all remaining pointwise/warp idioms, `.nv.info` param seeding, and `SassFrontend` errors."""
  raw_sass = """
  .headerflags @"EF_CUDA_SM80"
  .global raw_idioms
  raw_idioms:
      MOV R1, c[0x0][0x28];
      S2R R0, SR_TID.X;
      S2R R2, SR_CTAID.X;
      IMAD R0, R2, c[0x0][0x0], R0;
      ISETP.GE.AND P0, PT, R0, c[0x0][0x178], PT;
      @P0 EXIT;
      ULDC.64 UR4, c[0x0][0x160];
      ULDC.64 UR4, c[0x0][0x160];
      IMAD.WIDE R4, R0, 0x4, UR4;
      LDG.E R8, [R4.64];
      ULDC.64 UR6, c[0x0][0x168];
      IMAD.WIDE R6, R0, 0x4, UR6;
      LDG.E R9, [R6.64];
      MOV R10, R8;
      MOV RZ, R8;
      FADD R10, R10, RZ;
      FADD R11, RZ, -R10;
      FADD R12, R11, -R9;
      FADD R13, R12, R9;
      FADD R14, R13, 2.5;
      FADD R14, 1.0, 2.0;
      FMUL R15, R14, R9;
      FMNMX R16, R15, R9, !PT;
      FMNMX R17, R16, R9, PT;
      MUFU.EX2 R18, R17;
      MUFU.RCP R19, R18;
      MUFU.RSQ R20, R19;
      FFMA R21, R20, R9, R8;
      IADD3 R22, R21, 1, RZ;
      // Plain warp butterfly Sum with embedded comment and terminated by a label
      SHFL.SYNC.BFLY PT, R23, R22, 0x1, 0x1f;
      // inline comment inside warp window
      FADD R22, R22, R23;
  L_AFTER_SHFL:
      MOV R25, c[0x2][0x10];
      FADD R25, RZ, -|R22|;
      IMAD R25, R8, c[0x0][0x180], R9;
      IMAD.WIDE R25, R22, 0x4, R21;
      LDG.E R25, [R12.64];
      FMUL R26, 2.0, 3.0;
      FMNMX R27, R22, RZ, PT;
      ULDC UR3, c[0x0][0x170];
      ULDC.64 UR2, c[0x0][0x170];
      IMAD.WIDE R2, R0, 0x4, UR2;
      STG.E.SYS [R2.64], R22;
      STG.E.SYS [R2.64], R21;
      STG.E.SYS [R2.64], RZ;
      @P0 BRA 0x20;
      BRA L_NO_TRIP_HMMA;
  L_NO_TRIP_HMMA:
      HMMA.16816.F32 R28, R8, R9, R28;
      @P0 BRA L_NO_TRIP_HMMA;
  L_NO_TRIP_UTCMMA:
      UTCMMA R29, UR4, UR6, PT;
      @P0 BRA L_NO_TRIP_UTCMMA;
      // comment after UTCMMA before non-LDTM instruction
      FADD R28, R28, R22;
  L_NO_TRIP_CONV_OUTER:
  L_NO_TRIP_CONV_INNER:
      FFMA R30, R8, R9, R30;
      @P0 BRA L_NO_TRIP_CONV_INNER;
      @P0 BRA L_NO_TRIP_CONV_OUTER;
  L_NO_TRIP_LIN:
      FFMA R31, R8, R9, R31;
      @P0 BRA L_NO_TRIP_LIN;
  L_NO_TRIP_POOL:
      FMNMX R32, R8, R9, !PT;
      @P0 BRA L_NO_TRIP_POOL;
      EXIT;
  L_UNREACHABLE_LOOP:
      FADD RZ, R8, R9;
      ISETP.LT.AND P0, PT, R9, R8, PT;
      @P0 BRA L_UNREACHABLE_LOOP;
  """
  parsed = NvidiaSassParser(raw_sass).parse()
  # NvidiaSassLifter auto-detects unannotated hardware SASS kernel
  g = NvidiaSassLifter().lift(parsed.statements)
  kinds = {n.op_type for n in g.nodes.values()}
  assert {
    "Input",
    "Neg",
    "Sub",
    "Add",
    "Mul",
    "Maximum",
    "Minimum",
    "Exp2",
    "Reciprocal",
    "Rsqrt",
    "FusedMultiplyAdd",
    "Sum",
    "Output",
  } <= kinds

  # Seeded `.nv.info` params when snippet has no explicit `c[0x0]` input loads + name collision
  seeded_stmts = NvidiaSassParser("FMNMX R8, R4, RZ, !PT;\nSTG.E [R2.64], R8;\n").parse().statements
  seeded_params = (
    SassKernelParamSpec("x", "x", 0, 0x160, 8, is_pointer=True, is_output=False),
    SassKernelParamSpec("x", "x2", 1, 0x168, 8, is_pointer=True, is_output=False),
    SassKernelParamSpec("out", "out", 2, 0x170, 8, is_pointer=True, is_output=True),
    SassKernelParamSpec("n", "n", 3, 0x178, 4, is_pointer=False, is_output=False),
  )
  g_seeded = decompile_raw_sass_nodes(seeded_stmts, params=seeded_params, kernel_name="")
  assert "x" in g_seeded.nodes
  assert "x_168" in g_seeded.nodes

  # CST edge cases: UTCMMA at EOF, 1-operand SHFL at EOF, non-register STG/LDG memory base, is_hardware_sass_kernel
  assert is_hardware_sass_kernel([NvidiaSassComment(text="only comment")]) is False
  eof_utcmma = [
    NvidiaSassLabel(name="L_EOF_UTC"),
    NvidiaSassInstruction(opcode="UTCMMA", operands=[NvidiaSassRegister(name="TMEM0")]),
    NvidiaSassInstruction(
      opcode="BRA",
      operands=[NvidiaSassLabelRef(name="L_EOF_UTC")],
      predicate=NvidiaSassPredicate(name="P0", is_guard=True),
    ),
  ]
  assert "Linear" in {n.op_type for n in decompile_raw_sass_nodes(eof_utcmma).nodes.values()}
  eof_utcmma_empty_ldtm = [*eof_utcmma, NvidiaSassInstruction(opcode="LDTM", operands=[])]
  assert "Linear" in {n.op_type for n in decompile_raw_sass_nodes(eof_utcmma_empty_ldtm).nodes.values()}

  eof_shfl = [
    NvidiaSassInstruction(
      opcode="LDG.E", operands=[NvidiaSassRegister(name="R8"), NvidiaSassMemory(base="c[0x2]", offset=0)]
    ),
    NvidiaSassInstruction(
      opcode="STG.E", operands=[NvidiaSassMemory(base="c[0x2]", offset=0), NvidiaSassRegister(name="RZ")]
    ),
    NvidiaSassInstruction(opcode="SHFL.SYNC.BFLY", operands=[NvidiaSassPredicate(name="PT")]),
  ]
  assert "Sum" in {n.op_type for n in decompile_raw_sass_nodes(eof_shfl).nodes.values()}

  # Error paths on corrupt `.cubin` bytes, non-ELF hex prefix, UTF-8 bytes SASS, and syntax error
  assert isinstance(decompile_cubin_bytes(b"\x7fELFcorrupt"), Err)
  fe_bad_cubin = SassFrontend(b"\x7fELFcorrupt")
  with pytest.raises(MLSwitcherooError):
    fe_bad_cubin.parse_to_graph()
  assert isinstance(fe_bad_cubin.lift_to_proven_graph(), Err)

  # Invalid hex after 7f454c46 falls back to text parser -> lift_to_proven_graph Err
  assert isinstance(SassFrontend("7f454c46ZZZZ").lift_to_proven_graph(), Err)
  # Valid hex that does not decode to \x7fELF (impossible with 7f454c46 prefix, so test UTF-8 bytes text SASS)
  fe_utf8_bytes = SassFrontend(b"// Input x -> R4\nFADD R8, R4, RZ;\n")
  # Wait: raw bytes always go to cubin path if isinstance(source, bytes), so non-ELF bytes return Err cleanly!
  assert isinstance(fe_utf8_bytes.lift_to_proven_graph(), Err)
  assert isinstance(SassFrontend("@@@ syntax error @@@").lift_to_proven_graph(), Err)


def test_adapter_tiered_examples_legality_and_importer_monadic(tmp_path: pathlib.Path) -> None:
  """Verify all `NvidiaSassAdapter.get_tiered_examples()` pass `sm_80` hardware validation and test `parse_file_monadic`.

  Args:
      tmp_path: Pytest temporary directory fixture.
  """
  adapter = NvidiaSassAdapter()
  specs = adapter.get_instruction_specs()
  assert "FMNMX" in specs
  assert "HMMA.16816.F32" in specs
  assert "UTCMMA" in specs

  for tier_name, snippet in adapter.get_tiered_examples().items():
    mod = NvidiaSassParser(snippet).parse()
    insts = [s for s in mod.statements if isinstance(s, NvidiaSassInstruction)]
    assert len(insts) >= 2, f"{tier_name} produced too few instructions"
    for inst in insts:
      ops = [op.to_text().strip() for op in inst.operands]
      v_res = verify_canonical_sass_instruction(inst.opcode, ops, sm_arch="sm_80")
      assert isinstance(v_res, Ok), f"{tier_name} illegal SASS '{inst.to_text()}': {v_res}"

  # Exercise remaining branches in `NvidiaSassAdapter.parse_nvidia_sass_to_graph`
  assert len(adapter.parse_nvidia_sass_to_graph("").nodes) == 0
  assert len(adapter.parse_nvidia_sass_to_graph("@@@ bad syntax @@@").nodes) == 0
  assert len(adapter.parse_nvidia_sass_to_graph(".global empty_dir").nodes) == 0
  assert len(adapter.parse_nvidia_sass_to_graph("BRA 0x20;").nodes) == 0
  ann_g = adapter.parse_nvidia_sass_to_graph("// BEGIN ReLU (r1)\nFMNMX R8, R4, RZ, !PT;\n// END ReLU (r1)\n")
  assert "r1" in ann_g.nodes
  hw_g = adapter.parse_nvidia_sass_to_graph(
    "ULDC.64 UR4, c[0x0][0x160];\nIMAD.WIDE R4, R0, 0x4, UR4;\nLDG.E R8, [R4.64];\n"
    "FMNMX R9, R8, RZ, !PT;\nSTG.E [R4.64], R9;\n"
  )
  assert "ReLU" in {n.op_type for n in hw_g.nodes.values()}

  # Exercise `NvidiaSassSpecImporter.parse_file_monadic` on missing & real HTML table
  importer = NvidiaSassSpecImporter()
  missing_res = importer.parse_file_monadic(tmp_path / "does_not_exist.html")
  assert isinstance(missing_res.run(None).outcome, Err)

  html_file = tmp_path / "sass_spec.html"
  html_file.write_text(
    "<table><tbody>"
    "<tr><td>FMNMX</td><td>FP32 Minimum/Maximum</td></tr>"
    "<tr><td>HMMA.16816.F32</td><td>Matrix Multiply and Accumulate</td></tr>"
    "<tr><td>WGMMA.MMA_ASYNC</td><td>Warpgroup Matrix Multiply and Accumulate</td></tr>"
    "<tr><td>UTCMMA</td><td>Blackwell Tensor Core MMA</td></tr>"
    "<tr><td>UTMALDG.2D</td><td>Async TMA Tensor Load</td></tr>"
    "<tr><td>LDTM.32DP32BIT</td><td>Load Tensor Memory</td></tr>"
    "<tr><td>SHFL.SYNC.BFLY</td><td>Warp Shuffle Butterfly</td></tr>"
    "</tbody></table>",
    encoding="utf-8",
  )
  ok_m = importer.parse_file_monadic(html_file).run(None).outcome
  assert isinstance(ok_m, Ok)
  parsed_map = ok_m.value
  assert "MinMax" in parsed_map
  assert "MatMul" in parsed_map
  assert "WarpShuffle" in parsed_map
