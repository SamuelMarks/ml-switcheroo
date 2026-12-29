"""Live external LLVM (`llvm-mc` & `llvm-objdump`) AMDGPU acceptance suite for RDNA & `.hsaco`."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from ml_switcheroo_ir import LogicalEdge, LogicalGraph, LogicalNode, Ok, prove_acyclic_sorted

from ml_switcheroo.core.compiler.backends.rdna.arch_profiles import ALL_SUPPORTED_GFX_ARCHS
from ml_switcheroo.core.compiler.backends.rdna.backend import RdnaBackend
from ml_switcheroo.core.compiler.backends.rdna.hsaco import decode_hsaco
from ml_switcheroo.core.compiler.frontends.rdna.lifter import RdnaFrontend
from ml_switcheroo.frameworks.rdna import RdnaAdapter

_BREW_LLVM_MC = Path("/opt/homebrew/opt/llvm/bin/llvm-mc")
_BREW_LLVM_OBJDUMP = Path("/opt/homebrew/opt/llvm/bin/llvm-objdump")


def _find_llvm_tool(tool_name: str, brew_fallback: Path) -> str | None:
  """Locate an LLVM binary on `PATH` or Homebrew's keg-only `/opt/homebrew/opt/llvm/bin`.

  Args:
      tool_name: Executable basename (`'llvm-mc'` or `'llvm-objdump'`).
      brew_fallback: Homebrew keg-only path fallback.

  Returns:
      Absolute path string if installed, else `None`.
  """
  found = shutil.which(tool_name)
  if found is not None:
    return found
  return str(brew_fallback) if brew_fallback.is_file() else None


_LLVM_MC_BIN: str | None = _find_llvm_tool("llvm-mc", _BREW_LLVM_MC)
_LLVM_OBJDUMP_BIN: str | None = _find_llvm_tool("llvm-objdump", _BREW_LLVM_OBJDUMP)


def _build_acceptance_graph(*, use_wmma: bool) -> LogicalGraph:
  """Build a representative `Linear -> LayerNorm -> GELU -> ReLU` graph for hardware verification.

  Args:
      use_wmma: Whether to enable RDNA3/RDNA4 WMMA Matrix Core lowering on `Linear`.

  Returns:
      Constructed `LogicalGraph`.
  """
  return LogicalGraph(
    name="amdhsa_verify_net",
    nodes=[
      LogicalNode("x", "Input", attributes={"name": "x"}),
      LogicalNode("w", "Input", attributes={"name": "w"}),
      LogicalNode("fc", "Linear", attributes={"in_features": 16, "wmma": use_wmma}),
      LogicalNode("ln", "LayerNorm"),
      LogicalNode("ge", "GELU"),
      LogicalNode("re", "ReLU"),
      LogicalNode("out", "Output"),
    ],
    edges=[
      LogicalEdge("x", "fc"),
      LogicalEdge("w", "fc"),
      LogicalEdge("fc", "ln"),
      LogicalEdge("ln", "ge"),
      LogicalEdge("ge", "re"),
      LogicalEdge("re", "out"),
    ],
  )


def test_hsaco_offline_materialization_across_all_gfx_profiles(tmp_path: Path) -> None:
  """Verify offline `.hsaco` ELF64 generation and disassembly across `gfx1030`..`gfx1200`.

  Args:
      tmp_path: Pytest temporary directory fixture.
  """
  for arch in ALL_SUPPORTED_GFX_ARCHS:
    proven = prove_acyclic_sorted(_build_acceptance_graph(use_wmma=(arch != "gfx1030")))
    assert isinstance(proven, Ok)
    backend = RdnaBackend(target_arch=arch, apply_vopd=(arch != "gfx1030"))
    hs_res = backend.compile_hsaco(proven.value)
    assert isinstance(hs_res, Ok)
    hs_path = tmp_path / f"net_{arch}.hsaco"
    hs_path.write_bytes(hs_res.value)
    assert hs_path.is_file()
    dec = decode_hsaco(hs_path.read_bytes())
    assert isinstance(dec, Ok)
    assert dec.value.profile.gfx_arch == arch


@pytest.mark.skipif(_LLVM_MC_BIN is None, reason="LLVM AMDGPU assembler (llvm-mc) not installed on host")
def test_external_llvm_mc_assembles_compiled_kernels_and_tiered_examples(tmp_path: Path) -> None:
  """Verify `llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=<gfx> -filetype=obj` across all GFX targets & tiers.

  Args:
      tmp_path: Pytest temporary directory fixture.
  """
  assert _LLVM_MC_BIN is not None
  for arch in ALL_SUPPORTED_GFX_ARCHS:
    proven = prove_acyclic_sorted(_build_acceptance_graph(use_wmma=(arch != "gfx1030")))
    assert isinstance(proven, Ok)
    asm_src = RdnaBackend(target_arch=arch, apply_vopd=(arch != "gfx1030")).compile_proven(proven.value)
    asm_file = tmp_path / f"kernel_{arch}.s"
    obj_file = tmp_path / f"kernel_{arch}.o"
    asm_file.write_text(asm_src, encoding="utf-8")

    proc = subprocess.run(
      [_LLVM_MC_BIN, "-triple=amdgcn-amd-amdhsa", f"-mcpu={arch}", "-filetype=obj", str(asm_file), "-o", str(obj_file)],
      capture_output=True,
      text=True,
      check=False,
    )
    assert proc.returncode == 0, f"llvm-mc failed on {arch}:\n{proc.stderr}\n{asm_src}"
    assert obj_file.is_file()
    assert obj_file.stat().st_size > 64

  # Also verify every non-empty tiered example on RdnaAdapter assembles cleanly with llvm-mc!
  examples = RdnaAdapter().get_tiered_examples()
  for tier_key, snippet in examples.items():
    mcpu = "gfx1100" if "wmma" in snippet else "gfx1030"
    tier_file = tmp_path / f"{tier_key}.s"
    tier_obj = tmp_path / f"{tier_key}.o"
    tier_file.write_text(snippet, encoding="utf-8")
    proc_ex = subprocess.run(
      [_LLVM_MC_BIN, "-triple=amdgcn-amd-amdhsa", f"-mcpu={mcpu}", "-filetype=obj", str(tier_file), "-o", str(tier_obj)],
      capture_output=True,
      text=True,
      check=False,
    )
    assert proc_ex.returncode == 0, f"llvm-mc rejected {tier_key} on {mcpu}:\n{proc_ex.stderr}"


@pytest.mark.skipif(_LLVM_OBJDUMP_BIN is None, reason="LLVM AMDGPU disassembler (llvm-objdump) not installed on host")
def test_external_llvm_objdump_disassembles_hsaco_and_roundtrips_to_graph(tmp_path: Path) -> None:
  """Verify `llvm-objdump -d` disassembles our pure-Python `.hsaco` binaries with zero `<unknown>` words.

  Args:
      tmp_path: Pytest temporary directory fixture.
  """
  assert _LLVM_OBJDUMP_BIN is not None
  for arch in ALL_SUPPORTED_GFX_ARCHS:
    proven = prove_acyclic_sorted(_build_acceptance_graph(use_wmma=(arch != "gfx1030")))
    assert isinstance(proven, Ok)
    hs_res = RdnaBackend(target_arch=arch, apply_vopd=(arch != "gfx1030")).compile_hsaco(proven.value)
    assert isinstance(hs_res, Ok)
    hs_file = tmp_path / f"verify_{arch}.hsaco"
    hs_file.write_bytes(hs_res.value)

    proc = subprocess.run(
      [_LLVM_OBJDUMP_BIN, "-d", "--triple=amdgcn-amd-amdhsa", f"--mcpu={arch}", str(hs_file)],
      capture_output=True,
      text=True,
      check=False,
    )
    assert proc.returncode == 0, f"llvm-objdump failed on {arch}:\n{proc.stderr}"
    assert "<unknown>" not in proc.stdout, f"Unknown machine word in {arch} .hsaco:\n{proc.stdout}"
    assert "s_endpgm" in proc.stdout

    # Parse and decompile the live llvm-objdump -d text directly back into a LogicalGraph!
    lifted = RdnaFrontend(proc.stdout).parse_to_graph()
    op_types = {n.op_type for n in lifted.nodes.values()}
    assert "Linear" in op_types
    assert "LayerNorm" in op_types
    assert "GELU" in op_types
    assert "ReLU" in op_types
    assert "Output" in op_types
