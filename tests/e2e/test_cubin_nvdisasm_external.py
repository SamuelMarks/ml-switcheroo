"""Optional external `nvdisasm` / `cuobjdump` disassembler acceptance suite for `.cubin` binaries."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from ml_switcheroo_ir import Ok, prove_acyclic_sorted

from ml_switcheroo.core.compiler.backends.nvidia_sass.arch_profiles import SmArchName
from ml_switcheroo.core.compiler.backends.nvidia_sass.backend import NvidiaSassBackend
from ml_switcheroo.core.compiler.backends.nvidia_sass.cubin import decode_cubin
from ml_switcheroo.core.graph import LogicalEdge, LogicalGraph, LogicalNode


def _compile_sample_cubin(sm_arch: SmArchName) -> bytes:
  """Compile a small `Add -> ReLU` graph into a 64-bit CUDA ELF `.cubin` payload.

  Args:
      sm_arch: Target SM architecture (`'sm_80'`, `'sm_89'`, `'sm_90'`, `'sm_100'`).

  Returns:
      Serialized `.cubin` ELF64 binary bytes.
  """
  graph = LogicalGraph(
    nodes=[
      LogicalNode("a", "Input"),
      LogicalNode("b", "Input"),
      LogicalNode("s", "Add"),
      LogicalNode("r", "ReLU"),
      LogicalNode("y", "Output"),
    ],
    edges=[
      LogicalEdge(source="a", target="s"),
      LogicalEdge(source="b", target="s"),
      LogicalEdge(source="s", target="r"),
      LogicalEdge(source="r", target="y"),
    ],
  )
  proven = prove_acyclic_sorted(graph)
  assert isinstance(proven, Ok)
  res = NvidiaSassBackend(target_arch=sm_arch).compile_cubin(proven.value)
  assert isinstance(res, Ok)
  return res.value


def test_cubin_file_materialization_and_offline_disassembly(tmp_path: Path) -> None:
  """Verify `.cubin` file emission across `sm_80`..`sm_100` and offline ELF64 disassembly integrity.

  Args:
      tmp_path: Pytest temporary directory fixture.
  """
  archs: tuple[SmArchName, ...] = ("sm_80", "sm_89", "sm_90", "sm_100")
  for sm_arch in archs:
    cubin_bytes = _compile_sample_cubin(sm_arch)
    cubin_file = tmp_path / f"kernel_{sm_arch}.cubin"
    cubin_file.write_bytes(cubin_bytes)

    assert cubin_file.is_file()
    assert cubin_bytes[:4] == b"\x7fELF"
    dec_res = decode_cubin(cubin_file.read_bytes())
    assert isinstance(dec_res, Ok)
    assert dec_res.value.profile.sm_arch == sm_arch
    assert len(dec_res.value.module.statements) >= 8


@pytest.mark.skipif(shutil.which("nvdisasm") is None, reason="NVIDIA CUDA Toolkit nvdisasm not installed on host")
def test_external_nvdisasm_and_cuobjdump_acceptance(tmp_path: Path) -> None:
  """Run host `nvdisasm` and `cuobjdump` against emitted `.cubin` files when CUDA Toolkit is installed.

  Args:
      tmp_path: Pytest temporary directory fixture.
  """
  nvdisasm_bin = shutil.which("nvdisasm")
  assert nvdisasm_bin is not None
  cubin_file = tmp_path / "model_sm80.cubin"
  cubin_file.write_bytes(_compile_sample_cubin("sm_80"))

  proc = subprocess.run(
    [nvdisasm_bin, "--print-code", str(cubin_file)],
    capture_output=True,
    text=True,
    check=False,
  )
  assert proc.returncode == 0, f"nvdisasm failed: {proc.stderr}"
  assert "EXIT" in proc.stdout

  cuobjdump_bin = shutil.which("cuobjdump")
  if cuobjdump_bin is not None:
    elf_proc = subprocess.run(
      [cuobjdump_bin, "--dump-elf", str(cubin_file)],
      capture_output=True,
      text=True,
      check=False,
    )
    assert elf_proc.returncode == 0, f"cuobjdump failed: {elf_proc.stderr}"
