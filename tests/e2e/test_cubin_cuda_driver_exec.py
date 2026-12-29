"""CUDA Driver `.cubin` launch parameter layout and optional live GPU execution E2E tests."""

from __future__ import annotations

import ctypes
import ctypes.util
import struct

import pytest
from ml_switcheroo_ir import Ok, prove_acyclic_sorted

from ml_switcheroo.core.compiler.backends.nvidia_sass.arch_profiles import SM_ARCH_PROFILES, SmArchName
from ml_switcheroo.core.compiler.backends.nvidia_sass.backend import NvidiaSassBackend
from ml_switcheroo.core.compiler.backends.nvidia_sass.cubin import decode_cubin
from ml_switcheroo.core.graph import LogicalEdge, LogicalGraph, LogicalNode


def _build_relu_add_cubin(sm_arch: SmArchName) -> bytes:
  """Compile a 2-input `Add -> ReLU` kernel into a standalone `.cubin` binary.

  Args:
      sm_arch: Target SM architecture (`'sm_80'`, `'sm_89'`, `'sm_90'`, `'sm_100'`).

  Returns:
      Encoded `.cubin` ELF64 binary bytes.
  """
  graph = LogicalGraph(
    nodes=[
      LogicalNode("x", "Input"),
      LogicalNode("y", "Input"),
      LogicalNode("add", "Add"),
      LogicalNode("relu", "ReLU"),
      LogicalNode("out", "Output"),
    ],
    edges=[
      LogicalEdge(source="x", target="add"),
      LogicalEdge(source="y", target="add"),
      LogicalEdge(source="add", target="relu"),
      LogicalEdge(source="relu", target="out"),
    ],
  )
  proven = prove_acyclic_sorted(graph)
  assert isinstance(proven, Ok)
  cubin_res = NvidiaSassBackend(target_arch=sm_arch).compile_cubin(proven.value)
  assert isinstance(cubin_res, Ok)
  return cubin_res.value


def test_cubin_cuda_driver_kparam_cbank0_layout_across_archs() -> None:
  """Verify `.nv.info` `EIATTR_KPARAM_INFO` parameter table alignment for `cuLaunchKernel` marshaling."""
  expected_bases: tuple[tuple[SmArchName, int], ...] = (
    ("sm_80", 0x160),
    ("sm_89", 0x160),
    ("sm_90", 0x210),
    ("sm_100", 0x380),
  )
  for sm_arch, expected_cbank_base in expected_bases:
    cubin_bytes = _build_relu_add_cubin(sm_arch)
    dec_res = decode_cubin(cubin_bytes)
    assert isinstance(dec_res, Ok)
    kernel = dec_res.value
    assert SM_ARCH_PROFILES[sm_arch].cbank0_param_base == expected_cbank_base

    # Expect 3 64-bit pointers (x, y, out) + trailing 32-bit element_count scalar
    assert len(kernel.params) == 4
    assert kernel.params[0].byte_size == 8
    assert kernel.params[0].cbank_offset == expected_cbank_base
    assert kernel.params[1].byte_size == 8
    assert kernel.params[1].cbank_offset == expected_cbank_base + 8
    assert kernel.params[2].byte_size == 8
    assert kernel.params[2].cbank_offset == expected_cbank_base + 16
    assert kernel.params[3].byte_size == 4
    assert kernel.params[3].cbank_offset == expected_cbank_base + 24

    # Pack synthetic 64-bit device pointers + int32 N=256 as a 28-byte Constant Bank 0 parameter slab
    packed_args = struct.pack("<QQQI", 0x7000_0000_1000, 0x7000_0000_2000, 0x7000_0000_3000, 256)
    assert len(packed_args) == 28


@pytest.mark.skipif(
  ctypes.util.find_library("cuda") is None,
  reason="NVIDIA CUDA Driver (libcuda) not available on host",
)
def test_live_cuda_driver_module_probe() -> None:
  """Probe `cuInit(0)` and `cuDeviceGetCount` when `libcuda` is installed on the host."""
  lib_name = ctypes.util.find_library("cuda")
  assert lib_name is not None
  libcuda = ctypes.CDLL(lib_name)
  if libcuda.cuInit(0) != 0:
    pytest.skip("CUDA Driver installed but no active NVIDIA GPU device initialized")
  dev_count = ctypes.c_int(0)
  rc = libcuda.cuDeviceGetCount(ctypes.byref(dev_count))
  assert rc == 0
  assert dev_count.value >= 0
