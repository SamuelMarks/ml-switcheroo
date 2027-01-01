"""Multi-Bank Aligned Register Allocator & 64-Bit Carry-Propagating Pointer Helpers for AMD RDNA.

Coordinates physical register allocation across:

- Wave32 Vector GPR file (`v0..v255`, reserving `v0 = workitem_id_x`, `v1 = global_byte_offset`,
  and `v[2:3]` = 64-bit prologue/epilogue scratch address pair, supporting `1`, `2`, `4`, and `8`-VGPR
  aligned blocks for global pointers, `ds_load_b128`, and `v_wmma_f32_16x16x16_f16` Matrix Cores).
- Scalar GPR file (`s0..s105`, reserving `s[0:1] = kernarg_segment_ptr`, `s2 = workgroup_id_x`,
  and `s3 = saved_exec_mask`, supporting even-aligned `s[2k:2k+1]` 64-bit buffer base pairs).
- Static Local Data Share (`LDS`) byte pool (`group_segment_fixed_size`).
"""

from __future__ import annotations

import contextlib
import typing

from typing_extensions import override

from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaAGPR,
  RdnaImmediate,
  RdnaInstruction,
  RdnaNode,
  RdnaReg,
  RdnaSGPR,
  RdnaSpecialReg,
  RdnaVGPR,
)
from ml_switcheroo.core.compiler.ir import LogicalGraph
from ml_switcheroo.core.compiler.isa.allocator import (
  AlignedRegisterAllocatorProtocol,
  GenericRegisterAllocator,
  RegisterAllocatorProtocol,
)

MAX_RDNA_VGPRS: int = 256
MAX_RDNA_SGPRS: int = 106
MAX_RDNA_AGPRS: int = 256

# v0 = workitem_id_x, v1 = global thread byte offset, v[2:3] = 64-bit scratch address pair
RDNA_SYSTEM_RESERVED_VGPRS: frozenset[int] = frozenset({0, 1, 2, 3})
# s[0:1] = 64-bit kernarg_segment_ptr, s2 = workgroup_id_x, s3 = saved EXEC mask / scratch
RDNA_SYSTEM_RESERVED_SGPRS: frozenset[int] = frozenset({0, 1, 2, 3})


@typing.runtime_checkable
class ScalarTempAllocatorProtocol(typing.Protocol):
  """Structural protocol for RDNA allocators providing `allocate_scalar_temp`."""

  def allocate_scalar_temp(self) -> RdnaReg:
    """Allocate a scoped temporary 32-bit SGPR.

    Returns:
        Allocated scalar register node.
    """
    ...


@typing.runtime_checkable
class AddrPairAllocatorProtocol(typing.Protocol):
  """Structural protocol for RDNA allocators providing even-aligned 64-bit `allocate_addr_pair`."""

  def allocate_addr_pair(self) -> RdnaVGPR:
    """Allocate an even-aligned 64-bit VGPR pair `v[2k:2k+1]`.

    Returns:
        Allocated 2-dword `RdnaVGPR`.
    """
    ...


@typing.runtime_checkable
class VgprRangeAllocatorProtocol(typing.Protocol):
  """Structural protocol for RDNA allocators providing `width`-aligned `allocate_vgpr_range`."""

  def allocate_vgpr_range(self, width: int = 2) -> RdnaVGPR:
    """Allocate a `width`-aligned contiguous `RdnaVGPR(index=base, count=width)` slice.

    Args:
        width: Register count and alignment modulus (`2`, `4`, or `8`).

    Returns:
        Allocated multi-register `RdnaVGPR`.
    """
    ...


def allocate_scalar_or_vgpr_temp(allocator: RegisterAllocatorProtocol[RdnaReg]) -> RdnaReg:
  """Allocate a temporary SGPR when supported by `allocator`, falling back to `allocate_temp`.

  Args:
      allocator: Active RDNA register allocator or lightweight test double.

  Returns:
      Allocated `RdnaSGPR` (or fallback `RdnaReg`).
  """
  if isinstance(allocator, ScalarTempAllocatorProtocol):
    return allocator.allocate_scalar_temp()
  return allocator.allocate_temp()


def allocate_64bit_vgpr_pair(allocator: RegisterAllocatorProtocol[RdnaReg]) -> RdnaVGPR:
  """Allocate an even-aligned 64-bit `RdnaVGPR(count=2)` pair (falling back cleanly for test stubs).

  Args:
      allocator: Active RDNA register allocator or lightweight test double.

  Returns:
      `RdnaVGPR(index=2k, count=2)` on aligned allocators, or a 2-register `RdnaVGPR` fallback.
  """
  if isinstance(allocator, AddrPairAllocatorProtocol):
    return allocator.allocate_addr_pair()
  if isinstance(allocator, AlignedRegisterAllocatorProtocol):
    blk = allocator.allocate_aligned_temp(width=2)
    first = blk[0]
    if isinstance(first, RdnaVGPR):
      return RdnaVGPR(index=first.index, count=2)
  fallback = allocator.allocate_temp()
  base_idx = fallback.index if isinstance(fallback, RdnaVGPR) else 0
  even_idx = base_idx if (base_idx % 2 == 0 and base_idx + 1 < MAX_RDNA_VGPRS) else max(0, min(254, base_idx - 1))
  return RdnaVGPR(index=even_idx, count=2)


def allocate_aligned_vgpr_slice(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  width: int,
) -> RdnaVGPR:
  """Allocate a `width`-aligned `RdnaVGPR(count=width)` block (`width` in `2`, `4`, `8`).

  Args:
      allocator: Active RDNA register allocator or test stub.
      width: Contiguous register count and alignment boundary (`2`, `4`, or `8`).

  Returns:
      `RdnaVGPR(index=k * width, count=width)`.
  """
  if isinstance(allocator, VgprRangeAllocatorProtocol):
    return allocator.allocate_vgpr_range(width=width)
  if isinstance(allocator, AlignedRegisterAllocatorProtocol):
    blk = allocator.allocate_aligned_temp(width=width)
    first = blk[0]
    if isinstance(first, RdnaVGPR):
      return RdnaVGPR(index=first.index, count=width)
  fallback = allocator.allocate_temp()
  raw_idx = fallback.index if isinstance(fallback, RdnaVGPR) else 0
  aligned_idx = (raw_idx // width) * width
  return RdnaVGPR(index=min(MAX_RDNA_VGPRS - width, aligned_idx), count=width)


def split_64bit_vgpr(pair_or_reg: RdnaReg) -> tuple[RdnaVGPR, RdnaVGPR]:
  """Split a 64-bit `RdnaVGPR` pair (or even base `RdnaVGPR`) into `(v_lo, v_hi)` 32-bit lanes.

  Args:
      pair_or_reg: 64-bit `RdnaVGPR(count=2)` or base register.

  Returns:
      Pair `(v_lo, v_hi)` of single-dword `RdnaVGPR` registers.
  """
  if isinstance(pair_or_reg, RdnaVGPR):
    lo_idx = pair_or_reg.index
    hi_idx = min(MAX_RDNA_VGPRS - 1, lo_idx + 1)
    return (RdnaVGPR(index=lo_idx, count=1), RdnaVGPR(index=hi_idx, count=1))
  return (RdnaVGPR(index=2, count=1), RdnaVGPR(index=3, count=1))


def emit_64bit_vptr_init(
  dst_pair: RdnaVGPR,
  base_reg: RdnaReg | None,
) -> list[RdnaNode]:
  """Emit `v_mov_b32` instructions initializing both 32-bit halves of `dst_pair` from `base_reg`.

  Args:
      dst_pair: Destination 64-bit `RdnaVGPR(count=2)` pair.
      base_reg: Optional incoming 64-bit `RdnaVGPR` or `RdnaSGPR` base pointer.

  Returns:
      Two `v_mov_b32` instructions initializing `(dst_lo, dst_hi)`.
  """
  dst_lo, dst_hi = split_64bit_vgpr(dst_pair)
  if isinstance(base_reg, RdnaSGPR):
    s_lo = RdnaSGPR(index=base_reg.index, count=1)
    s_hi = RdnaSGPR(index=base_reg.index + 1, count=1) if base_reg.count > 1 else RdnaSGPR(index=0, count=1)
    return [
      RdnaInstruction(opcode="v_mov_b32", operands=[dst_lo, s_lo]),
      RdnaInstruction(opcode="v_mov_b32", operands=[dst_hi, s_hi]),
    ]
  if isinstance(base_reg, RdnaVGPR):
    src_lo = RdnaVGPR(index=base_reg.index, count=1)
    has_hi = base_reg.count > 1 or (base_reg.index % 2 == 0 and base_reg.index + 1 < MAX_RDNA_VGPRS)
    src_hi_op: RdnaNode = RdnaVGPR(index=base_reg.index + 1, count=1) if has_hi else RdnaImmediate(value=0)
    return [
      RdnaInstruction(opcode="v_mov_b32", operands=[dst_lo, src_lo]),
      RdnaInstruction(opcode="v_mov_b32", operands=[dst_hi, src_hi_op]),
    ]
  return [
    RdnaInstruction(opcode="v_mov_b32", operands=[dst_lo, RdnaImmediate(value=0)]),
    RdnaInstruction(opcode="v_mov_b32", operands=[dst_hi, RdnaImmediate(value=0)]),
  ]


def emit_64bit_vptr_from_sgpr_base(
  dst_pair: RdnaVGPR,
  s_base_pair: RdnaSGPR,
  v_byte_off: RdnaVGPR | None = None,
) -> list[RdnaNode]:
  """Materialize `s[base:base+1] + uint32(v_byte_off)` into `dst_pair` with Wave32 `vcc_lo` carry propagation.

  Places `0` in `src0` and `dst_hi` in `vsrc1` on `v_add_co_ci_u32` so the instruction satisfies
  VOP2 `_e32` hardware operand-class constraints across `gfx1030`, `gfx1100`, `gfx1150`, and `gfx1200`.

  Args:
      dst_pair: Destination even-aligned 64-bit `RdnaVGPR(count=2)`.
      s_base_pair: Source 64-bit `RdnaSGPR(count=2)` holding base address.
      v_byte_off: Optional 32-bit unsigned byte offset VGPR.

  Returns:
      Instruction sequence computing the 64-bit effective vector pointer.
  """
  dst_lo, dst_hi = split_64bit_vgpr(dst_pair)
  s_lo = RdnaSGPR(index=s_base_pair.index, count=1)
  s_hi = RdnaSGPR(index=s_base_pair.index + 1, count=1)
  if v_byte_off is None:
    return [
      RdnaInstruction(opcode="v_mov_b32", operands=[dst_lo, s_lo]),
      RdnaInstruction(opcode="v_mov_b32", operands=[dst_hi, s_hi]),
    ]
  vcc_lo = RdnaSpecialReg(name="vcc_lo")
  return [
    RdnaInstruction(opcode="v_mov_b32", operands=[dst_hi, s_hi]),
    RdnaInstruction(opcode="v_add_co_u32", operands=[dst_lo, vcc_lo, s_lo, v_byte_off]),
    RdnaInstruction(opcode="v_add_co_ci_u32", operands=[dst_hi, vcc_lo, RdnaImmediate(value=0), dst_hi, vcc_lo]),
  ]


def emit_64bit_vptr_advance(
  ptr_pair: RdnaVGPR,
  byte_step: int | RdnaVGPR,
) -> list[RdnaNode]:
  """Emit 64-bit carry-propagating pointer addition (`v_add_co_u32` + `v_add_co_ci_u32`) across 4 GiB boundaries.

  Args:
      ptr_pair: Even-aligned 64-bit `RdnaVGPR(count=2)` pointer pair updated in place.
      byte_step: Unsigned byte step (`int` immediate or 32-bit `RdnaVGPR`).

  Returns:
      Two-instruction `[v_add_co_u32, v_add_co_ci_u32]` carry-chain sequence.
  """
  ptr_lo, ptr_hi = split_64bit_vgpr(ptr_pair)
  vcc_lo = RdnaSpecialReg(name="vcc_lo")
  step_op: RdnaNode = RdnaImmediate(value=byte_step) if isinstance(byte_step, int) else byte_step
  return [
    RdnaInstruction(opcode="v_add_co_u32", operands=[ptr_lo, vcc_lo, ptr_lo, step_op]),
    RdnaInstruction(opcode="v_add_co_ci_u32", operands=[ptr_hi, vcc_lo, RdnaImmediate(value=0), ptr_hi, vcc_lo]),
  ]


def emit_64bit_base_plus_voffset(
  dst_pair: RdnaVGPR,
  base_pair: RdnaVGPR,
  v_byte_off: RdnaVGPR,
) -> list[RdnaNode]:
  """Compute `dst_pair = base_pair + uint32(v_byte_off)` with full 64-bit `vcc_lo` carry propagation.

  Args:
      dst_pair: Destination 64-bit `RdnaVGPR(count=2)`.
      base_pair: Base 64-bit `RdnaVGPR(count=2)`.
      v_byte_off: 32-bit unsigned byte offset `RdnaVGPR`.

  Returns:
      Three-instruction `[v_mov_b32, v_add_co_u32, v_add_co_ci_u32]` effective-address sequence.
  """
  dst_lo, dst_hi = split_64bit_vgpr(dst_pair)
  base_lo, base_hi = split_64bit_vgpr(base_pair)
  vcc_lo = RdnaSpecialReg(name="vcc_lo")
  return [
    RdnaInstruction(opcode="v_mov_b32", operands=[dst_hi, base_hi]),
    RdnaInstruction(opcode="v_add_co_u32", operands=[dst_lo, vcc_lo, base_lo, v_byte_off]),
    RdnaInstruction(opcode="v_add_co_ci_u32", operands=[dst_hi, vcc_lo, RdnaImmediate(value=0), dst_hi, vcc_lo]),
  ]


class RdnaMultiBankAllocator(GenericRegisterAllocator[RdnaVGPR]):
  """Multi-bank physical register & LDS allocator for `gfx1030` - `gfx1200` RDNA synthesis.

  Attributes:
      vgpr: Primary Wave32 VGPR allocator (`v0..v255`, reserving `v0..v3`).
      sgpr: Wavefront SGPR allocator (`s0..s105`, reserving `s0..s3`).
      agpr: Matrix accumulator AGPR allocator (`a0..a255`).
      used_lds_bytes: Static Local Data Share allocation in bytes (`int`).
  """

  def __init__(
    self,
    max_vgprs: int = MAX_RDNA_VGPRS,
    max_sgprs: int = MAX_RDNA_SGPRS,
  ) -> None:
    """Initialize VGPR, SGPR, AGPR, and LDS allocation pools.

    Args:
        max_vgprs: Maximum physical VGPR count (default `256`).
        max_sgprs: Maximum physical SGPR count (default `106`).
    """
    super().__init__(
      max_vgprs,
      lambda idx: RdnaVGPR(index=idx),
      reserved_ids=RDNA_SYSTEM_RESERVED_VGPRS,
    )
    self.vgpr: GenericRegisterAllocator[RdnaVGPR] = self
    self.sgpr: GenericRegisterAllocator[RdnaSGPR] = GenericRegisterAllocator(
      max_sgprs,
      lambda idx: RdnaSGPR(index=idx),
      reserved_ids=RDNA_SYSTEM_RESERVED_SGPRS,
    )
    self.agpr: GenericRegisterAllocator[RdnaAGPR] = GenericRegisterAllocator(
      MAX_RDNA_AGPRS,
      lambda idx: RdnaAGPR(index=idx),
    )
    self.used_lds_bytes: int = 0

  @property
  def used_vgpr_count(self) -> int:
    """Return physical VGPR count required by `.amdhsa_next_free_vgpr` (minimum `4`, aligned to `4`).

    Returns:
        Physical VGPR high-water count.
    """
    raw = max(4, self.vgpr.peak_allocated_count)
    rem = raw % 4
    return raw if rem == 0 else raw + (4 - rem)

  @property
  def used_sgpr_count(self) -> int:
    """Return physical SGPR count required by `.amdhsa_next_free_sgpr` (minimum `8`, aligned to `2`).

    Returns:
        Physical SGPR high-water count.
    """
    raw = max(8, self.sgpr.peak_allocated_count)
    return raw + (raw % 2)

  @override
  def get_register(self, var_name: str) -> RdnaVGPR:
    """Allocate or retrieve a 32-bit VGPR (`v{idx}`) for `var_name`.

    Args:
        var_name: Symbolic variable or node identifier.

    Returns:
        Allocated `RdnaVGPR`.
    """
    return super().get_register(var_name)

  @override
  def get_abi_input_register(self, var_name: str) -> RdnaVGPR:
    """Allocate an even-aligned 64-bit base VGPR (`v{2k}`) for a graph `Input` node.

    Reserves `(2k, 2k+1)` so `Input` nodes consumed either as 32-bit scalars or 64-bit pointers
    never collide on the odd `2k+1` high-address register.

    Args:
        var_name: Graph `Input` node identifier.

    Returns:
        Even-indexed `RdnaVGPR(index=2k, count=1)`.
    """
    blk = super().get_aligned_block(var_name, width=2)
    return blk[0]

  @override
  def allocate_temp(self) -> RdnaVGPR:
    """Allocate a scoped temporary 32-bit VGPR.

    Returns:
        Temporary `RdnaVGPR`.
    """
    return super().allocate_temp()

  def get_scalar_register(self, var_name: str) -> RdnaSGPR:
    """Allocate or retrieve a 32-bit SGPR (`s{idx}`) for `var_name`.

    Args:
        var_name: Symbolic scalar variable identifier.

    Returns:
        Allocated `RdnaSGPR`.
    """
    return self.sgpr.get_register(var_name)

  def allocate_scalar_temp(self) -> RdnaSGPR:
    """Allocate a scoped temporary 32-bit SGPR.

    Returns:
        Temporary `RdnaSGPR`.
    """
    return self.sgpr.allocate_temp()

  @override
  def get_aligned_block(self, var_name: str, width: int = 2) -> tuple[RdnaVGPR, ...]:
    """Allocate or retrieve a named `width`-aligned tuple of VGPRs (`width` in `1, 2, 4, 8`).

    Args:
        var_name: Symbolic variable or fragment identifier.
        width: Block size and alignment modulus.

    Returns:
        Tuple of `width` contiguous `RdnaVGPR` nodes.
    """
    return super().get_aligned_block(var_name, width=width)

  @override
  def allocate_aligned_temp(self, width: int = 2) -> tuple[RdnaVGPR, ...]:
    """Allocate a scoped `width`-aligned temporary tuple of VGPRs.

    Args:
        width: Block size and alignment modulus (`1`, `2`, `4`, or `8`).

    Returns:
        Tuple of `width` contiguous temporary `RdnaVGPR` nodes.
    """
    return super().allocate_aligned_temp(width=width)

  def allocate_addr_pair(self) -> RdnaVGPR:
    """Allocate a scoped even-aligned 64-bit VGPR pair `RdnaVGPR(index=2k, count=2)`.

    Returns:
        Allocated 2-register `RdnaVGPR`.
    """
    pair = super().allocate_aligned_temp(width=2)
    return RdnaVGPR(index=pair[0].index, count=2)

  def allocate_vgpr_range(self, width: int = 2) -> RdnaVGPR:
    """Allocate a scoped `width`-aligned contiguous `RdnaVGPR(index=base, count=width)` slice.

    Args:
        width: Register count and alignment boundary (`2`, `4`, or `8`).

    Returns:
        Allocated multi-register `RdnaVGPR`.
    """
    blk = super().allocate_aligned_temp(width=width)
    return RdnaVGPR(index=blk[0].index, count=width)

  def get_sgpr_pair(self, var_name: str) -> RdnaSGPR:
    """Allocate or retrieve a named even-aligned 64-bit SGPR pair `s[2k:2k+1]`.

    Args:
        var_name: Symbolic kernarg pointer or buffer descriptor name.

    Returns:
        Even-aligned `RdnaSGPR(index=2k, count=2)`.
    """
    pair = self.sgpr.get_aligned_block(var_name, width=2)
    return RdnaSGPR(index=pair[0].index, count=2)

  def allocate_sgpr_pair(self) -> RdnaSGPR:
    """Allocate a scoped even-aligned 64-bit temporary SGPR pair `s[2k:2k+1]`.

    Returns:
        Temporary `RdnaSGPR(index=2k, count=2)`.
    """
    pair = self.sgpr.allocate_aligned_temp(width=2)
    return RdnaSGPR(index=pair[0].index, count=2)

  def allocate_lds_bytes(self, num_bytes: int, align: int = 16) -> int:
    """Reserve `num_bytes` in Local Data Share (LDS) aligned to `align`, returning its byte offset.

    Args:
        num_bytes: Requested LDS byte footprint (`>= 0`).
        align: Byte alignment boundary (default `16`).

    Returns:
        Assigned starting byte offset in LDS.
    """
    eff_align = max(1, align)
    rem = self.used_lds_bytes % eff_align
    start = self.used_lds_bytes if rem == 0 else self.used_lds_bytes + (eff_align - rem)
    self.used_lds_bytes = start + max(0, num_bytes)
    return start

  @override
  @contextlib.contextmanager
  def temp_scope(self) -> typing.Iterator[None]:
    """Recycle all temporary allocations across VGPR, SGPR, and AGPR banks on scope exit.

    Yields:
        `None` while scoped temporaries are active.
    """
    with super().temp_scope(), self.sgpr.temp_scope(), self.agpr.temp_scope():
      yield

  @override
  def reset(self) -> None:
    """Reset VGPR, SGPR, AGPR, and LDS allocation pools."""
    super().reset()
    self.sgpr.reset()
    self.agpr.reset()
    self.used_lds_bytes = 0

  @override
  def build_liveness(self, graph: LogicalGraph) -> None:
    """Build reference-count liveness on the primary VGPR allocator.

    Args:
        graph: Source `LogicalGraph`.
    """
    super().build_liveness(graph)

  @override
  def record_usage(self, var_name: str) -> None:
    """Record consumption of `var_name` on the primary VGPR allocator.

    Args:
        var_name: Consumed source node identifier.
    """
    super().record_usage(var_name)
