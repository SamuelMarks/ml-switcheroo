"""Multi-Bank Aligned Register Allocator for NVIDIA SASS (`R`, `UR`, `P`, `UP`, `B`, `TMEM`).

Coordinates physical register allocation across the warp GPR file (`R0..R254`, reserving
`R0` for SIMT global thread index and `R1` for stack pointer `c[0x0][0x28]`), the warp
Uniform Register file (`UR0..UR62`, even-aligned `UR2k:UR2k+1` pairs for `ULDC.64`
Constant Bank 0 pointers), Predicate files (`P0..P6`, `UP0..UP6`), Barrier IDs (`B0..B15`),
and Blackwell Tensor Memory slices (`TMEM0..TMEM7`).
"""

from __future__ import annotations

import contextlib
import typing

from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassImmediate,
  NvidiaSassInstruction,
  NvidiaSassNode,
  NvidiaSassPredicate,
  NvidiaSassRegister,
)
from ml_switcheroo.core.compiler.ir import LogicalGraph
from ml_switcheroo.core.compiler.isa.allocator import (
  AlignedRegisterAllocatorProtocol,
  GenericRegisterAllocator,
  RegisterAllocatorProtocol,
)

MAX_SASS_GPRS: int = 255
MAX_SASS_UGPRS: int = 63
MAX_SASS_PREDS: int = 7
MAX_SASS_BARRIERS: int = 16
MAX_SASS_TMEM_COLS: int = 8

# R0 = thread global linear index, R1 = CUDA ABI stack pointer (c[0x0][0x28]), R2:R3 = prologue/epilogue scratch pair
SASS_SYSTEM_RESERVED_GPRS: frozenset[int] = frozenset({0, 1, 2, 3})
# UR0:UR1 = CTA / cluster uniform coordinates, UR2:UR3 = output base pointer pair
SASS_SYSTEM_RESERVED_UGPRS: frozenset[int] = frozenset({0, 1, 2, 3})


def allocate_64bit_gpr_pair(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  var_name: str | None = None,
) -> tuple[NvidiaSassRegister, NvidiaSassRegister]:
  """Allocate an even-aligned 64-bit GPR pair `(R_{2k}, R_{2k+1})` (falling back gracefully for test doubles).

  Args:
      allocator: Active SASS register allocator or lightweight test double.
      var_name: Optional named binding key; allocates a scoped temporary pair when `None`.

  Returns:
      Pair `(reg_lo, reg_hi)` where `reg_lo` carries even index `2k` on real allocators.
  """
  if isinstance(allocator, AlignedRegisterAllocatorProtocol):
    pair = allocator.get_aligned_block(var_name, width=2) if var_name else allocator.allocate_aligned_temp(width=2)
    return (pair[0], pair[1])
  lo = allocator.get_register(f"{var_name}_lo") if var_name else allocator.allocate_temp()
  hi = allocator.get_register(f"{var_name}_hi") if var_name else allocator.allocate_temp()
  return (lo, hi)


def as_addr64_reg(reg_lo: NvidiaSassRegister) -> NvidiaSassRegister:
  """Wrap the low register of an even-aligned 64-bit pair with `mode_suffix='.64'` for `[R_{2k}.64]`.

  Args:
      reg_lo: Even-indexed low 32-bit GPR of a 64-bit pointer pair.

  Returns:
      `NvidiaSassRegister` formatted as `R_{2k}.64` when `reg_lo` is an even GPR `R0..R252`.
  """
  if reg_lo.name.startswith("R") and reg_lo.name[1:].isdigit():
    idx = int(reg_lo.name[1:])
    if idx % 2 == 0 and idx < 254:
      return NvidiaSassRegister(name=reg_lo.name, mode_suffix=".64")
  return reg_lo


def resolve_64bit_base_pair(base_reg: NvidiaSassRegister) -> tuple[NvidiaSassRegister, NvidiaSassRegister]:
  """Resolve `(base_lo, base_hi)` for a 64-bit pointer register (pairing even `R_{2k}` with `R_{2k+1}`).

  Args:
      base_reg: Base pointer low register.

  Returns:
      Tuple `(base_lo, base_hi)` using `R_{2k+1}` for even GPRs and `RZ` fallback for non-even test stubs.
  """
  if base_reg.name.startswith("R") and base_reg.name[1:].isdigit():
    idx = int(base_reg.name[1:])
    if idx % 2 == 0 and idx + 1 < MAX_SASS_GPRS:
      return (NvidiaSassRegister(name=f"R{idx}"), NvidiaSassRegister(name=f"R{idx + 1}"))
  return (base_reg, NvidiaSassRegister(name="RZ"))


def emit_64bit_ptr_init(
  ptr_lo: NvidiaSassRegister,
  ptr_hi: NvidiaSassRegister,
  base_reg: NvidiaSassRegister,
) -> list[NvidiaSassNode]:
  """Emit `MOV` instructions initializing a 64-bit pointer pair `(ptr_lo, ptr_hi)` from `base_reg`.

  Args:
      ptr_lo: Destination even-indexed low pointer register.
      ptr_hi: Destination odd-indexed high pointer register.
      base_reg: Incoming base pointer register.

  Returns:
      Two `MOV` instructions copying the 64-bit pointer pair.
  """
  base_lo, base_hi = resolve_64bit_base_pair(base_reg)
  return [
    NvidiaSassInstruction(opcode="MOV", operands=[ptr_lo, base_lo]),
    NvidiaSassInstruction(opcode="MOV", operands=[ptr_hi, base_hi]),
  ]


def emit_64bit_ptr_advance(
  ptr_lo: NvidiaSassRegister,
  ptr_hi: NvidiaSassRegister,
  byte_step: int | NvidiaSassRegister,
  carry_pred_name: str = "P1",
) -> list[NvidiaSassNode]:
  """Emit 64-bit carry-propagating pointer addition (`IADD3` + `IADD3.X`) across 4 GiB boundaries.

  Args:
      ptr_lo: Even-indexed low 32-bit pointer GPR.
      ptr_hi: Odd-indexed high 32-bit pointer GPR.
      byte_step: Immediate integer byte delta or 32-bit unsigned offset GPR.
      carry_pred_name: Predicate register capturing low-word unsigned carry-out (default `'P1'`).

  Returns:
      Two-instruction `[IADD3, IADD3.X]` sequence advancing `ptr_lo:ptr_hi`.
  """
  p_carry = NvidiaSassPredicate(name=carry_pred_name, is_guard=False)
  p_no_carry_in = NvidiaSassPredicate(name="PT", negated=True, is_guard=False)
  rz = NvidiaSassRegister(name="RZ")
  step_op = NvidiaSassImmediate(value=byte_step) if isinstance(byte_step, int) else byte_step
  return [
    NvidiaSassInstruction(opcode="IADD3", operands=[ptr_lo, p_carry, ptr_lo, step_op, rz]),
    NvidiaSassInstruction(opcode="IADD3.X", operands=[ptr_hi, ptr_hi, rz, rz, p_carry, p_no_carry_in]),
  ]


def emit_64bit_base_plus_offset(
  dst_lo: NvidiaSassRegister,
  dst_hi: NvidiaSassRegister,
  base_reg: NvidiaSassRegister,
  offset_reg: NvidiaSassRegister,
  carry_pred_name: str = "P1",
) -> list[NvidiaSassNode]:
  """Compute `dst_lo:dst_hi = base_lo:base_hi + uint32(offset_reg)` with 64-bit carry propagation.

  Args:
      dst_lo: Destination even-indexed low 32-bit address GPR.
      dst_hi: Destination odd-indexed high 32-bit address GPR.
      base_reg: Base 64-bit pointer low GPR.
      offset_reg: 32-bit unsigned byte offset GPR.
      carry_pred_name: Carry predicate name (default `'P1'`).

  Returns:
      Two-instruction `[IADD3, IADD3.X]` effective-address sequence.
  """
  base_lo, base_hi = resolve_64bit_base_pair(base_reg)
  p_carry = NvidiaSassPredicate(name=carry_pred_name, is_guard=False)
  p_no_carry_in = NvidiaSassPredicate(name="PT", negated=True, is_guard=False)
  rz = NvidiaSassRegister(name="RZ")
  return [
    NvidiaSassInstruction(opcode="IADD3", operands=[dst_lo, p_carry, base_lo, offset_reg, rz]),
    NvidiaSassInstruction(opcode="IADD3.X", operands=[dst_hi, base_hi, rz, rz, p_carry, p_no_carry_in]),
  ]


class SassMultiBankAllocator:
  """Multi-bank physical register allocator for `sm_80` - `sm_100` SASS synthesis.

  Attributes:
      gpr: Primary warp GPR allocator (`R0..R254`).
      ugpr: Warp Uniform GPR allocator (`UR0..UR62`).
      pred: Warp Predicate allocator (`P0..P6`).
      upred: Warp Uniform Predicate allocator (`UP0..UP6`).
      barrier: Hardware CTA barrier allocator (`B0..B15`).
      tmem: Blackwell Tensor Memory column allocator (`TMEM0..TMEM7`).
  """

  def __init__(
    self,
    max_gprs: int = MAX_SASS_GPRS,
    max_ugprs: int = MAX_SASS_UGPRS,
  ) -> None:
    """Initialize all physical NVIDIA SASS register banks.

    Args:
        max_gprs: Maximum thread GPR count (default `255`).
        max_ugprs: Maximum warp Uniform GPR count (default `63`).
    """
    self.gpr: GenericRegisterAllocator[NvidiaSassRegister] = GenericRegisterAllocator(
      max_gprs,
      lambda idx: NvidiaSassRegister(name=f"R{idx}"),
      reserved_ids=SASS_SYSTEM_RESERVED_GPRS,
    )
    self.ugpr: GenericRegisterAllocator[NvidiaSassRegister] = GenericRegisterAllocator(
      max_ugprs,
      lambda idx: NvidiaSassRegister(name=f"UR{idx}"),
      reserved_ids=SASS_SYSTEM_RESERVED_UGPRS,
    )
    self.pred: GenericRegisterAllocator[NvidiaSassPredicate] = GenericRegisterAllocator(
      MAX_SASS_PREDS,
      lambda idx: NvidiaSassPredicate(name=f"P{idx}"),
    )
    self.upred: GenericRegisterAllocator[NvidiaSassPredicate] = GenericRegisterAllocator(
      MAX_SASS_PREDS,
      lambda idx: NvidiaSassPredicate(name=f"UP{idx}"),
    )
    self.barrier: GenericRegisterAllocator[NvidiaSassRegister] = GenericRegisterAllocator(
      MAX_SASS_BARRIERS,
      lambda idx: NvidiaSassRegister(name=f"B{idx}"),
    )
    self.tmem: GenericRegisterAllocator[NvidiaSassRegister] = GenericRegisterAllocator(
      MAX_SASS_TMEM_COLS,
      lambda idx: NvidiaSassRegister(name=f"TMEM{idx}"),
    )

  @property
  def used_gpr_count(self) -> int:
    """Return physical thread GPR count required by `.cubin` `EIATTR_REGCOUNT` (minimum `4` when active).

    Returns:
        Physical GPR high-water count aligned up to an even boundary.
    """
    raw = max(4, self.gpr.peak_allocated_count)
    return raw + (raw % 2)

  @property
  def used_barrier_count(self) -> int:
    """Return physical CTA barrier count (`0..16`) for `.text.<kernel>` `sh_flags`.

    Returns:
        Allocated hardware barrier count.
    """
    return self.barrier.peak_allocated_count

  def get_register(self, var_name: str) -> NvidiaSassRegister:
    """Allocate or retrieve a 32-bit thread GPR (`R{idx}`) for `var_name`.

    Args:
        var_name: Symbolic variable or node identifier.

    Returns:
        Allocated `NvidiaSassRegister`.
    """
    return self.gpr.get_register(var_name)

  def allocate_temp(self) -> NvidiaSassRegister:
    """Allocate a temporary 32-bit thread GPR (`R{idx}`).

    Returns:
        Temporary `NvidiaSassRegister`.
    """
    return self.gpr.allocate_temp()

  def allocate_aligned_temp(self, width: int = 2) -> tuple[NvidiaSassRegister, ...]:
    """Allocate a `width`-aligned temporary GPR tuple (`width=2` pair or `width=4` quad).

    Args:
        width: Alignment and tuple width (`1`, `2`, or `4`).

    Returns:
        Tuple of `width` contiguous `NvidiaSassRegister` nodes.
    """
    return self.gpr.allocate_aligned_temp(width=width)

  def get_aligned_block(self, var_name: str, width: int = 2) -> tuple[NvidiaSassRegister, ...]:
    """Allocate or retrieve a named `width`-aligned GPR tuple (`R_{2k}:R_{2k+1}` or quad).

    Args:
        var_name: Symbolic pointer or fragment identifier.
        width: Alignment and tuple width (`1`, `2`, or `4`).

    Returns:
        Tuple of `width` contiguous `NvidiaSassRegister` nodes.
    """
    return self.gpr.get_aligned_block(var_name, width=width)

  def get_uniform_pair(self, var_name: str) -> tuple[NvidiaSassRegister, NvidiaSassRegister]:
    """Allocate or retrieve an even-aligned 64-bit Uniform GPR pair `(UR_{2k}, UR_{2k+1})`.

    Args:
        var_name: Kernel parameter or TMA descriptor identifier.

    Returns:
        Even-aligned pair `(ur_lo, ur_hi)` suitable for `ULDC.64`.
    """
    pair = self.ugpr.get_aligned_block(var_name, width=2)
    return (pair[0], pair[1])

  @contextlib.contextmanager
  def temp_scope(self) -> typing.Iterator[None]:
    """Recycle all temporary allocations across GPR, UGPR, Predicate, Barrier, and TMEM banks.

    Yields:
        `None` while scoped temporaries are active.
    """
    with (
      self.gpr.temp_scope(),
      self.ugpr.temp_scope(),
      self.pred.temp_scope(),
      self.upred.temp_scope(),
      self.barrier.temp_scope(),
      self.tmem.temp_scope(),
    ):
      yield

  def reset(self) -> None:
    """Reset all 6 physical register banks."""
    self.gpr.reset()
    self.ugpr.reset()
    self.pred.reset()
    self.upred.reset()
    self.barrier.reset()
    self.tmem.reset()

  def build_liveness(self, graph: LogicalGraph) -> None:
    """Build reference-count liveness on the primary GPR allocator.

    Args:
        graph: Source `LogicalGraph`.
    """
    self.gpr.build_liveness(graph)

  def record_usage(self, var_name: str) -> None:
    """Record consumption of `var_name` on the primary GPR allocator.

    Args:
        var_name: Consumed source node identifier.
    """
    self.gpr.record_usage(var_name)
