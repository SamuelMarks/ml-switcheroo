"""RDNA Dual-Pool Register Allocator, Synthesizer, and AMDHSA Backend."""

import contextlib
import typing
import uuid

import libcst as cst
from ml_switcheroo_ir import AttributeValue
from typing_extensions import override

import ml_switcheroo.core.compiler.backends.rdna.macros as rdna_macros
from ml_switcheroo.core.compiler.backend import CompilerBackend
from ml_switcheroo.core.compiler.backends.rdna.emitter import RdnaEmitter
from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaComment,
  RdnaImmediate,
  RdnaInstruction,
  RdnaLabel,
  RdnaNode,
  RdnaSGPR,
  RdnaVGPR,
)
from ml_switcheroo.core.compiler.ir import AcyclicSortedPhase, ProvenGraph
from ml_switcheroo.core.compiler.isa.allocator import GenericRegisterAllocator
from ml_switcheroo.core.compiler.isa.cst import (
  IsaComment,
  IsaImmediate,
  IsaInstruction,
  IsaLabel,
  IsaNode,
)
from ml_switcheroo.core.compiler.isa.synthesizer import IsaSynthesizer
from ml_switcheroo.core.rewriter.context import SemanticsProtocol

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager

MAX_VGPR = 256
MAX_SGPR = 106
RDNA_RESERVED_SGPR_IDS: frozenset[int] = frozenset({0, 1})


class RdnaDualRegisterAllocator(GenericRegisterAllocator[RdnaVGPR]):
  """Dual-pool register allocator managing RDNA VGPRs (32-bit + even 64-bit pairs) and SGPRs.

  Attributes:
      scalar_allocator: Dedicated SGPR allocator reserving ``s[0:1]`` for AMDHSA kernarg pointer.
      peak_vgpr_count: High-water VGPR count observed during kernel synthesis.
      peak_sgpr_count: High-water SGPR count observed during kernel synthesis.
  """

  def __init__(
    self,
    max_vgprs: int = MAX_VGPR,
    max_sgprs: int = MAX_SGPR,
  ) -> None:
    """Initialize dual VGPR and SGPR register pools.

    Args:
        max_vgprs: Total physical VGPR count (default: 256).
        max_sgprs: Total physical SGPR count (default: 106).
    """
    super().__init__(
      max_vgprs,
      lambda idx: RdnaVGPR(index=idx),
    )
    self.scalar_allocator: GenericRegisterAllocator[RdnaSGPR] = GenericRegisterAllocator(
      max_sgprs,
      lambda idx: RdnaSGPR(index=idx),
      reserved_ids=RDNA_RESERVED_SGPR_IDS,
    )
    self._temp_pair_vars: list[tuple[str, str]] = []
    self.peak_vgpr_count: int = 1
    self.peak_sgpr_count: int = 2

  def _record_vgpr_idx(self, idx: int, count: int = 1) -> None:
    """Update ``peak_vgpr_count`` high-water mark.

    Args:
        idx: Starting VGPR index.
        count: Number of consecutive VGPRs occupied.
    """
    if idx + count > self.peak_vgpr_count:
      self.peak_vgpr_count = idx + count

  def _record_sgpr_idx(self, idx: int, count: int = 1) -> None:
    """Update ``peak_sgpr_count`` high-water mark.

    Args:
        idx: Starting SGPR index.
        count: Number of consecutive SGPRs occupied.
    """
    if idx + count > self.peak_sgpr_count:
      self.peak_sgpr_count = idx + count

  @override
  def get_register(self, var_name: str) -> RdnaVGPR:
    """Allocate or retrieve a 32-bit VGPR for ``var_name``.

    Args:
        var_name: Symbolic variable identifier.

    Returns:
        Allocated ``RdnaVGPR`` node.
    """
    reg = super().get_register(var_name)
    self._record_vgpr_idx(reg.index, reg.count)
    return reg

  def get_scalar_register(self, var_name: str) -> RdnaSGPR:
    """Allocate or retrieve a 32-bit SGPR for ``var_name``.

    Args:
        var_name: Symbolic scalar variable identifier.

    Returns:
        Allocated ``RdnaSGPR`` node.
    """
    reg = self.scalar_allocator.get_register(var_name)
    self._record_sgpr_idx(reg.index, reg.count)
    return reg

  def allocate_scalar_temp(self) -> RdnaSGPR:
    """Allocate a scoped temporary SGPR for SALU loop counters and byte stride math.

    Returns:
        Allocated ``RdnaSGPR`` node.
    """
    reg = self.scalar_allocator.allocate_temp()
    self._record_sgpr_idx(reg.index, reg.count)
    return reg

  def allocate_addr_pair(self) -> RdnaVGPR:
    """Allocate an even-aligned 64-bit VGPR pair ``v[2k:2k+1]`` for global memory addressing.

    Returns:
        ``RdnaVGPR(index=2k, count=2)`` representing a 64-bit flat/global address pair.

    Raises:
        ValueError: If no contiguous even-aligned ``(2k, 2k+1)`` VGPR pair is available.
    """
    pool_set = set(self._free_pool)
    chosen_even: int | None = None
    for candidate in sorted(pool_set):
      if candidate % 2 == 0 and (candidate + 1) in pool_set:
        chosen_even = candidate
        break
    if chosen_even is None:
      raise ValueError("Register overflow! No contiguous even-aligned 64-bit VGPR pair available.")

    self._free_pool.remove(chosen_even)
    self._free_pool.remove(chosen_even + 1)
    uid = uuid.uuid4().hex[:8]
    lo_var = f"__addr_lo_{uid}__"
    hi_var = f"__addr_hi_{uid}__"
    self._var_to_reg_id[lo_var] = chosen_even
    self._var_to_reg_id[hi_var] = chosen_even + 1
    self._temp_pair_vars.append((lo_var, hi_var))
    self._record_vgpr_idx(chosen_even, 2)
    return RdnaVGPR(index=chosen_even, count=2)

  @override
  @contextlib.contextmanager
  def temp_scope(self) -> typing.Iterator[None]:
    """Recycle temporary VGPRs, 64-bit VGPR address pairs, and temporary SGPRs on scope exit.

    Yields:
        ``None`` while temporary allocations are tracked.
    """
    pair_depth = len(self._temp_pair_vars)
    with super().temp_scope(), self.scalar_allocator.temp_scope():
      try:
        yield
      finally:
        while len(self._temp_pair_vars) > pair_depth:
          lo_var, hi_var = self._temp_pair_vars.pop()
          self.free_register(lo_var)
          self.free_register(hi_var)

  @override
  def reset(self) -> None:
    """Reset both VGPR and SGPR register pools and peak counters."""
    super().reset()
    self.scalar_allocator.reset()
    self._temp_pair_vars.clear()
    self.peak_vgpr_count = 1
    self.peak_sgpr_count = 2


class RdnaSynthesizer(IsaSynthesizer[RdnaNode, RdnaVGPR]):
  """Bidirectional transpiler component for RDNA ISA.

  Attributes:
      TARGET_NAME: The target name (`str`).
      ORPHAN_PREFIX: Dialect prefix used by `RdnaLifter` for raw RDNA instructions (`str`).
      COMMENT_CLS: The comment cls (`type[RdnaComment]`).
      INSTRUCTION_CLS: The instruction cls (`type[RdnaInstruction]`).
      LABEL_CLS: The label cls (`type[RdnaLabel]`).
      IMMEDIATE_CLS: The immediate cls (`type[RdnaImmediate]`).
      LABEL_COMMENT_PREFIX: The label comment prefix (`str`).
      EMIT_BEGIN_END_COMMENTS_IN_PY: The emit begin end comments in py (`bool`).
      dual_allocator: Dual VGPR + SGPR allocator instance (`RdnaDualRegisterAllocator`).
  """

  TARGET_NAME: str = "rdna"
  ORPHAN_PREFIX: str = "rdna"
  COMMENT_CLS: type[IsaComment] = RdnaComment
  INSTRUCTION_CLS: type[IsaInstruction] = RdnaInstruction
  LABEL_CLS: type[IsaLabel] = RdnaLabel
  IMMEDIATE_CLS: type[IsaImmediate] = RdnaImmediate
  LABEL_COMMENT_PREFIX: str = "RdnaLabel"
  EMIT_BEGIN_END_COMMENTS_IN_PY: bool = False

  def __init__(
    self,
    semantics: "SemanticsManager | SemanticsProtocol | None" = None,
    *,
    macros_yaml_path: str = "",
    macros_json_path: str = "",
  ) -> None:
    """Initialize the RDNA synthesizer with an ``RdnaDualRegisterAllocator`` and RDNA macros.

    Args:
        semantics: ``SemanticsManager`` instance used to resolve RDNA operation variants.
        macros_yaml_path: Optional override YAML macro registry path for testing.
        macros_json_path: Optional override JSON macro registry path for testing.
    """
    if semantics is None:
      from ml_switcheroo.semantics.manager import SemanticsManager

      semantics = SemanticsManager()

    self.dual_allocator = RdnaDualRegisterAllocator(MAX_VGPR, MAX_SGPR)

    super().__init__(
      semantics=semantics,
      allocator=self.dual_allocator,
      macros_yaml_path=macros_yaml_path,
      macros_json_path=macros_json_path,
      macro_module=rdna_macros,
      manifest_name="rdna_macros",
    )

  @override
  def _handle_custom_opcode(
    self,
    opcode: str,
    node_id: str,
    node_attrs: typing.Mapping[str, AttributeValue],
    input_regs: typing.Sequence[RdnaVGPR] = (),
  ) -> list[RdnaNode] | None:
    """Handle RDNA ``; Macro.<Name>`` directives and comment-prefixed opcodes.

    Args:
        opcode: Resolved RDNA opcode string.
        node_id: Logical node identifier.
        node_attrs: Logical node attributes dictionary.
        input_regs: Resolved incoming source register operands.

    Returns:
        List of emitted ``RdnaNode`` instances if handled, or ``None`` for standard ALU instructions.
    """
    clean_macro: str | None = None
    if opcode.startswith("; Macro."):
      clean_macro = opcode[len("; Macro.") :].strip()
    elif opcode.startswith("Macro."):
      clean_macro = opcode[len("Macro.") :].strip()

    if clean_macro:
      expander = self.macro_registry.get(clean_macro) or self.macro_registry.get(clean_macro.lower())
      if expander is not None:
        return self._invoke_macro_expander(expander, node_id, node_attrs, input_regs)
      out_macro: list[RdnaNode] = [RdnaComment(text=f"BEGIN {clean_macro} ({node_id})")]
      self._emit_unmapped_escape_hatch(out_macro, clean_macro, node_id)
      out_macro.append(RdnaComment(text=f"END {clean_macro} ({node_id})"))
      return out_macro

    if opcode.startswith(";"):
      out_cmt: list[RdnaNode] = []
      self._emit_unmapped_escape_hatch(out_cmt, opcode, node_id)
      return out_cmt

    return None

  @override
  def _convert_instruction_to_py(self, inst: IsaInstruction) -> cst.SimpleStatementLine:
    """Convert RDNA instruction to Python AST.

    Args:
        inst: The RDNA Instruction.

    Returns:
        A CST statement.
    """
    if not inst.operands:
      call = self._make_call(inst.opcode, [])
      return cst.SimpleStatementLine(body=[cst.Expr(value=call)])

    is_store = "store" in inst.opcode
    is_branch = "branch" in inst.opcode

    dest: IsaNode | None = None
    srcs: list[IsaNode] = []

    if is_store or is_branch:
      srcs = list(inst.operands)
    else:
      dest = inst.operands[0]
      srcs = list(inst.operands[1:])

    arg_nodes = [cst.Arg(value=self._convert_operand_to_py(op)) for op in srcs]
    call = self._make_call(inst.opcode, arg_nodes)

    if dest and isinstance(dest, (RdnaVGPR, RdnaSGPR)):
      target_name = str(dest)
      clean_target = target_name.replace("[", "_").replace("]", "").replace(":", "_")
      assign = cst.Assign(targets=[cst.AssignTarget(target=cst.Name(clean_target))], value=call)
      return cst.SimpleStatementLine(body=[assign])
    return cst.SimpleStatementLine(body=[cst.Expr(value=call)])


class RdnaBackend(CompilerBackend):
  """Compiler Backend implementation for AMD RDNA with AMDHSA kernel descriptors."""

  def __init__(self, semantics: "SemanticsManager | None" = None) -> None:
    """Initialize RDNA Backend.

    Args:
        semantics: Optional SemanticsManager.
    """
    if semantics is None:
      from ml_switcheroo.semantics.manager import SemanticsManager

      semantics = SemanticsManager()

    self.synthesizer = RdnaSynthesizer(semantics)
    self.emitter = RdnaEmitter()
    self.target_arch = "gfx1030"

  @override
  def configure_emission(self, *, emit_trivia_comments: bool) -> None:
    """Configure trivia comment emission on the underlying RDNA synthesizer.

    Args:
        emit_trivia_comments: Whether non-runtime trivia comments should be emitted.
    """
    self.synthesizer.emit_trivia_comments = emit_trivia_comments

  @override
  def compile_proven(self, proven: ProvenGraph[AcyclicSortedPhase]) -> str:
    """Compile ``ProvenGraph[AcyclicSortedPhase]`` to RDNA AMDHSA Assembly string.

    Args:
        proven: Phantom-typed acyclic graph proof witness.

    Returns:
        str: Emitted RDNA assembly source text.
    """
    header = f"; RDNA Code Generation Initialized (Arch: {self.target_arch})\n"
    if not proven.ordered_nodes:
      return header
    rdna_nodes = self.synthesizer.from_proven_graph(proven)
    body = self.emitter.emit(rdna_nodes)
    vgpr_cnt = max(4, self.synthesizer.dual_allocator.peak_vgpr_count)
    sgpr_cnt = max(4, self.synthesizer.dual_allocator.peak_sgpr_count)
    prologue = (
      f"{header}"
      f'.amdgcn_target "amdgcn-amd-amdhsa--{self.target_arch}"\n'
      f".text\n"
      f".globl switcheroo_kernel\n"
      f"switcheroo_kernel:\n"
    )
    epilogue = (
      "    s_endpgm\n"
      ".amdhsa_kernel switcheroo_kernel\n"
      f"    .amdhsa_next_free_vgpr {vgpr_cnt}\n"
      f"    .amdhsa_next_free_sgpr {sgpr_cnt}\n"
      ".end_amdhsa_kernel\n"
    )
    return prologue + body + epilogue
