"""RDNA Register Allocators, Middle-End Synthesizer, and Backend Re-Export (`gfx1030` - `gfx1200`).

Lowers `ProvenGraph[AcyclicSortedPhase]` into hardware-legal AMD RDNA CST nodes,
canonicalizing non-existent or legacy opcodes (`v_abs_f32` -> `v_and_b32 0x7fffffff`,
unary `v_sub_f32` -> `v_xor_b32 0x80000000`, `v_add_u32` -> `v_add_nc_u32`, `v_mac_f32` ->
`v_fmac_f32`), enforcing VOP2 `vsrc1` VGPR operand placement, and injecting `gfx_arch`
into Wave32 DPP, convolution, and WMMA Matrix Core macro expansions.
"""

from __future__ import annotations

import contextlib
import typing
import uuid

import libcst as cst
from ml_switcheroo_ir import AttributeValue, Ok
from typing_extensions import override

import ml_switcheroo.core.compiler.backends.rdna.macros as rdna_macros
from ml_switcheroo.core.compiler.backends.rdna.allocator import RdnaMultiBankAllocator
from ml_switcheroo.core.compiler.backends.rdna.arch_profiles import (
  resolve_rdna_instruction_spec,
  verify_canonical_rdna_instruction,
)
from ml_switcheroo.core.compiler.backends.rdna.backend import RdnaBackend as RdnaBackend
from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaAGPR,
  RdnaComment,
  RdnaDualInstruction,
  RdnaImmediate,
  RdnaInstruction,
  RdnaLabel,
  RdnaMemory,
  RdnaMetadataBlock,
  RdnaModifier,
  RdnaNode,
  RdnaSGPR,
  RdnaSpecialReg,
  RdnaVGPR,
)
from ml_switcheroo.core.compiler.frontends.rdna.parser import _SPECIAL_REG_IDENTIFIERS, RdnaParser
from ml_switcheroo.core.compiler.isa.allocator import GenericRegisterAllocator
from ml_switcheroo.core.compiler.isa.cst import (
  IsaComment,
  IsaImmediate,
  IsaInstruction,
  IsaLabel,
  IsaNode,
)
from ml_switcheroo.core.compiler.isa.synthesizer import IsaSynthesizer, MacroExpansionCallable
from ml_switcheroo.core.rewriter.context import SemanticsProtocol
from ml_switcheroo.exceptions import SyntaxParseError

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager

MAX_VGPR = 256
MAX_SGPR = 106
RDNA_RESERVED_SGPR_IDS: frozenset[int] = frozenset({0, 1})

_INLINE_RDNA_ALU_MACROS: dict[str, str] = {
  "abs": "v_abs_f32",
  "neg": "v_neg_f32",
  "negative": "v_neg_f32",
}

_BINARY_VOP2_OPCODES: frozenset[str] = frozenset(
  {
    "v_add_f32",
    "v_sub_f32",
    "v_mul_f32",
    "v_max_f32",
    "v_min_f32",
    "v_max_num_f32",
    "v_min_num_f32",
    "v_and_b32",
    "v_or_b32",
    "v_xor_b32",
    "v_add_nc_u32",
    "v_sub_nc_u32",
  }
)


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


def _register_upgraded_rdna_macros(
  registry: dict[str, MacroExpansionCallable[RdnaVGPR, RdnaNode]],
) -> None:
  """Bind upgraded RDNA macro expanders into `registry`.

  Args:
      registry: Mutable macro lookup table on `RdnaSynthesizer`.
  """
  upgrades: tuple[tuple[tuple[str, ...], MacroExpansionCallable[RdnaVGPR, RdnaNode]], ...] = (
    (("ReLU", "relu"), rdna_macros.expand_relu),
    (("LeakyReLU", "leaky_relu"), rdna_macros.expand_leakyrelu),
    (("Sigmoid", "sigmoid"), rdna_macros.expand_sigmoid),
    (("SiLU", "silu", "Swish", "swish"), rdna_macros.expand_silu),
    (("Tanh", "tanh"), rdna_macros.expand_tanh),
    (("GELU", "gelu"), rdna_macros.expand_gelu),
    (("Softmax", "softmax"), rdna_macros.expand_softmax),
    (("LayerNorm", "layernorm"), rdna_macros.expand_layernorm),
    (("RMSNorm", "rmsnorm"), rdna_macros.expand_rmsnorm),
    (("BatchNorm", "BatchNorm2d", "batchnorm"), rdna_macros.expand_batchnorm),
    (("Mean", "mean"), rdna_macros.expand_mean),
    (("Sum", "sum"), rdna_macros.expand_sum),
    (("Conv1d", "conv1d"), rdna_macros.expand_conv1d),
    (("Conv2d", "conv2d"), rdna_macros.expand_conv2d),
    (("Conv3d", "conv3d"), rdna_macros.expand_conv3d),
    (("DepthwiseConv2d", "depthwise_conv2d"), rdna_macros.expand_depthwiseconv2d),
    (("AvgPool2d", "avg_pool2d"), rdna_macros.expand_avgpool2d),
    (("MaxPool2d", "max_pool2d"), rdna_macros.expand_maxpool2d),
    (("Linear", "linear"), rdna_macros.expand_linear),
    (("Flatten", "flatten"), rdna_macros.expand_flatten),
    (("Reshape", "reshape"), rdna_macros.expand_reshape),
  )
  for keys, expander in upgrades:
    for key in keys:
      registry[key] = expander


class RdnaSynthesizer(IsaSynthesizer[RdnaNode, RdnaVGPR]):
  """Bidirectional middle-end synthesizer for AMD RDNA ISA (`gfx1030` - `gfx1200`).

  Attributes:
      TARGET_NAME: Target dialect identifier (`'rdna'`).
      ORPHAN_PREFIX: Dialect prefix used by `RdnaLifter` for raw RDNA instructions (`'rdna'`).
      COMMENT_CLS: Comment CST class (`RdnaComment`).
      INSTRUCTION_CLS: Instruction CST class (`RdnaInstruction`).
      LABEL_CLS: Label CST class (`RdnaLabel`).
      IMMEDIATE_CLS: Immediate CST class (`RdnaImmediate`).
      LABEL_COMMENT_PREFIX: Prefix used when lifting labels to Python comments.
      EMIT_BEGIN_END_COMMENTS_IN_PY: Whether `BEGIN`/`END` block comments emit in Python lifting.
      target_arch: Active target GFX microarchitecture (`'gfx1030'`, `'gfx1100'`, `'gfx1150'`, `'gfx1200'`).
      multi_allocator: Multi-bank aligned VGPR/SGPR/AGPR/LDS allocator (`RdnaMultiBankAllocator`).
      dual_allocator: Legacy dual-pool allocator retained for backward compatibility.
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
    target_arch: str = "gfx1030",
  ) -> None:
    """Initialize the RDNA synthesizer with an `RdnaMultiBankAllocator` and RDNA macros.

    Args:
        semantics: ``SemanticsManager`` instance used to resolve RDNA operation variants.
        macros_yaml_path: Optional override YAML macro registry path for testing.
        macros_json_path: Optional override JSON macro registry path for testing.
        target_arch: Target AMD RDNA GFX microarchitecture (default `'gfx1030'`).
    """
    if semantics is None:
      from ml_switcheroo.semantics.manager import SemanticsManager

      semantics = SemanticsManager()

    self.target_arch: str = target_arch
    self.multi_allocator: RdnaMultiBankAllocator = RdnaMultiBankAllocator(MAX_VGPR, MAX_SGPR)
    self.dual_allocator: RdnaDualRegisterAllocator = RdnaDualRegisterAllocator(MAX_VGPR, MAX_SGPR)

    super().__init__(
      semantics=semantics,
      allocator=self.multi_allocator,
      macros_yaml_path=macros_yaml_path,
      macros_json_path=macros_json_path,
      macro_module=rdna_macros,
      manifest_name="rdna_macros",
    )
    if not macros_yaml_path and not macros_json_path and self.macro_registry:
      _register_upgraded_rdna_macros(self.macro_registry)

  @override
  def _invoke_macro_expander(
    self,
    expander: MacroExpansionCallable[RdnaVGPR, RdnaNode],
    node_id: str,
    node_attrs: typing.Mapping[str, AttributeValue],
    input_regs: typing.Sequence[RdnaVGPR],
  ) -> list[RdnaNode]:
    """Invoke an RDNA macro expander with `gfx_arch` defaulted from `self.target_arch`.

    Args:
        expander: Macro expansion callable.
        node_id: Logical node identifier.
        node_attrs: Logical node attributes dictionary.
        input_regs: Resolved incoming source register operands.

    Returns:
        List of synthesized `RdnaNode` elements.
    """
    merged_attrs: dict[str, AttributeValue] = {"gfx_arch": self.target_arch, **dict(node_attrs)}
    return super()._invoke_macro_expander(expander, node_id, merged_attrs, input_regs)

  def _try_restore_orphan_operands(
    self,
    opcode: str,
    node_attrs: typing.Mapping[str, AttributeValue],
  ) -> list[RdnaNode] | None:
    """Rehydrate original operands for lifted `rdna.<op>` orphan nodes carrying `arg_0..arg_k` metadata.

    Args:
        opcode: Raw RDNA opcode string.
        node_attrs: Node attribute mapping potentially carrying `arg_0`, `arg_1`, etc.

    Returns:
        Single-element list containing the rehydrated `RdnaInstruction`, or `None`.
    """
    raw_tokens: list[str] = []
    idx = 0
    while f"arg_{idx}" in node_attrs:
      raw_tokens.append(str(node_attrs[f"arg_{idx}"]).strip().lstrip(",").strip().strip("'\""))
      idx += 1
    arg_tokens = [tok for tok in raw_tokens if tok]
    if not arg_tokens:
      return None
    low_op = opcode.strip().lower()
    if low_op in ("v_abs_f32", "v_neg_f32", "v_add_u32", "v_mac_f32"):
      return None
    sep = " " if low_op in ("s_waitcnt", "s_delay_alu") else ", "
    line = f"{opcode} {sep.join(arg_tokens)}"
    try:
      parsed = RdnaParser(line).parse()
    except SyntaxParseError:
      return None
    insts = [s for s in parsed.statements if isinstance(s, RdnaInstruction)]
    if len(insts) != 1:
      return None
    cand = insts[0]
    clean_ops = [op.model_copy(update={"leading_trivia": [], "trailing_trivia": []}) for op in cand.operands]
    clean_mods = [m.model_copy(update={"leading_trivia": [], "trailing_trivia": []}) for m in cand.modifiers]
    spec, _, _ = resolve_rdna_instruction_spec(cand.opcode)
    if spec is None or spec.pipe != "BRANCH":
      for op_item in clean_ops:
        is_valid_special = isinstance(op_item, RdnaSpecialReg) and (
          op_item.name.lower() in _SPECIAL_REG_IDENTIFIERS or op_item.name.lower().startswith("ttmp")
        )
        is_rdna_reg_or_val = isinstance(
          op_item,
          (RdnaVGPR, RdnaSGPR, RdnaAGPR, RdnaImmediate, RdnaMemory, RdnaModifier),
        )
        if not (is_rdna_reg_or_val or is_valid_special):
          return None
    if spec is not None:
      op_strs = [op.to_text().strip() for op in clean_ops]
      mod_strs = [m.to_text().strip() for m in clean_mods]
      if not isinstance(verify_canonical_rdna_instruction(cand.opcode, op_strs, mod_strs, gfx_arch=self.target_arch), Ok):
        return None
    return [RdnaInstruction(opcode=cand.opcode, operands=clean_ops, modifiers=clean_mods)]

  def _legalize_rdna_alu(
    self,
    opcode: str,
    node_id: str,
    input_regs: typing.Sequence[RdnaVGPR],
  ) -> list[RdnaNode] | None:
    """Canonicalize non-existent/legacy RDNA opcodes and enforce VOP2 `vsrc1` VGPR placement.

    Args:
        opcode: Candidate RDNA opcode string.
        node_id: Logical node identifier for destination VGPR allocation.
        input_regs: Incoming source VGPR operands.

    Returns:
        Single-element list of hardware-legal `RdnaInstruction` if rewritten, else `None`.
    """
    low = opcode.strip().lower()
    v_dst = RdnaVGPR(index=self.allocator.get_register(node_id).index, count=1)
    v_a = RdnaVGPR(index=input_regs[0].index, count=1) if input_regs else RdnaVGPR(index=4, count=1)

    if low == "v_abs_f32":
      return [
        RdnaInstruction(
          opcode="v_and_b32",
          operands=[v_dst, RdnaImmediate(value=0x7FFFFFFF, is_hex=True), v_a],
        )
      ]
    if low == "v_neg_f32" or (low == "v_sub_f32" and len(input_regs) <= 1):
      return [
        RdnaInstruction(
          opcode="v_xor_b32",
          operands=[v_dst, RdnaImmediate(value=0x80000000, is_hex=True), v_a],
        )
      ]
    if low == "v_add_u32":
      v_b = RdnaVGPR(index=input_regs[1].index, count=1) if len(input_regs) > 1 else v_a
      return [RdnaInstruction(opcode="v_add_nc_u32", operands=[v_dst, v_a, v_b])]
    if low == "v_mac_f32":
      v_b_m = RdnaVGPR(index=input_regs[1].index, count=1) if len(input_regs) > 1 else v_a
      return [RdnaInstruction(opcode="v_fmac_f32", operands=[v_dst, v_a, v_b_m])]

    eff_op = low
    if self.target_arch == "gfx1200" and low in ("v_max_f32", "v_min_f32"):
      eff_op = "v_max_num_f32" if low == "v_max_f32" else "v_min_num_f32"

    if eff_op in _BINARY_VOP2_OPCODES:
      if len(input_regs) < 2:
        pad = RdnaImmediate(value=1.0) if eff_op == "v_mul_f32" else RdnaImmediate(value=0)
        return [RdnaInstruction(opcode=eff_op, operands=[v_dst, pad, v_a])]
      if eff_op != low:
        v_b2 = RdnaVGPR(index=input_regs[1].index, count=1)
        return [RdnaInstruction(opcode=eff_op, operands=[v_dst, v_a, v_b2])]

    return None

  @override
  def _handle_custom_opcode(
    self,
    opcode: str,
    node_id: str,
    node_attrs: typing.Mapping[str, AttributeValue],
    input_regs: typing.Sequence[RdnaVGPR] = (),
  ) -> list[RdnaNode] | None:
    """Handle RDNA ``Macro.<Name>`` directives, orphan rehydration, and pseudo-ALU canonicalization.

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
      inline_alu = _INLINE_RDNA_ALU_MACROS.get(clean_macro.lower())
      if inline_alu is not None:
        return self._legalize_rdna_alu(inline_alu, node_id, input_regs)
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

    if not input_regs and "arg_0" not in node_attrs and opcode.strip().lower() in ("s_endpgm", "s_barrier"):
      return [RdnaInstruction(opcode=opcode.strip().lower(), operands=[])]

    if not input_regs and "arg_0" in node_attrs:
      restored = self._try_restore_orphan_operands(opcode, node_attrs)
      if restored is not None:
        _ = self.allocator.get_register(node_id)
        return restored

    return self._legalize_rdna_alu(opcode, node_id, input_regs)

  @override
  def to_python(self, isa_nodes: typing.Sequence[IsaNode]) -> cst.Module:
    """Convert a sequence of RDNA CST nodes (unpacking VOPD `RdnaDualInstruction`) into LibCST Python.

    Args:
        isa_nodes: Sequence of RDNA CST nodes.

    Returns:
        Constructed LibCST `Module`.
    """
    flattened: list[IsaNode] = []
    for node in isa_nodes:
      if isinstance(node, RdnaDualInstruction):
        flattened.append(node.op_x)
        flattened.append(node.op_y)
      elif not isinstance(node, RdnaMetadataBlock):
        flattened.append(node)
    return super().to_python(flattened)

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

    low_op = inst.opcode.lower()
    is_no_dest = (
      "store" in low_op
      or "write" in low_op
      or "branch" in low_op
      or low_op.startswith(("s_wait", "s_cmp_", "s_nop", "s_delay_alu", "s_barrier", "s_endpgm"))
    )

    dest: IsaNode | None = None
    srcs: list[IsaNode] = []

    if is_no_dest:
      srcs = list(inst.operands)
    else:
      dest = inst.operands[0]
      srcs = list(inst.operands[1:])

    arg_nodes = [cst.Arg(value=self._convert_operand_to_py(op)) for op in srcs]
    call = self._make_call(inst.opcode, arg_nodes)

    if dest and isinstance(dest, (RdnaVGPR, RdnaSGPR)):
      target_name = str(dest).strip()
      clean_target = target_name.replace("[", "_").replace("]", "").replace(":", "_")
      assign = cst.Assign(targets=[cst.AssignTarget(target=cst.Name(clean_target))], value=call)
      return cst.SimpleStatementLine(body=[assign])
    return cst.SimpleStatementLine(body=[cst.Expr(value=call)])
