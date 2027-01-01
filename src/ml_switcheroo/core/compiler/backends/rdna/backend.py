"""Tier-3 AMD RDNA Compiler Backend (`gfx1030`, `gfx1100`, `gfx1150`, `gfx1200`).

Orchestrates the end-to-end AMDHSA Code Object v5 hardware compilation pipeline:

1. `s[0:1]` kernarg segment ABI planning and Wave32 `s_and_saveexec_b32` bounds prologue.
2. Scalar `s_load_*` + SGPR-base `global_load_*` / 64-bit `v[2m:2m+1]` input pointer marshaling.
3. Hardware-legal VALU, Wave32 DPP butterfly reduction, 64-bit carry convolution, and WMMA v1/v2 synthesis.
4. Global VRAM `global_store_*` output writeback epilogue and `.L_amdhsa_exit: s_endpgm`.
5. Static CFG `BoundedLattice` `s_waitcnt` / `s_wait_*cnt` + `s_delay_alu` + optional VOPD scheduling.
6. Compile-time instruction legality (`verify_rdna_node`) and queue hazard simulation (`verify_rdna_schedule_hazard_free`).
7. Textual `llvm-mc`-assemblable AMDHSA emission (`compile_proven`) AND standalone ELF64 `.hsaco`
   binary generation (`compile_hsaco`).
"""

from __future__ import annotations

import typing

from ml_switcheroo_ir import Err, Ok, Result
from typing_extensions import override

if typing.TYPE_CHECKING:
  from ml_ecosystem_snapshots.grounding.models import GroundingReport

  from ml_switcheroo.core.compiler.backends.rdna.synthesizer import RdnaSynthesizer
  from ml_switcheroo.semantics.manager import SemanticsManager

from ml_switcheroo.core.compiler.backend import CompilerBackend
from ml_switcheroo.core.compiler.backends.rdna.abi import (
  RdnaKernelAbiPlan,
  build_amdgpu_metadata_block,
  build_amdhsa_kernel_descriptor_block,
  emit_amdhsa_input_loads,
  emit_amdhsa_output_epilogue,
  emit_amdhsa_prologue,
  plan_rdna_kernel_abi,
)
from ml_switcheroo.core.compiler.backends.rdna.arch_profiles import (
  GFX_ARCH_PROFILES,
  GfxArchProfileSpec,
  get_gfx_arch_profile,
  verify_canonical_rdna_instruction,
  verify_rdna_node,
)
from ml_switcheroo.core.compiler.backends.rdna.emitter import RdnaEmitter
from ml_switcheroo.core.compiler.backends.rdna.hsaco import (
  HsacoBuildRequest,
  encode_hsaco,
)
from ml_switcheroo.core.compiler.backends.rdna.scheduler import (
  schedule_rdna_nodes,
  verify_rdna_schedule_hazard_free,
)
from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaComment,
  RdnaDirective,
  RdnaDualInstruction,
  RdnaInstruction,
  RdnaLabel,
  RdnaNode,
  RdnaVGPR,
)
from ml_switcheroo.core.compiler.ir import AcyclicSortedPhase, ProvenGraph
from ml_switcheroo.errors import SwitcherooDomainError

_MEMORY_POINTER_CONSUMER_OPS: frozenset[str] = frozenset(
  {
    "Conv",
    "Conv1d",
    "Conv2D",
    "Conv2d",
    "Conv3D",
    "Conv3d",
    "DepthwiseConv2d",
    "AvgPool2d",
    "MaxPool2d",
    "Linear",
    "Dense",
    "MatMul",
    "matmul",
    "Mean",
    "mean",
    "Sum",
    "sum",
  }
)


class RdnaBackend(CompilerBackend):
  """Tier-3 Compiler Backend for AMD RDNA AMDHSA assembly and standalone ELF64 `.hsaco` binaries.

  Attributes:
      target_arch: Target GFX microarchitecture (`'gfx1030'`, `'gfx1100'`, `'gfx1150'`, `'gfx1200'`).
      apply_vopd: Whether Wave32 VOPD dual-issue packing (`v_dual_* :: v_dual_*`) is enabled on ``gfx1100+``.
      kernel_name: Default AMDHSA kernel symbol name (default `'switcheroo_kernel'`).
      synthesizer: Middle-end `RdnaSynthesizer`.
      emitter: Textual `RdnaEmitter`.
  """

  def __init__(
    self,
    semantics: "SemanticsManager | None" = None,
    *,
    target_arch: str = "gfx1030",
    apply_vopd: bool = False,
    kernel_name: str = "switcheroo_kernel",
  ) -> None:
    """Initialize the `RdnaBackend`.

    Args:
        semantics: Optional `SemanticsManager` instance (lazily constructed when `None`).
        target_arch: Target AMD RDNA GFX architecture (`'gfx1030'`, `'gfx1100'`, `'gfx1150'`, `'gfx1200'`).
        apply_vopd: Whether to enable Wave32 VOPD dual-issue packing on ``gfx1100+``.
        kernel_name: Default ELF/AMDHSA kernel symbol name (`'switcheroo_kernel'`).
    """
    if semantics is None:
      from ml_switcheroo.semantics.manager import SemanticsManager

      semantics = SemanticsManager()

    from ml_switcheroo.core.compiler.backends.rdna.synthesizer import RdnaSynthesizer

    self.target_arch: str = target_arch
    self.apply_vopd: bool = apply_vopd
    self.kernel_name: str = kernel_name
    self.synthesizer: RdnaSynthesizer = RdnaSynthesizer(semantics, target_arch=target_arch)
    self.emitter: RdnaEmitter = RdnaEmitter()

  @override
  def configure_emission(self, *, emit_trivia_comments: bool) -> None:
    """Configure trivia comment emission on the underlying RDNA synthesizer.

    Args:
        emit_trivia_comments: Whether non-runtime trivia comments should be emitted.
    """
    self.synthesizer.emit_trivia_comments = emit_trivia_comments

  def _resolve_profile(self) -> GfxArchProfileSpec:
    """Resolve `self.target_arch` to its `GfxArchProfileSpec` (defaulting to `gfx1030` on unknown tag).

    Returns:
        Matched `GfxArchProfileSpec`.
    """
    res = get_gfx_arch_profile(self.target_arch)
    if isinstance(res, Ok):
      return res.value
    return GFX_ARCH_PROFILES["gfx1030"]

  def _find_pointer_input_ids(self, proven: ProvenGraph[AcyclicSortedPhase]) -> frozenset[str]:
    """Identify `Input` node IDs consumed by loop/tile macros expecting a 64-bit `v[lo:hi]` pointer.

    Args:
        proven: Acyclic proven computation graph.

    Returns:
        Frozenset of `Input` node IDs requiring 64-bit vector pointer materialization.
    """
    ptr_ids: set[str] = set()
    for edge in proven.graph.edges:
      consumer_op = proven.graph.nodes[edge.target].op_type.split(".")[-1]
      if consumer_op.startswith("Lazy") and len(consumer_op) > 4:
        consumer_op = consumer_op[4:]
      if consumer_op in _MEMORY_POINTER_CONSUMER_OPS:
        ptr_ids.add(edge.source)
    return frozenset(ptr_ids)

  @staticmethod
  def _extract_io_vgprs(
    proven: ProvenGraph[AcyclicSortedPhase],
    body_nodes: typing.Sequence[RdnaNode],
  ) -> tuple[dict[str, RdnaVGPR], RdnaVGPR | None]:
    """Recover `Input` node `RdnaVGPR` bindings and the final `Return: v<k>` register from `body_nodes`.

    Args:
        proven: Acyclic proven computation graph.
        body_nodes: Synthesized middle-end body nodes.

    Returns:
        Pair `(input_id_to_vgpr, return_vgpr_or_none)`.
    """
    name_to_ids: dict[str, list[str]] = {}
    for node in proven.ordered_nodes:
      if node.op_type == "Input":
        var_nm = str(node.attributes.get("name", node.id))
        name_to_ids.setdefault(var_nm, []).append(node.id)
        name_to_ids.setdefault(node.id, []).append(node.id)

    in_reg_map: dict[str, RdnaVGPR] = {}
    for b_node in body_nodes:
      if isinstance(b_node, RdnaComment) and b_node.text.startswith("Input ") and "->" in b_node.text:
        lhs, rhs = b_node.text.split("->", 1)
        var_key = lhs[len("Input ") :].strip()
        reg_tok = rhs.strip().split()[0] if rhs.strip() else ""
        if reg_tok.startswith("v") and reg_tok[1:].isdigit():
          vgpr = RdnaVGPR(index=int(reg_tok[1:]))
          for nid in name_to_ids.get(var_key, [var_key]):
            in_reg_map.setdefault(nid, vgpr)

    ret_reg: RdnaVGPR | None = None
    for b_node in reversed(body_nodes):
      if isinstance(b_node, RdnaComment) and b_node.text.startswith("Return:"):
        cand = b_node.text.split(":", 1)[1].strip()
        if cand.startswith("v") and cand[1:].isdigit():
          ret_reg = RdnaVGPR(index=int(cand[1:]))
          break
    if ret_reg is None:
      for b_node in reversed(body_nodes):
        if isinstance(b_node, RdnaInstruction) and b_node.operands and isinstance(b_node.operands[0], RdnaVGPR):
          ret_reg = RdnaVGPR(index=b_node.operands[0].index)
          break

    return in_reg_map, ret_reg

  def _assemble_kernel_pipeline(
    self,
    proven: ProvenGraph[AcyclicSortedPhase],
  ) -> tuple[RdnaKernelAbiPlan, list[RdnaNode], int, int, int]:
    """Assemble the complete scheduled AMDHSA kernel CST stream and physical resource high-water marks.

    Args:
        proven: Acyclic proven computation graph.

    Returns:
        5-tuple `(abi_plan, full_scheduled_nodes, used_vgprs, used_sgprs, lds_bytes)`.
    """
    prof = self._resolve_profile()
    self.synthesizer.target_arch = prof.gfx_arch
    input_map = self.synthesizer._get_input_map(proven.graph)
    eff_kname = self.kernel_name or proven.graph.name or "switcheroo_kernel"
    abi_plan = plan_rdna_kernel_abi(eff_kname, proven.ordered_nodes, input_map, prof)

    body_nodes = list(self.synthesizer.from_proven_graph(proven))
    in_reg_map, ret_reg = self._extract_io_vgprs(proven, body_nodes)
    ptr_in_ids = self._find_pointer_input_ids(proven)

    has_body_insts = any(isinstance(n, (RdnaInstruction, RdnaDualInstruction)) for n in body_nodes)
    kname = abi_plan.kernel_name
    exit_lbl = ".L_amdhsa_exit"

    code_nodes: list[RdnaNode] = []
    next_sgpr = 6
    if has_body_insts or abi_plan.input_params:
      code_nodes.extend(emit_amdhsa_prologue(abi_plan, exit_label_name=exit_lbl))
      in_loads, next_sgpr = emit_amdhsa_input_loads(abi_plan, in_reg_map, ptr_in_ids)
      code_nodes.extend(in_loads)

    code_nodes.extend(body_nodes)

    if ret_reg is not None and abi_plan.output_params:
      first_out = next(iter(abi_plan.output_params.values()))
      code_nodes.extend(emit_amdhsa_output_epilogue(first_out, ret_reg, prof, out_sgpr_base=next_sgpr))
      next_sgpr += 2

    code_nodes.append(RdnaLabel(name=exit_lbl))
    has_trailing_endpgm = any(isinstance(n, RdnaInstruction) and n.opcode.lower() == "s_endpgm" for n in body_nodes[-2:])
    if not has_trailing_endpgm:
      code_nodes.append(RdnaInstruction(opcode="s_endpgm"))

    scheduled_code = schedule_rdna_nodes(code_nodes, gfx_arch=prof.gfx_arch, apply_vopd=self.apply_vopd)

    alloc = self.synthesizer.multi_allocator
    used_vgprs = min(prof.max_vgprs, max(8, alloc.used_vgpr_count))
    used_sgprs = min(prof.max_sgprs, max(16, alloc.used_sgpr_count, next_sgpr + 2))
    used_sgprs += used_sgprs % 2
    lds_bytes = alloc.used_lds_bytes

    full_nodes: list[RdnaNode] = [
      RdnaComment(text=f"RDNA Code Generation Initialized (Arch: {prof.gfx_arch})"),
      RdnaDirective(name="amdgcn_target", params=[f'"{prof.amdgcn_target_triple}"']),
      RdnaDirective(name="amdhsa_code_object_version", params=["5"]),
      RdnaDirective(name="text"),
      RdnaDirective(name="globl", params=[kname]),
      RdnaDirective(name="p2align", params=["8"]),
      RdnaDirective(name="type", params=[f"{kname},@function"]),
      RdnaLabel(name=kname),
      *scheduled_code,
      RdnaDirective(name="rodata"),
      RdnaDirective(name="p2align", params=["6", "0x0"]),
      build_amdhsa_kernel_descriptor_block(
        abi_plan,
        used_vgprs=used_vgprs,
        used_sgprs=used_sgprs,
        lds_bytes=lds_bytes,
      ),
      build_amdgpu_metadata_block(
        abi_plan,
        used_vgprs=used_vgprs,
        used_sgprs=used_sgprs,
        lds_bytes=lds_bytes,
      ),
    ]
    return abi_plan, full_nodes, used_vgprs, used_sgprs, lds_bytes

  @override
  def compile_proven(self, proven: ProvenGraph[AcyclicSortedPhase]) -> str:
    """Compile ``ProvenGraph[AcyclicSortedPhase]`` to `llvm-mc`-assemblable AMDHSA Code Object v5 text.

    Args:
        proven: Phantom-typed acyclic graph proof witness.

    Returns:
        Formatted AMD RDNA AMDHSA kernel assembly source text.
    """
    if not proven.ordered_nodes:
      return f"; RDNA Code Generation Initialized (Arch: {self.target_arch})\n"

    _plan, full_nodes, _vgprs, _sgprs, _lds = self._assemble_kernel_pipeline(proven)
    return self.emitter.emit(full_nodes)

  def compile_hsaco(
    self,
    proven: ProvenGraph[AcyclicSortedPhase],
    *,
    lds_bytes: int = 0,
  ) -> Result[SwitcherooDomainError, bytes]:
    """Compile ``ProvenGraph[AcyclicSortedPhase]`` into a standalone AMDHSA Code Object v5 ELF64 `.hsaco`.

    Verifies every scheduled instruction via `verify_rdna_node` and proves zero unawaited
    memory/LDS queue hazards via `verify_rdna_schedule_hazard_free` before encoding machine words
    and binary MessagePack `NT_AMDGPU_METADATA` into the `.hsaco` ELF64 container.

    Args:
        proven: Phantom-typed acyclic graph proof witness.
        lds_bytes: Optional explicit static LDS byte override.

    Returns:
        `Ok(hsaco_bytes)` or `Err(SwitcherooDomainError)`.
    """
    prof_res = get_gfx_arch_profile(self.target_arch)
    if isinstance(prof_res, Err):
      return prof_res
    prof = prof_res.value

    abi_plan, full_nodes, used_vgprs, used_sgprs, auto_lds = self._assemble_kernel_pipeline(proven)

    for node in full_nodes:
      v_res = verify_rdna_node(node, gfx_arch=prof.gfx_arch)
      if isinstance(v_res, Err):
        return v_res

    sched_res = verify_rdna_schedule_hazard_free(full_nodes, gfx_arch=prof.gfx_arch)
    if isinstance(sched_res, Err):
      return sched_res

    eff_lds = max(lds_bytes, auto_lds)
    return encode_hsaco(
      HsacoBuildRequest(
        abi_plan=abi_plan,
        nodes=tuple(full_nodes),
        used_vgprs=used_vgprs,
        used_sgprs=used_sgprs,
        lds_bytes=eff_lds,
      )
    )

  def validate_instruction(
    self,
    mnemonic: str,
    gfx_arch: str = "gfx1100",
    operands: list[str] | None = None,
    modifiers: list[str] | None = None,
  ) -> "GroundingReport | None":
    """Validate an RDNA instruction against canonical multi-GFX rules and snapshot specifications.

    Args:
        mnemonic: RDNA instruction mnemonic (e.g. `'v_fmac_f32'`, `'global_load_b32'`).
        gfx_arch: Target GFX architecture (defaults to `'gfx1100'`).
        operands: Optional operand tokens.
        modifiers: Optional trailing modifier tokens.

    Returns:
        `GroundingReport` when grounded, or `None` if external validation fails unexpectedly.
    """
    if operands is not None:
      canon = verify_canonical_rdna_instruction(mnemonic, operands, modifiers=modifiers, gfx_arch=gfx_arch)
      if isinstance(canon, Ok):
        return canon.value
    return self.emitter.validate_instruction(
      mnemonic=mnemonic,
      gfx_arch=gfx_arch,
      operands=operands,
      modifiers=modifiers,
    )
