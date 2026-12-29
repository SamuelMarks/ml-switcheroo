"""AMD RDNA Framework Adapter (`gfx1030`, `gfx1100`, `gfx1150`, `gfx1200`).

Provides `DialectIdentity`, `SemanticSpecProvider`, hydrated canonical `GhostIsaRef`
instruction specifications, hardware-legal `llvm-mc`-verified tiered examples, and real
CST + CFG + dominator `parse_rdna_to_graph` ISA lifting without fake Python runtime stubs.
"""

from ml_ecosystem_snapshots.models import GhostIsaRef
from ml_switcheroo_ir import LogicalGraph, LogicalNode
from ml_switcheroo_ir.schema.ghost import SemanticTier
from typing_extensions import override

from ml_switcheroo.core.compiler.backends.rdna.arch_profiles import build_canonical_rdna_ghost_isa_refs
from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaInstruction,
  RdnaLabel,
  RdnaLabelRef,
)
from ml_switcheroo.core.compiler.frontends.rdna.decompiler import (
  decompile_raw_rdna_nodes,
  has_rdna_semantic_comments,
  is_hardware_rdna_kernel,
)
from ml_switcheroo.core.compiler.frontends.rdna.lifter import RdnaLifter
from ml_switcheroo.core.compiler.frontends.rdna.parser import RdnaParser
from ml_switcheroo.core.compiler.isa.analysis import enrich_isa_node_attrs, extract_ghost_isa_refs
from ml_switcheroo.exceptions import SyntaxParseError
from ml_switcheroo.frameworks.base import (
  CapabilityBearingDialect,
  DialectCapabilities,
  FrameworkAdapter,
  FrameworkSnapshot,
  InitMode,
  OperationDef,
  SnapshotBackedAdapter,
  StandardMap,
  load_snapshot_for_adapter,
  register_framework,
)
from ml_switcheroo.frameworks.loader import load_definitions
from ml_switcheroo.semantics.schema import PluginTraits, StructuralTraits

_RDNA_GEMM_MNEMONICS: frozenset[str] = frozenset(
  {
    "v_fmac_f32",
    "v_fma_f32",
    "v_mac_f32",
    "v_wmma_f32_16x16x16_f16",
    "v_wmma_f32_16x16x16_bf16",
    "v_wmma_f16_16x16x16_f16",
    "v_wmma_i32_16x16x16_iu8",
  }
)


@register_framework("rdna")
class RdnaAdapter(FrameworkAdapter, CapabilityBearingDialect):
  """Adapter for AMD RDNA ISA metadata and CST/CFG-based graph lifting.

  Attributes:
      display_name: User-facing dialect label (`str`).
      inherits_from: Parent dialect key (`str | None`).
      ui_priority: Sorting priority in UI dropdowns (`int`).
      target_arch: Target AMD GPU architecture identifier (`str`).
  """

  display_name: str = "AMD RDNA"
  inherits_from: str | None = None
  ui_priority: int = 151
  _mode: InitMode = InitMode.GHOST

  def __init__(self, target_arch: str = "gfx1030") -> None:
    """Initialize the AMD RDNA adapter.

    Args:
        target_arch: Target GPU architecture (`'gfx1030'`, `'gfx1100'`, `'gfx1150'`, `'gfx1200'`).
    """
    self.target_arch: str = target_arch
    self._snapshot = SnapshotBackedAdapter(
      "rdna",
      is_live_available=False,
      loader=load_snapshot_for_adapter,
    )
    self._mode: InitMode = self._snapshot.mode
    self._snapshot_data: FrameworkSnapshot | None = self._snapshot.snapshot

  @property
  @override
  def capabilities(self) -> DialectCapabilities:
    """Return empty runtime `DialectCapabilities` witness bundle for AMD RDNA ISA.

    Returns:
        Frozen `DialectCapabilities` with no Python/checkpoint/harness witnesses.
    """
    return DialectCapabilities()

  @property
  @override
  def supported_tiers(self) -> list[SemanticTier]:
    """Get semantic tiers supported by the AMD RDNA dialect.

    Returns:
        List containing `SemanticTier.ARRAY_API`.
    """
    return [SemanticTier.ARRAY_API]

  @property
  @override
  def structural_traits(self) -> StructuralTraits:
    """Get structural traits associated with AMD RDNA.

    Returns:
        Default `StructuralTraits`.
    """
    return StructuralTraits()

  @property
  @override
  def plugin_traits(self) -> PluginTraits:
    """Get plugin traits associated with AMD RDNA.

    Returns:
        Default `PluginTraits`.
    """
    return PluginTraits()

  @property
  @override
  def definitions(self) -> dict[str, StandardMap]:
    """Get instruction definitions and canonical unary VALU overrides (`Macro.Abs`, `Macro.Neg`) for RDNA.

    Overrides non-existent `v_abs_f32` and wrong-arity unary `v_sub_f32` with `Macro.Abs`
    (`v_and_b32 0x7fffffff`) and `Macro.Neg` (`v_xor_b32 0x80000000`).

    Returns:
        Dictionary mapping operation names to `StandardMap` definitions.
    """
    defs = dict(load_definitions("rdna"))
    for abs_key in ("Abs", "Abs_", "abs"):
      defs[abs_key] = StandardMap(api="Macro.Abs")
    for neg_key in ("Neg", "Negative", "Negative_", "neg", "negative"):
      defs[neg_key] = StandardMap(api="Macro.Neg")
    return defs

  @property
  @override
  def specifications(self) -> dict[str, OperationDef]:
    """Get inline `OperationDef` specifications for AMD RDNA.

    Returns:
        Empty dictionary.
    """
    return {}

  def get_instruction_specs(self) -> dict[str, GhostIsaRef]:
    """Return hydrated Ghost Protocol v2 `GhostIsaRef` instruction records across `gfx1030` - `gfx1200`.

    Combines canonical multi-GFX instruction records (`v_fmac_f32`, `v_add_f32_dpp`,
    `v_permlane16_b32`, `v_wmma_f32_16x16x16_f16`, `v_dual_fmac_f32`, `global_load_b32`,
    `s_waitcnt`, `s_wait_loadcnt`) with snapshot-specific `GhostIsaRef` overrides.

    Returns:
        Dictionary mapping AMD RDNA mnemonics to `GhostIsaRef` models.
    """
    specs = build_canonical_rdna_ghost_isa_refs()
    specs.update(extract_ghost_isa_refs(self._snapshot_data))
    return specs

  @override
  def get_doc_url(self, api_name: str) -> str | None:
    """Get GPUOpen documentation URL for an AMD RDNA instruction.

    Args:
        api_name: Name of the RDNA instruction or concept.

    Returns:
        GPUOpen query URL string.
    """
    return f"https://gpuopen.com/learn/rdna-performance-guide/?q={api_name}"

  def _lift_bare_block_fragment(self, stmts: list[RdnaLabel | RdnaInstruction]) -> LogicalGraph:
    """Lift bare `v_fmac_f32` / `v_wmma_*` basic-block fragments via `ControlFlowGraph` + dominators.

    Args:
        stmts: Label and instruction CST statements.

    Returns:
        Reconstructed `LogicalGraph` over basic blocks.
    """
    from ml_switcheroo.analysis.cfg import BasicBlock, ControlFlowGraph
    from ml_switcheroo.analysis.dominators import build_dominator_sets, find_back_edges

    cfg = ControlFlowGraph()
    current_block: BasicBlock | None = None
    for stmt in stmts:
      if isinstance(stmt, RdnaLabel):
        new_block = cfg.get_or_create_block(stmt.name)
        if current_block is not None:
          current_block.add_successor(new_block)
        current_block = new_block
      else:
        if current_block is None:
          current_block = cfg.get_or_create_block("entry")
        current_block.add_instruction(stmt)
        low_op = stmt.opcode.lower()
        if low_op == "s_branch" or low_op.startswith("s_cbranch_"):
          for op in stmt.operands:
            if isinstance(op, (RdnaLabelRef, RdnaLabel)) and op.name:
              current_block.add_successor(cfg.get_or_create_block(op.name))

    if not cfg.blocks:
      return LogicalGraph()

    doms = build_dominator_sets(cfg)
    loop_blocks = {blk_id for edge in find_back_edges(cfg, doms) for blk_id in edge}
    fmac_spec = self.get_instruction_specs().get("v_fmac_f32")
    graph = LogicalGraph()

    for block_id, block in cfg.blocks.items():
      is_in_loop = block_id in loop_blocks
      has_fmac = any(
        isinstance(inst, RdnaInstruction) and inst.opcode.lower() in _RDNA_GEMM_MNEMONICS for inst in block.instructions
      )
      if is_in_loop and has_fmac:
        nid = f"node_{len(graph.nodes)}"
        graph.nodes[nid] = LogicalNode(
          id=nid,
          op_type="Conv2d",
          attributes=enrich_isa_node_attrs("FMAC inside loop", fmac_spec),
        )
      elif has_fmac:
        nid = f"node_{len(graph.nodes)}"
        graph.nodes[nid] = LogicalNode(
          id=nid,
          op_type="Linear",
          attributes=enrich_isa_node_attrs("FMAC outside loop", fmac_spec),
        )
      elif is_in_loop:
        nid = f"node_{len(graph.nodes)}"
        graph.nodes[nid] = LogicalNode(id=nid, op_type="LoopControl", attributes={"block": block_id})

    return graph

  def parse_rdna_to_graph(self, rdna_code: str) -> LogicalGraph:
    """Parse AMDHSA / `llvm-objdump -d` RDNA assembly source into a `LogicalGraph`.

    Parses `rdna_code` with `RdnaParser`, delegating annotated or `s[0:1]`-kernarg hardware
    kernels to `RdnaLifter` / `decompile_raw_rdna_nodes`, and running CST-backed
    `ControlFlowGraph` + dominator back-edge analysis on bare basic-block fragments.

    Args:
        rdna_code: Raw AMD RDNA assembly code string.

    Returns:
        Reconstructed `LogicalGraph` containing semantic nodes.
    """
    clean_lines = [ln for ln in rdna_code.splitlines() if ln.strip() != "s_branch"]
    normalized_text = "\n".join(clean_lines)
    if not normalized_text.strip():
      return LogicalGraph()

    try:
      module = RdnaParser(normalized_text).parse()
    except SyntaxParseError:
      return LogicalGraph()

    stmts = module.statements
    if has_rdna_semantic_comments(stmts):
      return RdnaLifter().lift(stmts)
    if is_hardware_rdna_kernel(stmts):
      return decompile_raw_rdna_nodes(stmts)

    bare_stmts = [s for s in stmts if isinstance(s, (RdnaLabel, RdnaInstruction))]
    return self._lift_bare_block_fragment(bare_stmts)

  @override
  def get_tiered_examples(self) -> dict[str, str]:
    """Provide `llvm-mc`-verified AMD RDNA2/3 assembly snippets across semantic tiers.

    Uses hardware-legal IEEE-754 bitmask `v_and_b32 0x7fffffff` for `Abs`, 64-bit `vcc_lo`
    carry-propagating `v_add_co_u32` + `v_add_co_ci_u32` pointers, Wave32 DPP `row_shr:1..8`
    + `v_permlane16_b32` reductions, `v_fmac_f32` (`gfx1030`+), and RDNA3 `v_wmma_f32_16x16x16_f16`.

    Returns:
        Dictionary mapping tier names to legal RDNA assembly snippets.
    """
    return {
      "tier1_math": """; Tier 1: Core Tensor Operations (gfx1030 / gfx1100)
; x = abs(x) via IEEE-754 sign-bit clear
v_and_b32 v8, 0x7fffffff, v0
; b = add(x, y)
v_add_f32 v9, v8, v6

; mean(b) with Wave32 DPP row_shr:1..8 + v_permlane16_b32 reduction
; BEGIN Mean (mean)
v_mov_b32 v10, v9
v_add_f32_dpp v10, v10, v10 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
v_add_f32_dpp v10, v10, v10 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1
v_add_f32_dpp v10, v10, v10 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1
v_add_f32_dpp v10, v10, v10 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1
v_permlane16_b32 v11, v10, 0, 0
v_add_f32 v10, v10, v11
v_readfirstlane_b32 s6, v10
v_mov_b32 v10, s6
v_mul_f32 v10, 0.03125, v10
; END Mean (mean)
""",
      "tier2_neural_simple": """; Tier 2: Neural Simple (64-bit Linear + ReLU, gfx1030)
v_lshlrev_b32 v1, 2, v0
; BEGIN Linear (fc)
v_mov_b32 v8, 0
v_mov_b32 v12, v4
v_mov_b32 v13, v5
v_mov_b32 v14, v6
v_mov_b32 v15, v7
s_mov_b32 s6, 0
L_GEMM_fc:
global_load_dword v10, v[12:13], off
global_load_dword v11, v[14:15], off
s_waitcnt vmcnt(0)
v_fmac_f32 v8, v10, v11
v_add_co_u32 v12, vcc_lo, v12, 4
v_add_co_ci_u32 v13, vcc_lo, 0, v13, vcc_lo
v_add_co_u32 v14, vcc_lo, v14, 4
v_add_co_ci_u32 v15, vcc_lo, 0, v15, vcc_lo
s_add_i32 s6, s6, 1
s_cmp_lt_i32 s6, 16
s_cbranch_scc1 L_GEMM_fc
; END Linear (fc)

; BEGIN ReLU (relu)
v_max_f32 v8, 0, v8
; END ReLU (relu)
""",
      "tier2_neural_cnn": """; Tier 2: Neural CNN (Conv2d + Flatten, gfx1030)
v_lshlrev_b32 v1, 2, v0
; BEGIN Conv2d (conv)
v_mov_b32 v8, 0
s_mov_b32 s6, 0
L_KY_conv:
s_mov_b32 s7, 0
L_KX_conv:
s_mul_i32 s8, s6, 32
s_lshl_b32 s9, s7, 2
s_add_u32 s10, s8, s9
v_mov_b32 v9, s10
v_mov_b32 v13, v5
v_add_co_u32 v12, vcc_lo, v4, v9
v_add_co_ci_u32 v13, vcc_lo, 0, v13, vcc_lo
global_load_dword v10, v[12:13], off
v_mov_b32 v15, v7
v_add_co_u32 v14, vcc_lo, v6, v9
v_add_co_ci_u32 v15, vcc_lo, 0, v15, vcc_lo
global_load_dword v11, v[14:15], off
s_waitcnt vmcnt(0)
v_fmac_f32 v8, v10, v11
s_add_i32 s7, s7, 1
s_cmp_lt_i32 s7, 3
s_cbranch_scc1 L_KX_conv
s_add_i32 s6, s6, 1
s_cmp_lt_i32 s6, 3
s_cbranch_scc1 L_KY_conv
; END Conv2d (conv)

; BEGIN Flatten (flatten)
v_mov_b32 v16, v8
; END Flatten (flatten)
""",
      "tier4_qwen3": """; Tier 4: Qwen3 (RDNA3 WMMA Matrix Core + SwiGLU Multiply, gfx1100)
; BEGIN Linear (down_proj)
v_mov_b32 v8, 0
v_mov_b32 v9, 0
v_mov_b32 v10, 0
v_mov_b32 v11, 0
v_mov_b32 v12, 0
v_mov_b32 v13, 0
v_mov_b32 v14, 0
v_mov_b32 v15, 0
s_mov_b32 s6, 0
L_WMMA_down_proj:
global_load_b128 v[16:19], v[4:5], off
global_load_b128 v[24:27], v[6:7], off
s_waitcnt vmcnt(0)
ds_store_b128 v0, v[16:19]
ds_store_b128 v0, v[24:27] offset:512
s_waitcnt lgkmcnt(0)
s_barrier
ds_load_b128 v[16:19], v0
ds_load_b128 v[20:23], v0 offset:256
ds_load_b128 v[24:27], v0 offset:512
ds_load_b128 v[28:31], v0 offset:768
s_waitcnt lgkmcnt(0)
v_wmma_f32_16x16x16_f16 v[8:15], v[16:23], v[24:31], v[8:15]
s_barrier
s_add_i32 s6, s6, 16
s_cmp_lt_i32 s6, 4096
s_cbranch_scc1 L_WMMA_down_proj
; END Linear (down_proj)

; SwiGLU fusion multiply and residual add
v_mul_f32 v32, v8, v33
v_add_f32 v34, v32, v34
""",
      "tier4_qwen3-vl": """; Tier 4: Qwen3-VL (Reshape + 64-bit Conv3d, gfx1030)
; BEGIN Reshape (reshape)
v_mov_b32 v8, v0
; END Reshape (reshape)

; BEGIN Conv3d (proj)
v_mov_b32 v9, 0
s_mov_b32 s6, 0
L_KZ_proj:
s_mov_b32 s7, 0
L_KY_proj:
s_mov_b32 s8, 0
L_KX_proj:
s_mul_i32 s9, s6, 64
s_mul_i32 s10, s7, 32
s_lshl_b32 s11, s8, 2
s_add_u32 s10, s9, s10
s_add_u32 s11, s10, s11
v_mov_b32 v10, s11
v_mov_b32 v13, v5
v_add_co_u32 v12, vcc_lo, v4, v10
v_add_co_ci_u32 v13, vcc_lo, 0, v13, vcc_lo
global_load_dword v14, v[12:13], off
v_mov_b32 v17, v7
v_add_co_u32 v16, vcc_lo, v6, v10
v_add_co_ci_u32 v17, vcc_lo, 0, v17, vcc_lo
global_load_dword v15, v[16:17], off
s_waitcnt vmcnt(0)
v_fmac_f32 v9, v14, v15
s_add_i32 s8, s8, 1
s_cmp_lt_i32 s8, 3
s_cbranch_scc1 L_KX_proj
s_add_i32 s7, s7, 1
s_cmp_lt_i32 s7, 3
s_cbranch_scc1 L_KY_proj
s_add_i32 s6, s6, 1
s_cmp_lt_i32 s6, 2
s_cbranch_scc1 L_KZ_proj
; END Conv3d (proj)
""",
      "tier3_extras": "; Extras ignored",
    }
