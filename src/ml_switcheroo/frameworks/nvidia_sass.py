"""NVIDIA SASS (Streaming Assembler) Framework Adapter (`sm_80` - `sm_100`).

Provides `DialectIdentity`, `SemanticSpecProvider`, hydrated canonical `GhostIsaRef`
instruction specifications, hardware-legal `sm_80` tiered examples, and real CST +
CFG + dominator `parse_nvidia_sass_to_graph` ISA lifting without fake Python runtime stubs.
"""

from ml_ecosystem_snapshots.models import GhostIsaRef
from ml_switcheroo_ir import LogicalGraph, LogicalNode
from ml_switcheroo_ir.schema.ghost import SemanticTier
from typing_extensions import override

from ml_switcheroo.core.compiler.backends.nvidia_sass.arch_profiles import build_canonical_ghost_isa_refs
from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassInstruction,
  NvidiaSassLabel,
  NvidiaSassLabelRef,
)
from ml_switcheroo.core.compiler.frontends.nvidia_sass.decompiler import (
  decompile_raw_sass_nodes,
  has_semantic_provenance_comments,
  is_hardware_sass_kernel,
)
from ml_switcheroo.core.compiler.frontends.nvidia_sass.lifter import NvidiaSassLifter
from ml_switcheroo.core.compiler.frontends.nvidia_sass.parser import NvidiaSassParser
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

_GEMM_MNEMONIC_ROOTS: frozenset[str] = frozenset({"FFMA", "HMMA", "WGMMA", "UTCMMA"})


@register_framework("nvidia_sass")
class NvidiaSassAdapter(FrameworkAdapter, CapabilityBearingDialect):
  """Adapter for NVIDIA SASS ISA metadata and CST/CFG-based graph lifting.

  Attributes:
      display_name: User-facing dialect label (`str`).
      inherits_from: Parent dialect key (`str | None`).
      ui_priority: Sorting priority in UI dropdowns (`int`).
      target_arch: Target NVIDIA SM architecture identifier (`str`).
  """

  display_name: str = "NVIDIA SASS"
  inherits_from: str | None = None
  ui_priority: int = 150
  _mode: InitMode = InitMode.GHOST

  def __init__(self, target_arch: str = "sm_80") -> None:
    """Initialize the NVIDIA SASS adapter.

    Args:
        target_arch: Target GPU architecture (`'sm_80'`, `'sm_89'`, `'sm_90'`, `'sm_100'`).
    """
    self.target_arch: str = target_arch
    self._snapshot = SnapshotBackedAdapter(
      "nvidia_sass",
      is_live_available=False,
      loader=load_snapshot_for_adapter,
    )
    self._mode: InitMode = self._snapshot.mode
    self._snapshot_data: FrameworkSnapshot | None = self._snapshot.snapshot

  @property
  @override
  def capabilities(self) -> DialectCapabilities:
    """Return empty runtime `DialectCapabilities` witness bundle for NVIDIA SASS ISA.

    Returns:
        Frozen `DialectCapabilities` with no Python/checkpoint/harness witnesses.
    """
    return DialectCapabilities()

  @property
  @override
  def supported_tiers(self) -> list[SemanticTier]:
    """Get semantic tiers supported by the NVIDIA SASS dialect.

    Returns:
        List containing `SemanticTier.ARRAY_API`.
    """
    return [SemanticTier.ARRAY_API]

  @property
  @override
  def structural_traits(self) -> StructuralTraits:
    """Get structural traits for NVIDIA SASS.

    Returns:
        Default `StructuralTraits`.
    """
    return StructuralTraits()

  @property
  @override
  def plugin_traits(self) -> PluginTraits:
    """Get plugin traits for NVIDIA SASS.

    Returns:
        Default `PluginTraits`.
    """
    return PluginTraits()

  @property
  @override
  def definitions(self) -> dict[str, StandardMap]:
    """Load and return standard mapping definitions associated with NVIDIA SASS.

    Returns:
        Dictionary mapping operation identifiers to `StandardMap` definitions.
    """
    return load_definitions("nvidia_sass")

  @property
  @override
  def specifications(self) -> dict[str, OperationDef]:
    """Get inline `OperationDef` specifications for NVIDIA SASS.

    Returns:
        Empty dictionary.
    """
    return {}

  def get_instruction_specs(self) -> dict[str, GhostIsaRef]:
    """Return hydrated Ghost Protocol v2 `GhostIsaRef` instruction records across `sm_80` - `sm_100`.

    Combines canonical multi-architecture dot-mnemonic specs (`ULDC.64`, `IMAD.WIDE`, `IADD3.X`,
    `LDG.E`, `STG.E.SYS`, `FMNMX`, `SHFL.SYNC.BFLY`, `HMMA.16816.F32`, `WGMMA.MMA_ASYNC`,
    `UTMALDG.2D`, `UTCMMA`, `LDTM`) with snapshot-specific `GhostIsaRef` overrides.

    Returns:
        Dictionary mapping NVIDIA SASS mnemonics to `GhostIsaRef` models.
    """
    specs = build_canonical_ghost_isa_refs()
    specs.update(extract_ghost_isa_refs(self._snapshot_data))
    return specs

  @override
  def get_doc_url(self, api_name: str) -> str | None:
    """Get official documentation URL for a given SASS instruction.

    Args:
        api_name: Name of the instruction or API endpoint.

    Returns:
        `None` when unavailable.
    """
    _ = api_name
    return None

  def _lift_bare_block_fragment(self, stmts: list[NvidiaSassLabel | NvidiaSassInstruction]) -> LogicalGraph:
    """Lift bare `FFMA`/`HMMA`/`WGMMA`/`UTCMMA` basic-block fragments via `ControlFlowGraph` + dominators.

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
      if isinstance(stmt, NvidiaSassLabel):
        new_block = cfg.get_or_create_block(stmt.name)
        if current_block is not None:
          current_block.add_successor(new_block)
        current_block = new_block
      else:
        if current_block is None:
          current_block = cfg.get_or_create_block("entry")
        current_block.add_instruction(stmt)
        if stmt.opcode.split(".")[0].upper() == "BRA":
          for op in stmt.operands:
            if isinstance(op, NvidiaSassLabelRef) and op.name:
              current_block.add_successor(cfg.get_or_create_block(op.name))

    if not cfg.blocks:
      return LogicalGraph()

    doms = build_dominator_sets(cfg)
    loop_blocks = {blk_id for edge in find_back_edges(cfg, doms) for blk_id in edge}
    ffma_spec = self.get_instruction_specs().get("FFMA")
    graph = LogicalGraph()

    for block_id, block in cfg.blocks.items():
      is_in_loop = block_id in loop_blocks
      has_mma = any(
        isinstance(inst, NvidiaSassInstruction) and inst.opcode.split(".")[0].upper() in _GEMM_MNEMONIC_ROOTS
        for inst in block.instructions
      )
      if is_in_loop and has_mma:
        nid = f"node_{len(graph.nodes)}"
        graph.nodes[nid] = LogicalNode(
          id=nid,
          op_type="Conv2d",
          attributes=enrich_isa_node_attrs("FFMA inside loop", ffma_spec),
        )
      elif has_mma:
        nid = f"node_{len(graph.nodes)}"
        graph.nodes[nid] = LogicalNode(
          id=nid,
          op_type="Linear",
          attributes=enrich_isa_node_attrs("FFMA outside loop", ffma_spec),
        )
      elif is_in_loop:
        nid = f"node_{len(graph.nodes)}"
        graph.nodes[nid] = LogicalNode(id=nid, op_type="LoopControl", attributes={"block": block_id})

    return graph

  def parse_nvidia_sass_to_graph(self, sass_code: str) -> LogicalGraph:
    """Parse `nvdisasm` / `cuobjdump` NVIDIA SASS source into a `LogicalGraph`.

    Parses `sass_code` with `NvidiaSassParser`, delegating full annotated or `c[0x0]`-ABI
    kernels to `NvidiaSassLifter` / `decompile_raw_sass_nodes`, and running real CST-backed
    `ControlFlowGraph` + dominator back-edge analysis on bare basic-block fragments.

    Args:
        sass_code: Raw NVIDIA SASS assembly text.

    Returns:
        Reconstructed `LogicalGraph` representing high-level semantics.
    """
    clean_lines = [ln for ln in sass_code.splitlines() if ln.strip() != "BRA"]
    normalized_text = "\n".join(clean_lines)
    if not normalized_text.strip():
      return LogicalGraph()

    try:
      module = NvidiaSassParser(normalized_text).parse()
    except SyntaxParseError:
      return LogicalGraph()

    stmts = module.statements
    if has_semantic_provenance_comments(stmts):
      return NvidiaSassLifter().lift(stmts)
    if is_hardware_sass_kernel(stmts):
      return decompile_raw_sass_nodes(stmts)

    bare_stmts = [s for s in stmts if isinstance(s, (NvidiaSassLabel, NvidiaSassInstruction))]
    return self._lift_bare_block_fragment(bare_stmts)

  @override
  def get_tiered_examples(self) -> dict[str, str]:
    """Provide hardware-legal `sm_80` NVIDIA SASS assembly snippets across semantic tiers.

    Uses real 64-bit aligned register-pair addressing (`[R4.64]` + `IADD3` / `IADD3.X`),
    canonical source-operand modifiers (`FADD R1, RZ, |R1|`), `FMNMX` with `!PT` for `ReLU`,
    and `SHFL.SYNC.BFLY` warp butterfly reductions.

    Returns:
        Dictionary mapping tier names to legal `sm_80` SASS snippets.
    """
    return {
      "tier1_math": """// Tier 1: Core Tensor Operations (sm_80)
// x = abs(x) via canonical FADD source modifier |R4|
FADD R8, RZ, |R4|;
// b = add(x, y)
FADD R9, R8, R6;

// mean(b) with 64-bit pointer + SHFL.SYNC.BFLY warp reduction
// BEGIN Mean (mean)
MOV R10, RZ;
MOV R11, RZ;
MOV R12, R4;
MOV R13, R5;
L_MEAN_mean:
LDG.E R14, [R12.64];
FADD R10, R10, R14;
IADD3 R12, P1, R12, 4, RZ;
IADD3.X R13, R13, RZ, RZ, P1, !PT;
IADD3 R11, R11, 1, RZ;
ISETP.LT.AND P0, PT, R11, 128, PT;
@P0 BRA L_MEAN_mean;
SHFL.SYNC.BFLY PT, R14, R10, 0x10, 0x1f;
FADD R10, R10, R14;
SHFL.SYNC.BFLY PT, R14, R10, 0x8, 0x1f;
FADD R10, R10, R14;
SHFL.SYNC.BFLY PT, R14, R10, 0x4, 0x1f;
FADD R10, R10, R14;
SHFL.SYNC.BFLY PT, R14, R10, 0x2, 0x1f;
FADD R10, R10, R14;
SHFL.SYNC.BFLY PT, R14, R10, 0x1, 0x1f;
FADD R10, R10, R14;
FMUL R10, R10, 0.000244140625;
// END Mean (mean)
""",
      "tier2_neural_simple": """// Tier 2: Neural Simple (Linear + ReLU, sm_80)
// BEGIN Linear (fc)
MOV R8, RZ;
MOV R9, RZ;
MOV R12, R4;
MOV R13, R5;
MOV R14, R6;
MOV R15, R7;
L_GEMM_fc:
LDG.E R10, [R12.64];
LDG.E R11, [R14.64];
FFMA R8, R10, R11, R8;
IADD3 R12, P1, R12, 4, RZ;
IADD3.X R13, R13, RZ, RZ, P1, !PT;
IADD3 R14, P1, R14, 4, RZ;
IADD3.X R15, R15, RZ, RZ, P1, !PT;
IADD3 R9, R9, 1, RZ;
ISETP.LT.AND P0, PT, R9, 10, PT;
@P0 BRA L_GEMM_fc;
// END Linear (fc)

// BEGIN ReLU (relu)
FMNMX R8, R8, RZ, !PT;
// END ReLU (relu)
""",
      "tier2_neural_cnn": """// Tier 2: Neural CNN (Conv2d + Flatten, sm_80)
// BEGIN Conv2d (conv)
MOV R8, RZ;
MOV R9, RZ;
L_KY_conv:
MOV R10, RZ;
L_KX_conv:
IMAD R11, R9, 32, R10;
IMAD.WIDE R12, R11, 4, R4;
LDG.E R14, [R12.64];
IMAD R11, R9, 16, R10;
IMAD.WIDE R16, R11, 4, R6;
LDG.E R15, [R16.64];
FFMA R8, R14, R15, R8;
IADD3 R10, R10, 1, RZ;
ISETP.LT.AND P0, PT, R10, 3, PT;
@P0 BRA L_KX_conv;
IADD3 R9, R9, 1, RZ;
ISETP.LT.AND P0, PT, R9, 3, PT;
@P0 BRA L_KY_conv;
// END Conv2d (conv)

// BEGIN Flatten (flatten)
MOV R18, R8;
// END Flatten (flatten)
""",
      "tier4_qwen3": """// Tier 4: Qwen3 (Tensor Core HMMA.16816.F32 + SwiGLU Multiply, sm_80)
// BEGIN Linear (down_proj)
MOV R8, RZ;
MOV R9, RZ;
MOV R10, 0x0;
MOV R11, 0x200;
MOV R14, R4;
MOV R15, R5;
MOV R16, R6;
MOV R17, R7;
L_HMMA_down_proj:
LDGSTS.E.BYPASS.128 [R10], [R14.64];
LDGSTS.E.BYPASS.128 [R11], [R16.64];
DEPBAR.LE 0x0;
BAR.SYNC 0x0;
LDSM.16.M88.4 R12, [R10];
LDSM.16.M88.4 R13, [R11];
HMMA.16816.F32 R8, R12, R13, R8;
BAR.SYNC 0x0;
IADD3 R14, P1, R14, 32, RZ;
IADD3.X R15, R15, RZ, RZ, P1, !PT;
IADD3 R16, P1, R16, 32, RZ;
IADD3.X R17, R17, RZ, RZ, P1, !PT;
IADD3 R9, R9, 16, RZ;
ISETP.LT.AND P0, PT, R9, 4096, PT;
@P0 BRA L_HMMA_down_proj;
// END Linear (down_proj)

// SwiGLU fusion multiply
FMUL R18, R8, R19;
""",
      "tier4_qwen3-vl": """// Tier 4: Qwen3-VL (Reshape + 64-bit Conv3d, sm_80)
// BEGIN Reshape (reshape)
MOV R8, R4;
// END Reshape (reshape)

// BEGIN Conv3d (proj)
MOV R9, RZ;
MOV R10, RZ;
L_KZ_proj:
MOV R11, RZ;
L_KY_proj:
MOV R12, RZ;
L_KX_proj:
IMAD R13, R10, 64, R11;
IMAD R13, R13, 32, R12;
IMAD.WIDE R14, R13, 4, R4;
LDG.E R16, [R14.64];
IMAD R13, R10, 32, R11;
IMAD R13, R13, 16, R12;
IMAD.WIDE R18, R13, 4, R6;
LDG.E R17, [R18.64];
FFMA R9, R16, R17, R9;
IADD3 R12, R12, 1, RZ;
ISETP.LT.AND P0, PT, R12, 14, PT;
@P0 BRA L_KX_proj;
IADD3 R11, R11, 1, RZ;
ISETP.LT.AND P0, PT, R11, 14, PT;
@P0 BRA L_KY_proj;
IADD3 R10, R10, 1, RZ;
ISETP.LT.AND P0, PT, R10, 2, PT;
@P0 BRA L_KZ_proj;
// END Conv3d (proj)
""",
    }
