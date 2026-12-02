"""AMD RDNA / GCN Framework Adapter.

Provides `DialectIdentity`, `SemanticSpecProvider`, and `parse_rdna_to_graph`
ISA lifting for the AMD RDNA compiler stack without fake Python runtime, RNG,
or checkpoint stubs.
"""

from ml_ecosystem_snapshots.models import GhostIsaRef
from ml_switcheroo_ir import LogicalGraph, LogicalNode
from ml_switcheroo_ir.schema.ghost import SemanticTier
from typing_extensions import override

from ml_switcheroo.core.compiler.isa.analysis import enrich_isa_node_attrs, extract_ghost_isa_refs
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


@register_framework("rdna")
class RdnaAdapter(FrameworkAdapter, CapabilityBearingDialect):
  """Adapter for AMD RDNA ISA metadata and CFG-based graph lifting.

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
        target_arch: Target GPU architecture (e.g., `'gfx1030'`).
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
    """Get instruction definitions and mappings for AMD RDNA.

    Returns:
        Dictionary mapping operation names to `StandardMap` definitions.
    """
    return load_definitions("rdna")

  @property
  @override
  def specifications(self) -> dict[str, OperationDef]:
    """Get inline `OperationDef` specifications for AMD RDNA.

    Returns:
        Empty dictionary.
    """
    return {}

  def get_instruction_specs(self) -> dict[str, GhostIsaRef]:
    """Return hydrated Ghost Protocol v2 `GhostIsaRef` instruction records (`operand_signatures`, `issue_rate`).

    Returns:
        Dictionary mapping AMD RDNA mnemonics to `GhostIsaRef` models.
    """
    return extract_ghost_isa_refs(self._snapshot_data)

  @override
  def get_doc_url(self, api_name: str) -> str | None:
    """Get GPUOpen documentation URL for an AMD RDNA instruction.

    Args:
        api_name: Name of the RDNA instruction or concept.

    Returns:
        GPUOpen query URL string.
    """
    return f"https://gpuopen.com/learn/rdna-performance-guide/?q={api_name}"

  def parse_rdna_to_graph(self, rdna_code: str) -> LogicalGraph:
    """Parse `amdasm` output strings into a valid `LogicalGraph`.

    Reconstructs high-level semantics from AMD RDNA instruction streams using
    CFG reconstruction and dominator back-edge loop detection.

    Args:
        rdna_code: Raw AMD assembly code string.

    Returns:
        Reconstructed `LogicalGraph` containing semantic nodes.
    """
    from ml_switcheroo.analysis.cfg import BasicBlock, ControlFlowGraph
    from ml_switcheroo.analysis.dominators import build_dominator_sets, find_back_edges

    cfg = ControlFlowGraph()
    current_block: BasicBlock | None = None

    lines = rdna_code.splitlines()
    for line in lines:
      line = line.strip()
      if not line or line.startswith((";", "//")):
        continue

      if line.startswith(("L_", "BB")) or line.endswith(":"):
        label_name = line.strip(":")
        new_block = cfg.get_or_create_block(label_name)
        if current_block:
          current_block.add_successor(new_block)
        current_block = new_block
      else:
        if current_block is None:
          current_block = cfg.get_or_create_block("entry")

        current_block.add_instruction(line)

        if "branch" in line:
          parts = line.split()
          if len(parts) > 1:
            target = parts[-1]
            target_block = cfg.get_or_create_block(target)
            current_block.add_successor(target_block)

    if not cfg.blocks:
      return LogicalGraph()

    doms = build_dominator_sets(cfg)
    back_edges = find_back_edges(cfg, doms)

    loop_nodes = set()
    for src, dst in back_edges:
      loop_nodes.add(src)
      loop_nodes.add(dst)

    isa_specs = self.get_instruction_specs()
    fmac_spec = isa_specs.get("v_fmac_f32") or isa_specs.get("v_mac_f32")
    graph = LogicalGraph()
    for block_id, block in cfg.blocks.items():
      is_in_loop = block_id in loop_nodes
      has_fmac = any("fmac" in str(inst) or "mac" in str(inst) for inst in block.instructions)

      if is_in_loop and has_fmac:
        node = LogicalNode(
          id=f"node_{len(graph.nodes)}",
          op_type="Conv2d",
          attributes=enrich_isa_node_attrs("FMAC inside loop", fmac_spec),
        )
        graph.nodes[node.id] = node
      elif has_fmac:
        node = LogicalNode(
          id=f"node_{len(graph.nodes)}",
          op_type="Linear",
          attributes=enrich_isa_node_attrs("FMAC outside loop", fmac_spec),
        )
        graph.nodes[node.id] = node

      if is_in_loop and not has_fmac:
        node = LogicalNode(id=f"node_{len(graph.nodes)}", op_type="LoopControl", attributes={"block": block_id})
        graph.nodes[node.id] = node

    return graph

  @override
  def get_tiered_examples(self) -> dict[str, str]:
    """Get tiered example code blocks for different semantic layers in AMD RDNA.

    Returns:
        Dictionary mapping tier names to assembly snippets.
    """
    return {
      "tier1_math": """; Tier 1: Core Tensor Operations
; x = abs(x)
v_add_f32 v0, v1, v2
""",
      "tier2_neural_simple": """; Tier 2: Neural Simple (Linear + ReLU)
; BEGIN Linear (fc)
; ... setup ...
BB0_1:
  v_mac_f32 v0, v1, v2
  s_cbranch_vccnz BB0_1
; END Linear
; BEGIN ReLU
  v_max_f32 v0, v0, 0
; END ReLU
""",
      "tier2_neural_cnn": """; Tier 2: Neural CNN (Conv2d)
; BEGIN Conv2d
BB1_1:
  v_fmac_f32 v0, v1, v2
  s_cbranch_vccnz BB1_1
; END Conv2d
""",
      "tier4_qwen3": """; Tier 4: Qwen3 (Linear + Multiply)
; BEGIN Linear (down_proj)
BB2_1:
  v_mac_f32 v0, v1, v2
  s_cbranch_vccnz BB2_1
; END Linear
; SwiGLU fusion multiply
  v_mul_f32 v3, v4, v5
""",
      "tier4_qwen3-vl": """; Tier 4: Qwen3-VL
; BEGIN Conv3d
BB3_1:
  v_fmac_f32 v0, v1, v2
  s_cbranch_vccnz BB3_1
; END Conv3d
""",
      "tier3_extras": "; Extras ignored",
    }
