"""NVIDIA SASS (Streaming Assembler) Framework Adapter.

Provides `DialectIdentity`, `SemanticSpecProvider`, and `parse_nvidia_sass_to_graph`
ISA lifting for the NVIDIA SASS compiler stack without fake Python runtime, RNG,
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


@register_framework("nvidia_sass")
class NvidiaSassAdapter(FrameworkAdapter, CapabilityBearingDialect):
  """Adapter for NVIDIA SASS ISA metadata and CFG-based graph lifting.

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
        target_arch: Target GPU architecture (e.g., `'sm_80'`).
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
    """Return hydrated Ghost Protocol v2 `GhostIsaRef` instruction records (`operand_signatures`, `issue_rate`).

    Returns:
        Dictionary mapping NVIDIA SASS mnemonics to `GhostIsaRef` models.
    """
    return extract_ghost_isa_refs(self._snapshot_data)

  @override
  def get_doc_url(self, api_name: str) -> str | None:
    """Get official documentation URL for a given SASS instruction.

    Args:
        api_name: Name of the instruction or API endpoint.

    Returns:
        `None` when unavailable.
    """
    return None

  def parse_nvidia_sass_to_graph(self, sass_code: str) -> LogicalGraph:
    """Parse `cuobjdump` NVIDIA SASS output strings into a valid `LogicalGraph`.

    Uses CFG reconstruction and dominator back-edge analysis to recover loop
    structures and FFMA kernels.

    Args:
        sass_code: Raw NVIDIA SASS assembly text.

    Returns:
        Reconstructed `LogicalGraph` representing high-level semantics.
    """
    from ml_switcheroo.analysis.cfg import BasicBlock, ControlFlowGraph
    from ml_switcheroo.analysis.dominators import build_dominator_sets, find_back_edges

    cfg = ControlFlowGraph()
    current_block: BasicBlock | None = None

    lines = sass_code.splitlines()
    for line in lines:
      line = line.strip()
      if not line or line.startswith("//"):
        continue

      if line.startswith(("L_", "BB")):
        label_name = line.strip(":")
        new_block = cfg.get_or_create_block(label_name)
        if current_block:
          current_block.add_successor(new_block)
        current_block = new_block
      else:
        if current_block is None:
          current_block = cfg.get_or_create_block("entry")

        current_block.add_instruction(line)

        if "BRA " in line:
          parts = line.split("BRA ")
          if len(parts) > 1:
            target = parts[1].strip().strip(";")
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
    ffma_spec = isa_specs.get("FFMA")
    graph = LogicalGraph()
    for block_id, block in cfg.blocks.items():
      is_in_loop = block_id in loop_nodes
      has_ffma = any("FFMA" in str(inst) for inst in block.instructions)

      if is_in_loop and has_ffma:
        node = LogicalNode(
          id=f"node_{len(graph.nodes)}",
          op_type="Conv2d",
          attributes=enrich_isa_node_attrs("FFMA inside loop", ffma_spec),
        )
        graph.nodes[node.id] = node
      elif has_ffma:
        node = LogicalNode(
          id=f"node_{len(graph.nodes)}",
          op_type="Linear",
          attributes=enrich_isa_node_attrs("FFMA outside loop", ffma_spec),
        )
        graph.nodes[node.id] = node

      if is_in_loop and not has_ffma:
        node = LogicalNode(id=f"node_{len(graph.nodes)}", op_type="LoopControl", attributes={"block": block_id})
        graph.nodes[node.id] = node

    return graph

  @override
  def get_tiered_examples(self) -> dict[str, str]:
    """Provide representative NVIDIA SASS assembly code across semantic tiers.

    Returns:
        Dictionary mapping tier names to SASS snippets.
    """
    return {
      "tier1_math": """// Tier 1: Core Tensor Operations
// x = abs(x)
FABS R1, R1;
// b = add(a, y)
FADD R2, R1, R3;

// mean(b)
// BEGIN Mean (mean)
MOV R4, RZ;
MOV R5, RZ;
L_MEAN_mean:
LDG.E.F32 R6, [R2];
FADD R4, R4, R6;
IADD3 R2, R2, 4, RZ;
IADD3 R5, R5, 1, RZ;
ISETP.LT.AND P0, PT, R5, 128, PT;
@P0 BRA L_MEAN_mean;
MOV R7, 0.0078125;
FMUL R4, R4, R7;
// END Mean (mean)
""",
      "tier2_neural_simple": """// Tier 2: Neural Simple (Linear + ReLU)
// BEGIN Linear (fc)
MOV R1, RZ;
MOV R2, RZ;
L_GEMM_fc:
LDG.E.F32 R3, [R4];
LDG.E.F32 R5, [R6];
FFMA R1, R3, R5, R1;
IADD3 R4, R4, 4, RZ;
IADD3 R6, R6, 4, RZ;
IADD3 R2, R2, 1, RZ;
ISETP.LT.AND P0, PT, R2, 10, PT;
@P0 BRA L_GEMM_fc;
// END Linear (fc)

// BEGIN ReLU (relu)
FMAX R1, R1, RZ;
// END ReLU (relu)
""",
      "tier2_neural_cnn": """// Tier 2: Neural CNN (Conv2d + Flatten + Linear)
// BEGIN Conv2d (conv)
MOV R1, RZ;
MOV R2, RZ;
L_KY_conv:
MOV R3, RZ;
L_KX_conv:
// Calc Address & Load Image Pixel
IMAD R4, R2, 32, R5;
IADD3 R4, R4, R3, RZ;
LDG.E.F32 R6, [R4];
// Calc Address & Load Weight
IMAD R4, R2, 16, R7;
IADD3 R4, R4, R3, RZ;
LDG.E.F32 R8, [R4];
FFMA R1, R6, R8, R1;
IADD3 R3, R3, 1, RZ;
ISETP.LT.AND P0, PT, R3, 3, PT;
@P0 BRA L_KX_conv;
IADD3 R2, R2, 1, RZ;
ISETP.LT.AND P0, PT, R2, 3, PT;
@P0 BRA L_KY_conv;
// END Conv2d (conv)

// BEGIN Flatten (flatten)
MOV R10, R1;
// END Flatten (flatten)
""",
      "tier4_qwen3": """// Tier 4: Qwen3 (Linear + Multiply)
// BEGIN Linear (down_proj)
MOV R1, RZ;
MOV R2, RZ;
L_GEMM_down_proj:
LDG.E.F32 R3, [R4];
LDG.E.F32 R5, [R6];
FFMA R1, R3, R5, R1;
IADD3 R4, R4, 4, RZ;
IADD3 R6, R6, 4, RZ;
IADD3 R2, R2, 1, RZ;
ISETP.LT.AND P0, PT, R2, 4096, PT;
@P0 BRA L_GEMM_down_proj;
// END Linear (down_proj)

// SwiGLU fusion multiply
FMUL R7, R8, R9;
""",
      "tier4_qwen3-vl": """// Tier 4: Qwen3-VL (Reshape + Conv3d)
// BEGIN Reshape (reshape)
MOV R2, R1;
// END Reshape (reshape)

// BEGIN Conv3d (proj)
MOV R3, RZ;
MOV R4, RZ;
L_KZ_proj:
MOV R5, RZ;
L_KY_proj:
MOV R6, RZ;
L_KX_proj:
IMAD R7, R4, 64, R8;
IMAD R7, R5, 32, R7;
IADD3 R7, R7, R6, RZ;
LDG.E.F32 R9, [R7];
IMAD R7, R4, 32, R10;
IMAD R7, R5, 16, R7;
IADD3 R7, R7, R6, RZ;
LDG.E.F32 R11, [R7];
FFMA R3, R9, R11, R3;
IADD3 R6, R6, 1, RZ;
ISETP.LT.AND P0, PT, R6, 14, PT;
@P0 BRA L_KX_proj;
IADD3 R5, R5, 1, RZ;
ISETP.LT.AND P0, PT, R5, 14, PT;
@P0 BRA L_KY_proj;
IADD3 R4, R4, 1, RZ;
ISETP.LT.AND P0, PT, R4, 2, PT;
@P0 BRA L_KZ_proj;
// END Conv3d (proj)
""",
    }
