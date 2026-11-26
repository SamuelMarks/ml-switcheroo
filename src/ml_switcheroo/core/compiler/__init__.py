"""Compiler Package.

This package defines the core Intermediate Representation (IR) and Backend interfaces
for the ml-switcheroo compilation pipeline. It separates the logical definition
of a computation graph from the frontend parsing and backend generation logic.
"""

from ml_switcheroo.core.compiler.backend import CompilerBackend
from ml_switcheroo.core.compiler.compiler_typeclasses import (
  ConformedBackendWitness,
  ConformedTypedPass,
)
from ml_switcheroo.core.compiler.fusion import QKVDefusionPass, QKVFusionPass
from ml_switcheroo.core.compiler.ir import (
  LogicalAxis,
  LogicalEdge,
  LogicalGraph,
  LogicalMesh,
  LogicalNode,
  PartitionSpec,
  canonicalize_compiler_graph,
  rehydrate_compiler_subgraphs,
)
from ml_switcheroo.core.compiler.qwen_fusion import (
  SwiGLUDefusionPass,
  SwiGLUFusionPass,
  VisionPatchEmbeddingDefusionPass,
  VisionPatchEmbeddingFusionPass,
)
from ml_switcheroo.core.compiler.sharding import ShardingInferencePass
from ml_switcheroo.core.compiler.sharding_extractor import ShardingExtractionPass

__all__ = [
  "CompilerBackend",
  "ConformedBackendWitness",
  "ConformedTypedPass",
  "LogicalAxis",
  "LogicalEdge",
  "LogicalGraph",
  "LogicalMesh",
  "LogicalNode",
  "PartitionSpec",
  "QKVDefusionPass",
  "QKVFusionPass",
  "ShardingExtractionPass",
  "ShardingInferencePass",
  "SwiGLUDefusionPass",
  "SwiGLUFusionPass",
  "VisionPatchEmbeddingDefusionPass",
  "VisionPatchEmbeddingFusionPass",
  "canonicalize_compiler_graph",
  "rehydrate_compiler_subgraphs",
]
