"""RDNA Frontend Package.

Contains the CST, parser, decompiler, and lifter logic for converting AMD RDNA / AMDHSA
assembly text and ELF64 `.hsaco` binaries into Concrete Syntax Trees and `LogicalGraph` IR.
"""

from ml_switcheroo.core.compiler.frontends.rdna.analysis import RdnaAnalyzer
from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaAGPR,
  RdnaComment,
  RdnaDirective,
  RdnaDualInstruction,
  RdnaImmediate,
  RdnaInstruction,
  RdnaLabel,
  RdnaLabelRef,
  RdnaMemory,
  RdnaMetadataBlock,
  RdnaModifier,
  RdnaModule,
  RdnaNode,
  RdnaOperand,
  RdnaReg,
  RdnaSGPR,
  RdnaSpecialReg,
  RdnaVGPR,
  c_AGPR,
  c_SGPR,
  c_VGPR,
)
from ml_switcheroo.core.compiler.frontends.rdna.decompiler import (
  decompile_hsaco_bytes,
  decompile_raw_rdna_nodes,
  has_rdna_semantic_comments,
  is_hardware_rdna_kernel,
  strip_rdna_abi_envelope,
)
from ml_switcheroo.core.compiler.frontends.rdna.lifter import RdnaFrontend, RdnaLifter
from ml_switcheroo.core.compiler.frontends.rdna.parser import RdnaLexer, RdnaParser, RdnaToken, RdnaTransformer

__all__ = [
  "RdnaAGPR",
  "RdnaAnalyzer",
  "RdnaComment",
  "RdnaDirective",
  "RdnaDualInstruction",
  "RdnaFrontend",
  "RdnaImmediate",
  "RdnaInstruction",
  "RdnaLabel",
  "RdnaLabelRef",
  "RdnaLexer",
  "RdnaLifter",
  "RdnaMemory",
  "RdnaMetadataBlock",
  "RdnaModifier",
  "RdnaModule",
  "RdnaNode",
  "RdnaOperand",
  "RdnaParser",
  "RdnaReg",
  "RdnaSGPR",
  "RdnaSpecialReg",
  "RdnaToken",
  "RdnaTransformer",
  "RdnaVGPR",
  "c_AGPR",
  "c_SGPR",
  "c_VGPR",
  "decompile_hsaco_bytes",
  "decompile_raw_rdna_nodes",
  "has_rdna_semantic_comments",
  "is_hardware_rdna_kernel",
  "strip_rdna_abi_envelope",
]
