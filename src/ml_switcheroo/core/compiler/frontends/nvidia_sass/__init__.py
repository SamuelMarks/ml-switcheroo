"""NVIDIA_SASS Frontend (Parser, CST, Analyzer, Lifter & Binary `.cubin` Decompiler).

Handles parsing NVIDIA SASS assembly text (`nvdisasm` / `cuobjdump`) and 64-bit CUDA ELF
`.cubin` binaries into a Concrete Syntax Tree (CST) and lifting into `LogicalGraph` IR.
"""

from ml_switcheroo.core.compiler.frontends.nvidia_sass.analysis import NvidiaSassAnalyzer
from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassComment,
  NvidiaSassControlCode,
  NvidiaSassDirective,
  NvidiaSassFunctionHeader,
  NvidiaSassImmediate,
  NvidiaSassInstruction,
  NvidiaSassLabel,
  NvidiaSassLabelRef,
  NvidiaSassMemory,
  NvidiaSassModule,
  NvidiaSassNode,
  NvidiaSassOperand,
  NvidiaSassPredicate,
  NvidiaSassRegister,
)
from ml_switcheroo.core.compiler.frontends.nvidia_sass.decompiler import (
  decompile_cubin_bytes,
  decompile_decoded_cubin,
  decompile_raw_sass_nodes,
  strip_sass_abi_envelope,
)
from ml_switcheroo.core.compiler.frontends.nvidia_sass.lifter import NvidiaSassLifter, SassFrontend
from ml_switcheroo.core.compiler.frontends.nvidia_sass.parser import NvidiaSassLexer, NvidiaSassParser

__all__ = [
  "NvidiaSassAnalyzer",
  "NvidiaSassComment",
  "NvidiaSassControlCode",
  "NvidiaSassDirective",
  "NvidiaSassFunctionHeader",
  "NvidiaSassImmediate",
  "NvidiaSassInstruction",
  "NvidiaSassLabel",
  "NvidiaSassLabelRef",
  "NvidiaSassLexer",
  "NvidiaSassLifter",
  "NvidiaSassMemory",
  "NvidiaSassModule",
  "NvidiaSassNode",
  "NvidiaSassOperand",
  "NvidiaSassParser",
  "NvidiaSassPredicate",
  "NvidiaSassRegister",
  "SassFrontend",
  "decompile_cubin_bytes",
  "decompile_decoded_cubin",
  "decompile_raw_sass_nodes",
  "strip_sass_abi_envelope",
]
