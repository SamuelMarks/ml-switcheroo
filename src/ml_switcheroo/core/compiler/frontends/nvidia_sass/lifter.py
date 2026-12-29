"""NVIDIA_SASS Lifter & Binary/Textual Frontend (`sm_80` - `sm_100`).

Lifts NVIDIA SASS CST nodes (`NvidiaSassParser` output) and standalone 64-bit CUDA ELF
`.cubin` binaries (`decode_cubin`) into `LogicalGraph` / `ProvenGraph[SchemaValidPhase]`.
Supports lossless round-trip lifting on annotated compiler output as well as raw CFG +
dominator decompilation on unannotated `nvdisasm` / `cuobjdump` / `.cubin` kernels.
"""

from __future__ import annotations

import typing

from typing_extensions import override

from ml_switcheroo.core.compiler.frontends.nvidia_sass.analysis import NvidiaSassAnalyzer
from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassComment,
  NvidiaSassInstruction,
  NvidiaSassNode,
  NvidiaSassRegister,
)
from ml_switcheroo.core.compiler.frontends.nvidia_sass.decompiler import (
  decompile_cubin_bytes,
  decompile_raw_sass_nodes,
  has_semantic_provenance_comments,
  is_hardware_sass_kernel,
  strip_sass_abi_envelope,
)
from ml_switcheroo.core.compiler.frontends.nvidia_sass.parser import NvidiaSassParser
from ml_switcheroo.core.compiler.ir import (
  Err,
  LogicalGraph,
  Ok,
  ProvenGraph,
  Result,
  SchemaValidPhase,
  format_ir_domain_error,
)
from ml_switcheroo.core.compiler.isa.analysis import IsaAnalyzer
from ml_switcheroo.core.compiler.isa.cst import IsaComment, IsaInstruction, IsaNode
from ml_switcheroo.core.compiler.isa.lifter import IsaLifter
from ml_switcheroo.core.compiler.proven_pipeline import lift_schema_valid
from ml_switcheroo.errors import IrDomainFault
from ml_switcheroo.exceptions import FrontendError, MLSwitcherooError, to_switcheroo_exception

_ELF_HEX_PREFIX: str = "7f454c46"


class NvidiaSassLifter(IsaLifter[NvidiaSassNode, NvidiaSassInstruction, NvidiaSassComment]):
  """Reconstruct a `LogicalGraph` from annotated or raw NVIDIA SASS CST statements.

  Attributes:
      DEFAULT_GRAPH_NAME: Default graph name (`str`).
      COMMENT_TYPE: Comment CST type (`type[IsaComment]`).
      INSTRUCTION_TYPE: Instruction CST type (`type[IsaInstruction]`).
      ANALYZER_CLS: Loop/parameter analyzer class (`type[IsaAnalyzer]`).
      ORPHAN_PREFIX: Prefix for unenclosed assembly instructions (`str`).
  """

  DEFAULT_GRAPH_NAME: str = "DecompiledModel"
  COMMENT_TYPE: type[IsaComment] = NvidiaSassComment
  INSTRUCTION_TYPE: type[IsaInstruction] = NvidiaSassInstruction
  ANALYZER_CLS: type[IsaAnalyzer] = NvidiaSassAnalyzer
  ORPHAN_PREFIX: str = "asm"

  @override
  def lift(self, nodes: typing.Sequence[IsaNode]) -> LogicalGraph:
    """Lift `nodes` into a `LogicalGraph`, stripping ABI envelopes or decompiling raw SASS kernels.

    Args:
        nodes: Parsed `NvidiaSassNode` sequence.

    Returns:
        Reconstructed `LogicalGraph`.
    """
    sass_nodes = [n for n in nodes if isinstance(n, NvidiaSassNode)]
    filtered = strip_sass_abi_envelope(sass_nodes)
    if self.mode == "auto" and not has_semantic_provenance_comments(filtered) and is_hardware_sass_kernel(filtered):
      return decompile_raw_sass_nodes(sass_nodes)
    return super().lift(filtered)

  @override
  def _resolve_orphan_instruction(
    self,
    node: NvidiaSassInstruction,
    instruction_counter: int,
  ) -> tuple[str, str, dict[str, str | int | float]]:
    """Resolve an unenclosed NVIDIA SASS instruction into `(dest_name, kind, metadata)`.

    Args:
        node: Raw `NvidiaSassInstruction` node.
        instruction_counter: Monotonic counter for unnamed instructions.

    Returns:
        Tuple of `(dest_name, op_kind, metadata_dict)`.
    """
    dest_name = f"inst_{instruction_counter}"
    root = node.opcode.split(".")[0].upper()
    is_alu = root in {"FADD", "FMUL", "IADD3", "FFMA", "MOV", "FMNMX", "IMAD", "LOP3", "MUFU"}
    if is_alu and node.operands and isinstance(node.operands[0], NvidiaSassRegister):
      dest_name = node.operands[0].name

    kind = f"asm.{node.opcode}"
    meta: dict[str, str | int | float] = {
      f"arg_{i}": str(op).lstrip(", \t").strip() for i, op in enumerate(node.operands)
    }
    return dest_name, kind, meta


def _try_extract_cubin_bytes(source: str | bytes) -> bytes | None:
  r"""Detect and return raw `.cubin` ELF bytes if `source` is binary or hex-encoded ELF64.

  Args:
      source: Textual SASS string, hex-encoded `.cubin` string, or raw `.cubin` `bytes`.

  Returns:
      Raw ELF bytes if `source` begins with `\x7fELF`, else `None`.
  """
  if isinstance(source, bytes):
    return source
  stripped = source.strip()
  if source.startswith("\x7fELF"):
    return source.encode("latin-1")
  if stripped.lower().startswith(_ELF_HEX_PREFIX) and len(stripped) % 2 == 0:
    try:
      return bytes.fromhex(stripped)
    except ValueError:
      return None
  return None


class SassFrontend:
  """Frontend parsing textual NVIDIA SASS or binary `.cubin` ELF into `ProvenGraph[SchemaValidPhase]`.

  Attributes:
      code: Raw NVIDIA SASS assembly text or `.cubin` binary payload (`str | bytes`).
  """

  def __init__(self, code: str | bytes) -> None:
    """Initialize `SassFrontend` with textual SASS or `.cubin` ELF bytes.

    Args:
        code: Raw NVIDIA SASS assembly string, hex-encoded `.cubin`, or `.cubin` `bytes`.
    """
    self.code: str | bytes = code

  def parse_to_graph(self) -> LogicalGraph:
    """Parse textual NVIDIA SASS or binary `.cubin` and lift into an unverified `LogicalGraph`.

    Returns:
        Lifted `LogicalGraph`.

    Raises:
        MLSwitcherooError: If binary `.cubin` decoding fails at the boundary.
    """
    cubin_raw = _try_extract_cubin_bytes(self.code)
    if cubin_raw is not None:
      res = decompile_cubin_bytes(cubin_raw)
      if isinstance(res, Err):
        raise to_switcheroo_exception(res.error)
      return res.value
    text_src = self.code.decode("utf-8", errors="replace") if isinstance(self.code, bytes) else self.code
    parsed = NvidiaSassParser(text_src).parse()
    return NvidiaSassLifter().lift(parsed.statements)

  def lift_to_proven_graph(self) -> Result[FrontendError, ProvenGraph[SchemaValidPhase]]:
    """Parse NVIDIA SASS source or `.cubin` bytes and mint a `ProvenGraph[SchemaValidPhase]`.

    Returns:
        `Ok(ProvenGraph[SchemaValidPhase])` on valid input and graph schema, or `Err(FrontendError)`.
    """
    cubin_raw = _try_extract_cubin_bytes(self.code)
    if cubin_raw is not None:
      dec_res = decompile_cubin_bytes(cubin_raw)
      if isinstance(dec_res, Err):
        return Err(FrontendError(f"SassFrontend failed to decode .cubin: {dec_res.error}", domain_error=dec_res.error))
      graph = dec_res.value
    else:
      try:
        graph = self.parse_to_graph()
      except (ValueError, TypeError, KeyError, IndexError, RuntimeError, MLSwitcherooError) as exc:
        return Err(FrontendError(f"SassFrontend failed to parse/lift SASS source: {exc}"))

    schema_res = lift_schema_valid(graph)
    if isinstance(schema_res, Ok):
      return Ok(schema_res.value)
    return Err(
      FrontendError(
        f"SassFrontend produced invalid graph schema: {format_ir_domain_error(schema_res.error)}",
        domain_error=IrDomainFault(schema_res.error),
      )
    )
