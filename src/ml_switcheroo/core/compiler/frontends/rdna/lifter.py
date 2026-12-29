"""AMD RDNA Lifter & Binary/Textual Frontend (`gfx1030` - `gfx1200`).

Lifts RDNA CST nodes (`RdnaParser` output) and standalone AMDHSA Code Object v5 ELF64
`.hsaco` binaries (`decode_hsaco`) into `LogicalGraph` / `ProvenGraph[SchemaValidPhase]`.
Supports lossless round-trip lifting on annotated compiler output as well as raw CFG +
dominator decompilation on unannotated `llvm-objdump -d` / AMDHSA / `.hsaco` kernels.
"""

from __future__ import annotations

import typing

from typing_extensions import override

from ml_switcheroo.core.compiler.frontends.rdna.analysis import RdnaAnalyzer
from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaComment,
  RdnaInstruction,
  RdnaNode,
)
from ml_switcheroo.core.compiler.frontends.rdna.decompiler import (
  decompile_hsaco_bytes,
  decompile_raw_rdna_nodes,
  has_rdna_semantic_comments,
  is_hardware_rdna_kernel,
  strip_rdna_abi_envelope,
)
from ml_switcheroo.core.compiler.frontends.rdna.parser import RdnaParser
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


class RdnaLifter(IsaLifter[RdnaNode, RdnaInstruction, RdnaComment]):
  """Reconstruct a `LogicalGraph` from annotated or raw AMD RDNA CST statements.

  Attributes:
      DEFAULT_GRAPH_NAME: Default lifted graph name (`'DecompiledNet'`).
      COMMENT_TYPE: Comment CST type (`type[IsaComment]`).
      INSTRUCTION_TYPE: Instruction CST type (`type[IsaInstruction]`).
      ANALYZER_CLS: Block loop/parameter analyzer class (`type[IsaAnalyzer]`).
      ORPHAN_PREFIX: Dialect prefix for standalone instructions (`'rdna'`).
  """

  DEFAULT_GRAPH_NAME: str = "DecompiledNet"
  COMMENT_TYPE: type[IsaComment] = RdnaComment
  INSTRUCTION_TYPE: type[IsaInstruction] = RdnaInstruction
  ANALYZER_CLS: type[IsaAnalyzer] = RdnaAnalyzer
  ORPHAN_PREFIX: str = "rdna"

  @override
  def lift(self, nodes: typing.Sequence[IsaNode]) -> LogicalGraph:
    """Lift `nodes` into a `LogicalGraph`, stripping ABI envelopes or decompiling raw RDNA kernels.

    Args:
        nodes: Parsed `RdnaNode` sequence.

    Returns:
        Reconstructed `LogicalGraph`.
    """
    rdna_nodes = [n for n in nodes if isinstance(n, RdnaNode)]
    filtered = strip_rdna_abi_envelope(rdna_nodes)
    if self.mode == "auto" and not has_rdna_semantic_comments(filtered) and is_hardware_rdna_kernel(rdna_nodes):
      return decompile_raw_rdna_nodes(rdna_nodes)
    return super().lift(filtered)

  @override
  def _resolve_orphan_instruction(
    self,
    node: RdnaInstruction,
    instruction_counter: int,
  ) -> tuple[str, str, dict[str, str | int | float]]:
    """Resolve an unenclosed RDNA instruction into `(dest_name, kind, metadata)` with `arg_0..arg_k`.

    Args:
        node: Raw `RdnaInstruction` node.
        instruction_counter: Monotonic counter for unnamed instructions.

    Returns:
        Tuple `(f'inst_{instruction_counter}', f'rdna.{node.opcode}', metadata_dict)`.
    """
    dest_name = f"inst_{instruction_counter}"
    kind = f"rdna.{node.opcode}"
    all_args = [op.to_text().lstrip(", \t").strip() for op in node.operands] + [
      mod.to_text().strip() for mod in node.modifiers
    ]
    meta: dict[str, str | int | float] = {f"arg_{i}": tok for i, tok in enumerate(all_args)}
    return dest_name, kind, meta


def _try_extract_hsaco_bytes(source: str | bytes) -> bytes | None:
  r"""Detect and return raw `.hsaco` ELF64 bytes if `source` is binary or hex-encoded ELF64.

  Args:
      source: Textual RDNA assembly string, hex-encoded `.hsaco` string, or raw `.hsaco` `bytes`.

  Returns:
      Raw ELF64 bytes if `source` starts with `\x7fELF`, else `None`.
  """
  if isinstance(source, bytes):
    return source if source.startswith(b"\x7fELF") else None
  stripped = source.strip()
  if source.startswith("\x7fELF"):
    return source.encode("latin-1")
  if stripped.lower().startswith(_ELF_HEX_PREFIX) and len(stripped) % 2 == 0:
    try:
      return bytes.fromhex(stripped)
    except ValueError:
      return None
  return None


class RdnaFrontend:
  """Frontend parsing textual AMD RDNA assembly or binary `.hsaco` ELF64 into `ProvenGraph[SchemaValidPhase]`.

  Attributes:
      code: Raw RDNA assembly text or `.hsaco` binary payload (`str | bytes`).
  """

  def __init__(self, code: str | bytes) -> None:
    """Initialize `RdnaFrontend` with textual RDNA assembly or `.hsaco` ELF64 bytes.

    Args:
        code: Raw RDNA assembly string, hex-encoded `.hsaco`, or `.hsaco` `bytes`.
    """
    self.code: str | bytes = code

  def parse_to_graph(self) -> LogicalGraph:
    """Parse textual RDNA assembly or binary `.hsaco` and lift into an unverified `LogicalGraph`.

    Returns:
        Lifted `LogicalGraph`.

    Raises:
        MLSwitcherooError: If binary `.hsaco` decoding fails at the boundary.
    """
    hsaco_raw = _try_extract_hsaco_bytes(self.code)
    if hsaco_raw is not None:
      res = decompile_hsaco_bytes(hsaco_raw)
      if isinstance(res, Err):
        raise to_switcheroo_exception(res.error)
      return res.value
    text_src = self.code.decode("utf-8", errors="replace") if isinstance(self.code, bytes) else self.code
    parsed = RdnaParser(text_src).parse()
    return RdnaLifter().lift(parsed.statements)

  def lift_to_proven_graph(self) -> Result[FrontendError, ProvenGraph[SchemaValidPhase]]:
    """Parse RDNA source or `.hsaco` bytes and mint a `ProvenGraph[SchemaValidPhase]`.

    Returns:
        `Ok(ProvenGraph[SchemaValidPhase])` on valid input and graph schema, or `Err(FrontendError)`.
    """
    hsaco_raw = _try_extract_hsaco_bytes(self.code)
    if hsaco_raw is not None:
      dec_res = decompile_hsaco_bytes(hsaco_raw)
      if isinstance(dec_res, Err):
        return Err(FrontendError(f"RdnaFrontend failed to decode .hsaco: {dec_res.error}", domain_error=dec_res.error))
      graph = dec_res.value
    else:
      try:
        graph = self.parse_to_graph()
      except (ValueError, TypeError, KeyError, IndexError, RuntimeError, MLSwitcherooError) as exc:
        return Err(FrontendError(f"RdnaFrontend failed to parse/lift RDNA source: {exc}"))

    schema_res = lift_schema_valid(graph)
    if isinstance(schema_res, Ok):
      return Ok(schema_res.value)
    return Err(
      FrontendError(
        f"RdnaFrontend produced invalid graph schema: {format_ir_domain_error(schema_res.error)}",
        domain_error=IrDomainFault(schema_res.error),
      )
    )
