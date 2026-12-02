"""Hardware Instruction Set Architecture (ISA) CST, Register Allocator, Printer, Synthesizer, & ``CheckedIso`` bridges."""

from __future__ import annotations

import typing

from ml_switcheroo_compiler.contracts.iso import CheckedIso
from ml_switcheroo_compiler.core.errors import BackendEmitFault, CompilerDomainError, FrontendLiftFault
from ml_switcheroo_ir import Err, LogicalGraph, Ok, Result

from ml_switcheroo.core.compiler.isa.cst import IsaModule, IsaNode
from ml_switcheroo.exceptions import MLSwitcherooError

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager


def build_nvidia_sass_isa_graph_iso(
  semantics: SemanticsManager | None = None,
) -> CheckedIso[IsaModule[IsaNode], LogicalGraph]:
  """Construct a ``CheckedIso[IsaModule[IsaNode], LogicalGraph]`` for NVIDIA SASS CST `<->` ``LogicalGraph``.

  Args:
      semantics: Optional ``SemanticsManager`` catalog.

  Returns:
      ``CheckedIso[IsaModule[IsaNode], LogicalGraph]`` witness.
  """
  from ml_switcheroo.core.compiler.backends.nvidia_sass import NvidiaSassBackend
  from ml_switcheroo.core.compiler.frontends.nvidia_sass import NvidiaSassLifter, NvidiaSassParser
  from ml_switcheroo.core.compiler.ir import canonicalize_compiler_graph

  def _to_graph(mod: IsaModule[IsaNode]) -> Result[CompilerDomainError, LogicalGraph]:
    """Lift an NVIDIA SASS ``IsaModule`` into ``LogicalGraph``.

    Args:
        mod: NVIDIA SASS ``IsaModule`` CST.

    Returns:
        ``Ok(LogicalGraph)`` or ``Err(FrontendLiftFault)``.
    """
    try:
      parsed = NvidiaSassParser(mod.to_text()).parse()
      return Ok(canonicalize_compiler_graph(NvidiaSassLifter().lift(parsed.statements)))
    except (SyntaxError, ValueError, TypeError, KeyError, RuntimeError, MLSwitcherooError) as exc:
      return Err(FrontendLiftFault(source_span=None, node_type="IsaModule", reason=str(exc)))

  def _from_graph(graph: LogicalGraph) -> Result[CompilerDomainError, IsaModule[IsaNode]]:
    """Synthesize NVIDIA SASS text from ``graph`` and parse into an ``IsaModule[IsaNode]``.

    Args:
        graph: Source ``LogicalGraph``.

    Returns:
        ``Ok(IsaModule[IsaNode])`` or ``Err(BackendEmitFault)``.
    """
    try:
      sass_text = NvidiaSassBackend(semantics=semantics).compile(graph)
      parsed_mod = NvidiaSassParser(sass_text).parse()
      return Ok(IsaModule(statements=list(parsed_mod.statements)))
    except (SyntaxError, ValueError, TypeError, KeyError, RuntimeError, MLSwitcherooError) as exc:
      return Err(BackendEmitFault(backend=NvidiaSassBackend.__name__, node_id=None, op_type=None, reason=str(exc)))

  return CheckedIso(to_target=_to_graph, from_target=_from_graph)


def build_rdna_isa_graph_iso(
  semantics: SemanticsManager | None = None,
) -> CheckedIso[IsaModule[IsaNode], LogicalGraph]:
  """Construct a ``CheckedIso[IsaModule[IsaNode], LogicalGraph]`` for AMD RDNA CST `<->` ``LogicalGraph``.

  Args:
      semantics: Optional ``SemanticsManager`` catalog.

  Returns:
      ``CheckedIso[IsaModule[IsaNode], LogicalGraph]`` witness.
  """
  from ml_switcheroo.core.compiler.backends.rdna import RdnaBackend
  from ml_switcheroo.core.compiler.frontends.rdna import RdnaLifter, RdnaParser
  from ml_switcheroo.core.compiler.ir import canonicalize_compiler_graph

  def _to_graph(mod: IsaModule[IsaNode]) -> Result[CompilerDomainError, LogicalGraph]:
    """Lift an AMD RDNA ``IsaModule`` into ``LogicalGraph``.

    Args:
        mod: AMD RDNA ``IsaModule`` CST.

    Returns:
        ``Ok(LogicalGraph)`` or ``Err(FrontendLiftFault)``.
    """
    try:
      parsed = RdnaParser(mod.to_text()).parse()
      return Ok(canonicalize_compiler_graph(RdnaLifter().lift(parsed.statements)))
    except (SyntaxError, ValueError, TypeError, KeyError, RuntimeError, MLSwitcherooError) as exc:
      return Err(FrontendLiftFault(source_span=None, node_type="IsaModule", reason=str(exc)))

  def _from_graph(graph: LogicalGraph) -> Result[CompilerDomainError, IsaModule[IsaNode]]:
    """Synthesize AMD RDNA text from ``graph`` and parse into an ``IsaModule[IsaNode]``.

    Args:
        graph: Source ``LogicalGraph``.

    Returns:
        ``Ok(IsaModule[IsaNode])`` or ``Err(BackendEmitFault)``.
    """
    try:
      rdna_text = RdnaBackend(semantics=semantics).compile(graph)
      parsed_mod = RdnaParser(rdna_text).parse()
      return Ok(IsaModule(statements=list(parsed_mod.statements)))
    except (SyntaxError, ValueError, TypeError, KeyError, RuntimeError, MLSwitcherooError) as exc:
      return Err(BackendEmitFault(backend=RdnaBackend.__name__, node_id=None, op_type=None, reason=str(exc)))

  return CheckedIso(to_target=_to_graph, from_target=_from_graph)


SASS_ISA_GRAPH_ISO: CheckedIso[IsaModule[IsaNode], LogicalGraph] = build_nvidia_sass_isa_graph_iso()
RDNA_ISA_GRAPH_ISO: CheckedIso[IsaModule[IsaNode], LogicalGraph] = build_rdna_isa_graph_iso()

__all__ = [
  "RDNA_ISA_GRAPH_ISO",
  "SASS_ISA_GRAPH_ISO",
  "IsaModule",
  "IsaNode",
  "build_nvidia_sass_isa_graph_iso",
  "build_rdna_isa_graph_iso",
]
