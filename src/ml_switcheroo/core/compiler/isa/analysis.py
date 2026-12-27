"""Unified ISA Instruction Analyzer with Ghost Protocol v2 `GhostIsaRef` Grounding.

Provides a declarative, data-driven base analyzer for extracting high-level
semantic parameters (loop bounds, kernel sizes, feature dimensions), cycle
throughput estimates (`issue_rate`), and operand signature validation
(`operand_signatures`) from hardware ISA basic blocks and `GhostIsaRef` records.
"""

from __future__ import annotations

import typing

from ml_ecosystem_snapshots.models import GhostIsaRef, GhostRef
from ml_switcheroo_ir import Ok

from ml_switcheroo.core.compiler.isa.cst import IsaImmediate, IsaInstruction, IsaNode, IsaRegister
from ml_switcheroo.frameworks.base import FrameworkSnapshot as AdapterFrameworkSnapshot
from ml_switcheroo.ingestion.snapshot_parser import FrameworkSnapshot as IngestionFrameworkSnapshot


def extract_ghost_isa_refs(
  source: AdapterFrameworkSnapshot | IngestionFrameworkSnapshot | typing.Sequence[GhostRef] | None,
) -> dict[str, GhostIsaRef]:
  """Extract Ghost Protocol v2 `GhostIsaRef` (`domain_type` `'isa'` or `'instruction'`) keyed by mnemonic.

  Args:
      source: Optional adapter/ingestion `FrameworkSnapshot` or sequence of upstream `GhostRef` models.

  Returns:
      Dictionary mapping uppercase and exact instruction mnemonics to `GhostIsaRef` instances.
  """
  if source is None:
    return {}
  out: dict[str, GhostIsaRef] = {}
  if isinstance(source, AdapterFrameworkSnapshot):
    for ref in source.isa_instructions():
      out[ref.name] = ref
      out[ref.name.upper()] = ref
      out[ref.name.lower()] = ref
    return out
  if isinstance(source, IngestionFrameworkSnapshot):
    for op in source.instructions():
      hydrated = op.to_ghost_ref()
      if isinstance(hydrated, Ok) and isinstance(hydrated.value, GhostIsaRef):
        ref = hydrated.value
        out[ref.name] = ref
        out[ref.name.upper()] = ref
        out[ref.name.lower()] = ref
    return out

  for item in source:
    if isinstance(item, GhostIsaRef):
      out[item.name] = item
      out[item.name.upper()] = item
      out[item.name.lower()] = item
  return out


def enrich_isa_node_attrs(
  inferred_from: str,
  isa_spec: GhostIsaRef | None,
) -> dict[str, str | float | int]:
  """Build `LogicalNode` attributes enriched with `GhostIsaRef.issue_rate` and `operand_signatures`.

  Args:
      inferred_from: Provenance label string.
      isa_spec: Optional `GhostIsaRef` instruction specification.

  Returns:
      Attribute dictionary containing `inferred_from` and optional `issue_rate` / `operand_arity`.
  """
  attrs: dict[str, str | float | int] = {"inferred_from": inferred_from}
  if isa_spec is not None and isa_spec.issue_rate is not None:
    attrs["issue_rate"] = isa_spec.issue_rate
  if isa_spec is not None and isa_spec.operand_signatures:
    attrs["operand_arity"] = len(isa_spec.operand_signatures[0])
  return attrs


def _classify_isa_operand_token(operand: IsaNode) -> str:
  """Classify an `IsaNode` operand into its Ghost Protocol v2 signature class (`'REG'` or `'IMM'`).

  Args:
      operand: Parsed `IsaNode` operand.

  Returns:
      `'IMM'` for immediates, `'REG'` for registers, or `'OP'` fallback.
  """
  if isinstance(operand, IsaImmediate):
    return "IMM"
  if isinstance(operand, IsaRegister):
    return "REG"
  return "OP"


class IsaAnalyzer:
  """Base analyzer for reverse-engineering op metadata and throughput from ISA instructions.

  Attributes:
      CMP_OPCODE: Comparison opcode mnemonic (`str`).
      IMMEDIATE_TYPE: Concrete immediate CST class (`type[IsaImmediate]`).
      LOOP_PARAMETER_RULES: Mapping of op kind to `(named_key, positional_key)` (`typing.Mapping[str, tuple[str, str]]`).
  """

  CMP_OPCODE: str = ""
  IMMEDIATE_TYPE: type[IsaImmediate] = IsaImmediate
  LOOP_PARAMETER_RULES: typing.Mapping[str, tuple[str, str]] = {}

  @classmethod
  def analyze_block(
    cls,
    kind: str,
    instructions: typing.Sequence[IsaInstruction],
  ) -> dict[str, str | int | float]:
    """Extract metadata from a block of instructions based on the operation kind.

    Args:
        kind: The operation type (e.g. ``"Conv2d"``, ``"Linear"``).
        instructions: Sequence of ISA instruction nodes inside the basic block.

    Returns:
        Dictionary of extracted parameters (e.g., ``{"kernel_size": 3, "arg_2": 3}``).
    """
    metadata: dict[str, str | int | float] = {}
    loop_limits: list[int | float] = []

    cmp_upper = cls.CMP_OPCODE.upper()
    for inst in instructions:
      if inst.opcode.upper() == cmp_upper:
        loop_limits.extend(op.value for op in inst.operands if isinstance(op, cls.IMMEDIATE_TYPE))

    if not loop_limits:
      return metadata

    rule = cls.LOOP_PARAMETER_RULES.get(kind)
    if rule is not None:
      named_key, positional_key = rule
      limit_val = max(loop_limits)
      metadata[named_key] = limit_val
      metadata[positional_key] = limit_val

    return metadata

  @classmethod
  def estimate_block_cycles(
    cls,
    instructions: typing.Sequence[IsaInstruction],
    isa_refs: typing.Mapping[str, GhostIsaRef],
  ) -> float:
    """Estimate basic-block issue cycles using `GhostIsaRef.issue_rate` throughput metadata.

    Args:
        instructions: Sequence of `IsaInstruction` nodes in the basic block.
        isa_refs: Mapping of instruction mnemonics to `GhostIsaRef` definitions.

    Returns:
        Estimated clock cycles (`sum(1.0 / issue_rate)` defaulting to `1.0` cycle when unspecified).
    """
    total_cycles = 0.0
    for inst in instructions:
      base_mnemonic = inst.opcode.split(".")[0]
      spec = isa_refs.get(inst.opcode) or isa_refs.get(base_mnemonic)
      if spec is not None and spec.issue_rate is not None and spec.issue_rate > 0.0:
        total_cycles += 1.0 / spec.issue_rate
      else:
        total_cycles += 1.0
    return total_cycles

  @classmethod
  def validate_operand_signatures(
    cls,
    instructions: typing.Sequence[IsaInstruction],
    isa_refs: typing.Mapping[str, GhostIsaRef],
  ) -> list[str]:
    """Validate instruction operand counts and classes against `GhostIsaRef.operand_signatures`.

    Args:
        instructions: Sequence of `IsaInstruction` CST nodes to check.
        isa_refs: Mapping of instruction mnemonics to `GhostIsaRef` definitions.

    Returns:
        List of diagnostic strings for instructions violating all allowed `operand_signatures`.
    """
    diagnostics: list[str] = []
    for inst in instructions:
      base_mnemonic = inst.opcode.split(".")[0]
      spec = isa_refs.get(inst.opcode) or isa_refs.get(base_mnemonic)
      if spec is None or not spec.operand_signatures:
        continue
      actual_classes = [_classify_isa_operand_token(op) for op in inst.operands]
      matched = False
      for allowed_sig in spec.operand_signatures:
        if len(allowed_sig) != len(actual_classes):
          continue
        if all(
          expected.upper() in ("ANY", actual) or (actual == "REG" and expected.upper().startswith(("R", "V", "S", "G")))
          for actual, expected in zip(actual_classes, allowed_sig, strict=True)
        ):
          matched = True
          break
      if not matched:
        diagnostics.append(
          f"Instruction '{inst.opcode}' operands {actual_classes} do not match signatures {spec.operand_signatures}"
        )
    return diagnostics
