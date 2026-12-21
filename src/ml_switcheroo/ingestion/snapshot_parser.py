"""Parser and Cumulative Certification Pipeline for Ghost Protocol v2 & `ProvenSnapshot` (`v0.0.10`).

Integrates ``ml_ecosystem_snapshots`` ``v0.0.10`` codecs, semigroups, and cumulative proof witnesses:

- ``SNAPSHOT_ENVELOPE_JSON_CODEC`` and ``GHOST_REF_JSON_CODEC`` wire serialization
- ``GHOST_REF_CONSOLIDATION_SEMIGROUP`` alias/overload consolidation
- Cumulative ``ProvenSnapshot`` phases (``prove_envelope_valid`` -> ``upgrade_to_hydrated`` ->
  ``upgrade_to_deterministic`` -> ``certify_snapshot_pipeline``)
- Ghost Protocol v2 domain specializations (``GhostPythonRef``, ``GhostIsaRef``, ``GhostMlirRef``)
"""

from __future__ import annotations

import json
import typing
from pathlib import Path

from ml_ecosystem_snapshots.errors import (
  HydrationBatchFault,
  SnapshotDomainError,
  SnapshotEnvelopeFault,
  SnapshotNotFoundFault,
)
from ml_ecosystem_snapshots.models import (
  ExtendedGhostRef,
  GhostIsaRef,
  GhostMlirRef,
  GhostPythonRef,
  GhostRef,
  SnapshotEnvelope,
)
from ml_ecosystem_snapshots.proofs import (
  DeterministicSnapshotPhase,
  EnvelopeAndHydratedPhase,
  EnvelopeValidPhase,
  FullyCertifiedSnapshotPhase,
  ProvenSnapshot,
  certify_snapshot_pipeline,
  prove_envelope_valid,
  upgrade_to_deterministic,
  upgrade_to_hydrated,
)
from ml_ecosystem_snapshots.serialization import hydrate_ghost_ref
from ml_ecosystem_snapshots.typeclasses import (
  GHOST_REF_CONSOLIDATION_SEMIGROUP,
  GHOST_REF_JSON_CODEC,
  SNAPSHOT_ENVELOPE_JSON_CODEC,
  ghost_ref_canonical_key,
)
from ml_switcheroo_ir import Err, Invalid, NonEmpty, Ok, Result, Valid, Validation
from ml_switcheroo_ir.typeclasses import traverse_validation_ne
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator


def _first_batch_error(errors: NonEmpty[SnapshotDomainError]) -> SnapshotDomainError:
  """Collapse a ``NonEmpty[SnapshotDomainError]`` into a single ``SnapshotDomainError``.

  Args:
      errors: Non-empty batch of ``SnapshotDomainError`` values.

  Returns:
      Single ``SnapshotDomainError`` when ``tail`` is empty, or ``HydrationBatchFault`` preserving all faults.
  """
  if not errors.tail:
    return errors.head
  return HydrationBatchFault(
    category="snapshot",
    reasons=NonEmpty(head=str(errors.head), tail=tuple(str(err) for err in errors.tail)),
  )


class SnapshotArgument(BaseModel):
  """Represent a single argument or class field in a GhostRef operation."""

  model_config = ConfigDict(extra="ignore")

  name: str = Field(..., description="Name of the argument.")
  type_hint: str | None = Field(None, description="String representation of the type hint.")
  annotation: str | None = Field(None, description="Raw type annotation from snapshot inspection.")
  default: str | None = Field(None, description="String representation of the default value, if any.")
  default_factory: str | None = Field(None, description="Default factory expression if applicable.")
  description: str | None = Field(None, description="Docstring description for this argument.")
  kind: str = Field("POSITIONAL_OR_KEYWORD", description="Parameter kind classification.")
  is_mandatory: bool = Field(False, description="Whether the argument is mandatory.")
  allowed_dtypes: list[str] | None = Field(None, description="Permitted tensor dtypes if constrained.")
  allowed_values: list[JsonValue] | None = Field(None, description="Permitted literal values if constrained.")
  rank_constraint: str | int | None = Field(None, description="Tensor rank constraint if specified.")
  standardized_name: str | None = Field(None, description="Normalized ODL standard argument name.")

  @model_validator(mode="before")
  @classmethod
  def _normalize_argument_fields(
    cls,
    data: dict[str, JsonValue] | typing.Mapping[str, JsonValue],
  ) -> dict[str, JsonValue]:
    """Synchronize `annotation` and `type_hint` and normalize scalar defaults to strings.

    Args:
        data: Raw dictionary of argument properties.

    Returns:
        Normalized argument dictionary.
    """
    out: dict[str, JsonValue] = dict(data)
    if out.get("is_mandatory") is None:
      out["is_mandatory"] = False
    if out.get("annotation") is not None and out.get("type_hint") is None:
      out["type_hint"] = str(out["annotation"])
    if out.get("type_hint") is not None and out.get("annotation") is None:
      out["annotation"] = str(out["type_hint"])
    raw_default = out.get("default")
    if raw_default is not None and not isinstance(raw_default, str):
      out["default"] = str(raw_default)
    return out


_OpFieldValue: typing.TypeAlias = JsonValue | SnapshotArgument | list[SnapshotArgument]


def _format_operation_returns(raw_returns: _OpFieldValue, raw_returns_type: _OpFieldValue) -> str | None:
  """Normalize wire `returns` (string or list of `GhostResult` dicts) and `returns_type` into `str | None`.

  Args:
      raw_returns: Raw `returns` field from a serialized `GhostRef` or JSON envelope.
      raw_returns_type: Raw `returns_type` field from a serialized `GhostRef` or JSON envelope.

  Returns:
      Canonical string representation of the operation return type, or `None`.
  """
  if isinstance(raw_returns, str):
    return raw_returns
  if isinstance(raw_returns, list):
    if isinstance(raw_returns_type, str) and raw_returns_type:
      return raw_returns_type
    parts: list[str] = []
    for item in raw_returns:
      if isinstance(item, dict):
        item_type = item.get("type")
        if isinstance(item_type, str) and item_type:
          parts.append(item_type)
      elif isinstance(item, str) and item:
        parts.append(item)
    return ", ".join(parts) if parts else None
  if raw_returns_type is not None:
    return str(raw_returns_type)
  return None


def _infer_operation_domain_metadata(out: dict[str, _OpFieldValue]) -> None:
  """Populate omitted `domain_type` and `operand_signatures` from `kind` and `domain_metadata`.

  Args:
      out: Mutable dictionary of raw `SnapshotOperation` fields being normalized.
  """
  raw_kind = out.get("kind")
  if out.get("domain_type") is None and isinstance(raw_kind, str):
    kind_lower = raw_kind.lower()
    if kind_lower == "instruction":
      out["domain_type"] = "instruction"
    elif kind_lower == "operation":
      out["domain_type"] = "operation"
  raw_dom_meta = out.get("domain_metadata")
  if out.get("operand_signatures") is None and isinstance(raw_dom_meta, dict):
    raw_sigs = raw_dom_meta.get("operand_signatures")
    if isinstance(raw_sigs, list):
      parsed_sigs: list[JsonValue] = [[str(tok) for tok in sig] for sig in raw_sigs if isinstance(sig, list)]
      out["operand_signatures"] = parsed_sigs


class SnapshotOperation(BaseModel):
  """Represent a single API, ISA instruction, or MLIR operation in a framework snapshot."""

  model_config = ConfigDict(extra="ignore")

  name: str = Field(..., description="Operation or instruction identifier.")
  api_path: str = Field("", description="Fully qualified import or dialect path of the symbol.")
  kind: str = Field(..., description="Type of entry ('function', 'class', 'instruction', 'operation').")
  domain_type: str | None = Field(
    None,
    description="Ghost Protocol v2 domain tag ('python', 'isa', 'instruction', 'mlir', 'operation').",
  )
  arguments: list[SnapshotArgument] = Field(default_factory=list, description="List of arguments.")
  fields: list[SnapshotArgument] = Field(
    default_factory=list, description="List of fields or constructor parameters for class definitions."
  )
  returns: str | None = Field(None, description="String representation of the return type.")
  returns_description: str | None = Field(None, description="Docstring description of the return value.")
  docstring: str | None = Field(None, description="Full docstring of the operation.")
  is_overload: bool = Field(False, description="Whether this is an overload of another function.")
  has_varargs: bool = Field(False, description="Whether the callable accepts variadic positional arguments.")
  is_public: bool = Field(True, description="Whether the symbol is part of the public API surface.")
  is_c_extension: bool = Field(False, description="Whether the symbol is implemented as a native C extension.")
  accepted_kwargs: list[str] | None = Field(
    None,
    description="Explicitly accepted keyword parameter names for C-extension or kwargs callables.",
  )
  aliases: list[str] = Field(default_factory=list, description="Alternative qualified paths for the symbol.")
  operand_signatures: list[list[str]] | None = Field(
    None,
    description="Explicit hardware register/immediate operand signatures from GhostIsaRef.",
  )
  issue_rate: float | None = Field(
    None,
    description="Hardware instruction throughput per clock cycle from GhostIsaRef.",
  )
  operands: list[JsonValue] | None = Field(
    None,
    description="MLIR operation operand descriptors from GhostMlirRef.",
  )
  attributes: dict[str, JsonValue] | list[JsonValue] | None = Field(
    None,
    description="MLIR operation attribute descriptors from GhostMlirRef.",
  )

  @model_validator(mode="before")
  @classmethod
  def _normalize_operation_fields(
    cls,
    data: dict[str, _OpFieldValue] | typing.Mapping[str, _OpFieldValue],
  ) -> dict[str, _OpFieldValue]:
    """Normalize Ghost Protocol v2 `params`, `returns`, `api_path`, `is_public`, `domain_type`, and `fields`.

    Args:
        data: Raw dictionary of operation properties.

    Returns:
        Normalized operation dictionary.
    """
    out: dict[str, _OpFieldValue] = dict(data)
    if "arguments" not in out and isinstance(out.get("params"), list):
      out["arguments"] = out["params"]
    out["returns"] = _format_operation_returns(out.get("returns"), out.get("returns_type"))
    _infer_operation_domain_metadata(out)
    if not out.get("api_path") and isinstance(out.get("name"), str):
      out["api_path"] = out["name"]
    if out.get("is_public") is None:
      out["is_public"] = True
    raw_kind = out.get("kind")
    if isinstance(raw_kind, str) and raw_kind.lower() == "class" and "fields" not in out:
      out["fields"] = out.get("arguments", [])
    raw_overloads = out.get("overloads")
    if isinstance(raw_overloads, list) and len(raw_overloads) > 0 and "is_overload" not in out:
      out["is_overload"] = True
    return out

  @classmethod
  def from_ghost_ref(cls, ref: GhostRef) -> SnapshotOperation:
    """Convert an upstream `v0.0.10` `GhostRef` (`GhostPythonRef` / `GhostIsaRef` / `GhostMlirRef`) into `SnapshotOperation`.

    Args:
        ref: Hydrated `GhostRef` or specialized v2 subclass.

    Returns:
        Populated `SnapshotOperation` preserving Python, ISA, and MLIR v2 metadata.
    """
    if isinstance(ref, ExtendedGhostRef):
      encoded = GHOST_REF_JSON_CODEC.encode(ref)
      if isinstance(encoded, dict):
        payload: dict[str, JsonValue] = dict(encoded)
      else:
        payload = ref.model_dump(mode="json", exclude_none=True)
    else:
      payload = ref.model_dump(mode="json", exclude_none=True)
    if isinstance(ref, GhostPythonRef):
      payload["domain_type"] = ref.domain_type
      payload["is_c_extension"] = ref.is_c_extension
      payload["accepted_kwargs"] = [kw for kw in ref.accepted_kwargs] if ref.accepted_kwargs is not None else None
      payload["aliases"] = [al for al in ref.aliases] if ref.aliases is not None else []
    elif isinstance(ref, GhostIsaRef):
      payload["domain_type"] = ref.domain_type
      payload["operand_signatures"] = (
        [[s for s in sig] for sig in ref.operand_signatures] if ref.operand_signatures is not None else None
      )
      payload["issue_rate"] = ref.issue_rate
    elif isinstance(ref, GhostMlirRef):
      payload["domain_type"] = ref.domain_type
    elif isinstance(ref, ExtendedGhostRef):
      payload["is_c_extension"] = ref.is_c_extension
      payload["accepted_kwargs"] = [kw for kw in ref.accepted_kwargs] if ref.accepted_kwargs is not None else None
      payload["aliases"] = [al for al in ref.aliases] if ref.aliases is not None else []
    return cls.model_validate(payload)

  def to_ghost_ref(self) -> Result[SnapshotDomainError, ExtendedGhostRef]:
    """Hydrate this `SnapshotOperation` into a typed `ExtendedGhostRef` (`GhostPythonRef`/`GhostIsaRef`/`GhostMlirRef`).

    Returns:
        `Ok(ExtendedGhostRef)` or `Err(SnapshotDomainError)`.
    """
    accepted_wire: JsonValue = [kw for kw in self.accepted_kwargs] if self.accepted_kwargs is not None else None
    aliases_wire: list[JsonValue] = [al for al in self.aliases]
    raw: dict[str, JsonValue] = {
      "name": self.name,
      "api_path": self.api_path or self.name,
      "kind": self.kind,
      "params": [arg.model_dump(mode="json", exclude_none=True) for arg in self.arguments],
      "docstring": self.docstring,
      "has_varargs": self.has_varargs,
      "is_public": self.is_public,
      "is_c_extension": self.is_c_extension,
      "accepted_kwargs": accepted_wire,
      "aliases": aliases_wire,
      "returns_type": self.returns,
      "returns_description": self.returns_description,
    }
    if self.domain_type is not None:
      raw["domain_type"] = self.domain_type
    if self.operand_signatures is not None:
      sigs_wire: list[JsonValue] = [[s for s in sig] for sig in self.operand_signatures]
      raw["operand_signatures"] = sigs_wire
    if self.issue_rate is not None:
      raw["issue_rate"] = self.issue_rate
    if self.operands is not None:
      raw["operands"] = self.operands
    if self.attributes is not None:
      raw["attributes"] = self.attributes
    hydrated: Result[SnapshotDomainError, ExtendedGhostRef] = hydrate_ghost_ref(raw)
    return hydrated


class FrameworkSnapshot(BaseModel):
  """Represent a complete GhostRef snapshot of a machine learning framework or compiler ISA."""

  model_config = ConfigDict(extra="ignore")

  framework_name: str = Field(..., description="Name of the framework (e.g., 'pytorch', 'jax').")
  version: str = Field(..., description="Version of the framework at the time of the snapshot.")
  schema_version: str = Field("2.0.0", description="Snapshot schema version.")
  generated_at: str | None = Field(None, description="ISO-8601 timestamp when the snapshot was extracted.")
  operations: list[SnapshotOperation] = Field(default_factory=list, description="List of operations in the framework.")
  categories: dict[str, list[SnapshotOperation]] = Field(
    default_factory=dict, description="Categorized operations map from SnapshotEnvelope."
  )
  metadata: dict[str, JsonValue] = Field(default_factory=dict, description="Additional environment metadata.")

  @model_validator(mode="before")
  @classmethod
  def _normalize_envelope_fields(
    cls,
    data: (
      dict[str, JsonValue | SnapshotOperation | list[SnapshotOperation]]
      | typing.Mapping[str, JsonValue | SnapshotOperation | list[SnapshotOperation]]
    ),
  ) -> dict[str, JsonValue | SnapshotOperation | list[SnapshotOperation]]:
    """Normalize `target` and `categories` envelope fields into `framework_name` and `operations`.

    Args:
        data: Raw dictionary of framework snapshot properties.

    Returns:
        Normalized framework snapshot dictionary.
    """
    out: dict[str, JsonValue | SnapshotOperation | list[SnapshotOperation]] = dict(data)
    if "framework_name" not in out and isinstance(out.get("target"), str):
      out["framework_name"] = out["target"]
    raw_cats = out.get("categories")
    if out.get("operations") is None and isinstance(raw_cats, dict):
      flat_ops: list[JsonValue] = []
      cleaned_cats: dict[str, JsonValue] = {}
      for cat_key, cat_items in raw_cats.items():
        if isinstance(cat_items, list):
          flat_ops.extend(cat_items)
          cleaned_cats[cat_key] = cat_items
      out["operations"] = flat_ops
      out["categories"] = cleaned_cats
    elif out.get("operations") is None:
      out["operations"] = []
    return out

  def module_hierarchy(self) -> dict[str, list[SnapshotOperation]]:
    """Group all snapshot operations by their parent module path.

    Returns:
        Dictionary mapping module dot-paths to the operations defined in that module.
    """
    hierarchy: dict[str, list[SnapshotOperation]] = {}
    for op in self.operations:
      full_path = op.api_path if op.api_path else op.name
      mod_path = full_path.rsplit(".", 1)[0] if "." in full_path else self.framework_name
      hierarchy.setdefault(mod_path, []).append(op)
    return hierarchy

  def classes(self) -> list[SnapshotOperation]:
    """Return all class definitions present in the snapshot.

    Returns:
        List of `SnapshotOperation` entries with `kind.lower() == 'class'`.
    """
    return [op for op in self.operations if op.kind.lower() == "class"]

  def functions(self) -> list[SnapshotOperation]:
    """Return all function and method definitions present in the snapshot.

    Returns:
        List of `SnapshotOperation` entries with `kind.lower() in ('function', 'method')`.
    """
    return [op for op in self.operations if op.kind.lower() in ("function", "method")]

  def instructions(self) -> list[SnapshotOperation]:
    """Return all Ghost Protocol v2 ISA instruction entries (`domain_type` `'isa'`/`'instruction'` or `kind == 'instruction'`).

    Returns:
        List of hardware instruction `SnapshotOperation` entries.
    """
    return [op for op in self.operations if op.domain_type in ("isa", "instruction") or op.kind.lower() == "instruction"]

  def mlir_operations(self) -> list[SnapshotOperation]:
    """Return all Ghost Protocol v2 MLIR operation entries (`domain_type` `'mlir'`/`'operation'` or `kind == 'operation'`).

    Returns:
        List of MLIR dialect `SnapshotOperation` entries.
    """
    return [op for op in self.operations if op.domain_type in ("mlir", "operation") or op.kind.lower() == "operation"]

  def elements(self) -> list[SnapshotOperation]:
    """Return all Ghost Protocol v2 document DSL entries (`categories['elements']` or `kind == 'element'`).

    Returns:
        List of document DSL `SnapshotOperation` entries.
    """
    elem_cat = self.categories.get("elements", [])
    return [op for op in self.operations if op.kind.lower() == "element" or op in elem_cat]


def consolidate_snapshot_ghost_refs(refs: typing.Sequence[GhostRef]) -> tuple[GhostRef, ...]:
  """Consolidate duplicate/alias `GhostRef` entries via `GHOST_REF_CONSOLIDATION_SEMIGROUP`.

  Args:
      refs: Sequence of `GhostRef` items to consolidate by canonical key.

  Returns:
      Deterministic tuple of consolidated `GhostRef` instances in first-seen key order.
  """
  merged_by_key: dict[tuple[str, ...], GhostRef] = {}
  for ref in refs:
    key = ghost_ref_canonical_key(ref)
    if key in merged_by_key:
      merged_by_key[key] = GHOST_REF_CONSOLIDATION_SEMIGROUP.combine(merged_by_key[key], ref)
    else:
      merged_by_key[key] = ref
  return tuple(merged_by_key.values())


def certify_snapshot_hydrated(
  raw: SnapshotEnvelope | typing.Mapping[str, JsonValue],
) -> Result[SnapshotDomainError, ProvenSnapshot[EnvelopeAndHydratedPhase]]:
  """Certify `raw` through `prove_envelope_valid` -> `upgrade_to_hydrated`.

  Args:
      raw: `SnapshotEnvelope` or raw JSON dictionary.

  Returns:
      `Ok(ProvenSnapshot[EnvelopeAndHydratedPhase])` or `Err(SnapshotDomainError)`.
  """
  env_val = prove_envelope_valid(raw)
  if isinstance(env_val, Invalid):
    return Err(_first_batch_error(env_val.errors))
  hyd_val = upgrade_to_hydrated(env_val.value)
  if isinstance(hyd_val, Invalid):
    return Err(_first_batch_error(hyd_val.errors))
  return Ok(hyd_val.value)


def certify_snapshot_deterministic(
  raw: SnapshotEnvelope | typing.Mapping[str, JsonValue],
) -> Result[SnapshotDomainError, ProvenSnapshot[DeterministicSnapshotPhase]]:
  """Certify `raw` through `prove_envelope_valid` -> `upgrade_to_hydrated` -> `upgrade_to_deterministic`.

  Args:
      raw: `SnapshotEnvelope` or raw JSON dictionary.

  Returns:
      `Ok(ProvenSnapshot[DeterministicSnapshotPhase])` or `Err(SnapshotDomainError)`.
  """
  hyd_res = certify_snapshot_hydrated(raw)
  if isinstance(hyd_res, Err):
    return hyd_res
  det_val = upgrade_to_deterministic(hyd_res.value)
  if isinstance(det_val, Invalid):
    return Err(_first_batch_error(det_val.errors))
  return Ok(det_val.value)


def certify_full_snapshot(
  raw: SnapshotEnvelope | typing.Mapping[str, JsonValue],
  source_dir: Path,
  min_score: float = 100.0,
  *,
  target_prefix: str = "",
  strict_c_extensions: bool = False,
) -> Result[SnapshotDomainError, ProvenSnapshot[FullyCertifiedSnapshotPhase]]:
  """Certify `raw` to `ProvenSnapshot[FullyCertifiedSnapshotPhase]` via `certify_snapshot_pipeline`.

  Args:
      raw: `SnapshotEnvelope` or raw JSON dictionary.
      source_dir: Python package source directory for compliance auditing.
      min_score: Minimum compliance score percentage threshold (default: `100.0`).
      target_prefix: Optional target module prefix filter.
      strict_c_extensions: Whether C-extension opaque signatures count against compliance.

  Returns:
      `Ok(ProvenSnapshot[FullyCertifiedSnapshotPhase])` or `Err(SnapshotDomainError)`.
  """
  outcome = certify_snapshot_pipeline(
    raw,
    source_dir,
    min_score=min_score,
    target_prefix=target_prefix,
    strict_c_extensions=strict_c_extensions,
  )
  if isinstance(outcome, Invalid):
    return Err(_first_batch_error(outcome.errors))
  return Ok(outcome.value)


def parse_snapshot_envelope_json(
  json_data: str,
) -> Result[SnapshotDomainError, ProvenSnapshot[DeterministicSnapshotPhase]]:
  """Decode `json_data` via `SNAPSHOT_ENVELOPE_JSON_CODEC` and certify to `DeterministicSnapshotPhase`.

  Args:
      json_data: Raw UTF-8 JSON envelope string.

  Returns:
      `Ok(ProvenSnapshot[DeterministicSnapshotPhase])` or `Err(SnapshotDomainError)`.
  """
  try:
    wire: JsonValue = json.loads(json_data)
  except json.JSONDecodeError as exc:
    return Err(SnapshotEnvelopeFault(reason=f"Invalid JSON syntax: {exc}"))
  decoded = SNAPSHOT_ENVELOPE_JSON_CODEC.decode(wire)
  if isinstance(decoded, Err):
    return Err(SnapshotEnvelopeFault(reason=str(decoded.error)))
  return certify_snapshot_deterministic(decoded.value)


def _decode_raw_snapshot_dict(raw_dict: dict[str, JsonValue]) -> FrameworkSnapshot:
  """Hydrate `raw_dict` via `SNAPSHOT_ENVELOPE_JSON_CODEC` when valid, or `FrameworkSnapshot` schema.

  Args:
      raw_dict: Parsed top-level JSON dictionary.

  Returns:
      Validated `FrameworkSnapshot` instance.

  Raises:
      ValueError: If `raw_dict` fails `FrameworkSnapshot` schema validation.
  """
  if "target" in raw_dict and isinstance(raw_dict.get("categories"), dict):
    env_dec = SNAPSHOT_ENVELOPE_JSON_CODEC.decode(raw_dict)
    if isinstance(env_dec, Ok):
      hyd_res = certify_snapshot_hydrated(env_dec.value)
      if isinstance(hyd_res, Ok):
        return parse_proven_snapshot(hyd_res.value)
      return parse_proven_snapshot(env_dec.value)
  try:
    return FrameworkSnapshot.model_validate(raw_dict)
  except ValidationError as exc:
    raise ValueError(f"Snapshot data does not match expected schema: {exc}") from exc


def parse_snapshot_file_result(file_path: str | Path) -> Result[SnapshotDomainError, FrameworkSnapshot]:
  """Purely parse a snapshot JSON file into `Result[SnapshotDomainError, FrameworkSnapshot]`.

  Args:
      file_path: Filesystem path to the JSON snapshot file.

  Returns:
      `Ok(FrameworkSnapshot)` or `Err(SnapshotDomainError)`.
  """
  path = Path(file_path)
  if not path.is_file():
    return Err(SnapshotNotFoundFault(target=path.stem, searched_paths=(str(path),)))
  try:
    raw_text = path.read_text(encoding="utf-8")
  except OSError as exc:
    return Err(SnapshotEnvelopeFault(reason=f"Failed reading {path}: {exc}"))
  try:
    data: JsonValue = json.loads(raw_text)
  except json.JSONDecodeError as exc:
    return Err(SnapshotEnvelopeFault(reason=f"Failed to decode JSON from {path}: {exc}"))
  if not isinstance(data, dict):
    return Err(SnapshotEnvelopeFault(reason=f"Expected JSON object in {path}, got {type(data).__name__}"))
  try:
    return Ok(_decode_raw_snapshot_dict(data))
  except ValueError as exc:
    return Err(SnapshotEnvelopeFault(reason=str(exc)))


def parse_snapshot_file(file_path: str | Path) -> FrameworkSnapshot:
  """Parse a GhostRef snapshot JSON file into a `FrameworkSnapshot`.

  Args:
      file_path: Path to the JSON snapshot file.

  Returns:
      Validated `FrameworkSnapshot` object.

  Raises:
      FileNotFoundError: If `file_path` does not exist.
      ValueError: If `file_path` contains invalid JSON or fails schema validation.
  """
  path = Path(file_path)
  if not path.is_file():
    raise FileNotFoundError(f"Snapshot file not found: {path}")
  try:
    raw_text = path.read_text(encoding="utf-8")
    data: JsonValue = json.loads(raw_text)
  except json.JSONDecodeError as exc:
    raise ValueError(f"Failed to decode JSON from {path}: {exc}") from exc
  if not isinstance(data, dict):
    raise ValueError(f"Snapshot data does not match expected schema: expected object, got {type(data).__name__}")
  return _decode_raw_snapshot_dict(data)


def parse_snapshot_string(json_data: str) -> FrameworkSnapshot:
  """Parse a GhostRef snapshot JSON string into a `FrameworkSnapshot`.

  Args:
      json_data: Raw JSON string representing the snapshot.

  Returns:
      Validated `FrameworkSnapshot` object.

  Raises:
      ValueError: If `json_data` is invalid JSON or fails schema validation.
  """
  try:
    data: JsonValue = json.loads(json_data)
  except json.JSONDecodeError as exc:
    raise ValueError(f"Failed to decode JSON string: {exc}") from exc
  if not isinstance(data, dict):
    raise ValueError(f"Snapshot data does not match expected schema: expected object, got {type(data).__name__}")
  return _decode_raw_snapshot_dict(data)


def parse_proven_snapshot(snapshot: ProvenSnapshot[EnvelopeValidPhase] | SnapshotEnvelope) -> FrameworkSnapshot:
  """Convert a `v0.0.10` `ProvenSnapshot` or `SnapshotEnvelope` into a `FrameworkSnapshot`.

  Args:
      snapshot: `ProvenSnapshot` (any covariant phase `>= EnvelopeValidPhase`) or `SnapshotEnvelope`.

  Returns:
      Hydrated `FrameworkSnapshot` model preserving Ghost Protocol v2 fields.

  Raises:
      ValueError: If wire serialization fails `FrameworkSnapshot` validation.
  """
  if isinstance(snapshot, ProvenSnapshot):
    if snapshot.hydrated_categories:
      cat_ops: dict[str, list[SnapshotOperation]] = {}
      flat_ops: list[SnapshotOperation] = []
      for cat_name, refs in snapshot.hydrated_categories:
        consolidated = consolidate_snapshot_ghost_refs(refs)
        converted = [SnapshotOperation.from_ghost_ref(ref) for ref in consolidated]
        cat_ops[str(cat_name)] = converted
        flat_ops.extend(converted)
      return FrameworkSnapshot(
        framework_name=str(snapshot.target),
        version=str(snapshot.version),
        schema_version=snapshot.envelope.schema_version,
        operations=flat_ops,
        categories=cat_ops,
      )
    wire_val = SNAPSHOT_ENVELOPE_JSON_CODEC.encode(snapshot.envelope)
  else:
    wire_val = SNAPSHOT_ENVELOPE_JSON_CODEC.encode(snapshot)

  if not isinstance(wire_val, dict):
    raise ValueError("ProvenSnapshot data does not match expected schema: non-object wire representation")
  try:
    return FrameworkSnapshot.model_validate(wire_val)
  except ValidationError as exc:
    raise ValueError(f"ProvenSnapshot data does not match expected schema: {exc}") from exc


def validate_ghost_refs(
  raw_refs: typing.Sequence[typing.Mapping[str, JsonValue]],
) -> Validation[NonEmpty[SnapshotDomainError], tuple[GhostRef, ...]]:
  """Validate raw `GhostRef` dictionaries via `hydrate_ghost_ref`, accumulating `NonEmpty[SnapshotDomainError]`.

  Args:
      raw_refs: Sequence of raw `GhostRef` dictionaries (`python`, `isa`/`instruction`, or `mlir`/`operation`).

  Returns:
      `Valid(tuple_of_consolidated_GhostRef)` if all entries conform, or `Invalid(NonEmpty[SnapshotDomainError])`.
  """

  def _check_one(payload: typing.Mapping[str, JsonValue]) -> Validation[NonEmpty[SnapshotDomainError], GhostRef]:
    """Hydrate a single raw `GhostRef` mapping into `Validation[NonEmpty[SnapshotDomainError], GhostRef]`.

    Args:
        payload: Raw operation/instruction dictionary.

    Returns:
        `Valid(GhostRef)` or `Invalid(NonEmpty(SnapshotDomainError, ()))`.
    """
    normalized: dict[str, JsonValue] = dict(payload)
    if not isinstance(normalized.get("kind"), str) or not str(normalized.get("kind")).strip():
      return Invalid(NonEmpty(head=SnapshotEnvelopeFault(reason="GhostRef missing required 'kind' field.")))
    if "api_path" not in normalized and isinstance(normalized.get("name"), str):
      normalized["api_path"] = normalized["name"]
    hydrated: Result[SnapshotDomainError, ExtendedGhostRef] = hydrate_ghost_ref(normalized)
    if isinstance(hydrated, Err):
      return Invalid(NonEmpty(head=hydrated.error))
    return Valid(hydrated.value)

  traversed: Validation[NonEmpty[SnapshotDomainError], tuple[GhostRef, ...]] = traverse_validation_ne(
    raw_refs, _check_one
  )
  if isinstance(traversed, Valid):
    return Valid(consolidate_snapshot_ghost_refs(traversed.value))
  return traversed


__all__ = [
  "FrameworkSnapshot",
  "SnapshotArgument",
  "SnapshotOperation",
  "certify_full_snapshot",
  "certify_snapshot_deterministic",
  "certify_snapshot_hydrated",
  "consolidate_snapshot_ghost_refs",
  "parse_proven_snapshot",
  "parse_snapshot_envelope_json",
  "parse_snapshot_file",
  "parse_snapshot_file_result",
  "parse_snapshot_string",
  "validate_ghost_refs",
]
