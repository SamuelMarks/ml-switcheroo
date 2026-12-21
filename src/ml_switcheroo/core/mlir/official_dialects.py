"""Official MLIR Dialects Catalog Loader.

Loads all 44 official MLIR dialects (2,310 operations) directly from
``ml_ecosystem_snapshots`` (``mlir_v23.1.8.json`` and ``mlir_exhaustive.json``)
without duplicating local JSON payloads inside ``ml_switcheroo``.
"""

from __future__ import annotations

import importlib.resources as resources
import json

from pydantic import JsonValue

from ml_switcheroo.core.mlir.dialect import OpSchema


def _collect_ops_from_snapshot_payload(payload: JsonValue, ops_set: set[str]) -> None:
  """Collect qualified ``<dialect>.<op>`` operation names from a snapshot or exhaustive MLIR JSON payload.

  Args:
      payload: Parsed JSON document from ``mlir_v23.1.8.json`` or ``mlir_exhaustive.json``.
      ops_set: Mutable set accumulating canonical ``<dialect>.<op>`` names.
  """
  records: list[JsonValue] = []
  if isinstance(payload, list):
    records = payload
  elif isinstance(payload, dict):
    raw_cats = payload.get("categories")
    if isinstance(raw_cats, dict):
      raw_ops = raw_cats.get("operations")
      if isinstance(raw_ops, list):
        records = raw_ops

  for item in records:
    if isinstance(item, dict):
      api_path = item.get("api_path")
      if isinstance(api_path, str) and "." in api_path:
        ops_set.add(api_path)


def _load_official_ops() -> dict[str, OpSchema]:
  """Load all official MLIR operations from ``ml_ecosystem_snapshots`` bundles.

  Returns:
      Mapping of qualified MLIR operation names (e.g. ``'arith.addi'``) to ``OpSchema`` instances.
  """
  ops_set: set[str] = set()
  v23_path = resources.files("ml_ecosystem_snapshots.snapshots").joinpath("mlir_v23.1.8.json")
  with v23_path.open("r", encoding="utf-8") as handle:
    _collect_ops_from_snapshot_payload(json.load(handle), ops_set)

  exhaustive_path = resources.files("ml_ecosystem_snapshots.frameworks").joinpath("mlir_exhaustive.json")
  with exhaustive_path.open("r", encoding="utf-8") as handle:
    _collect_ops_from_snapshot_payload(json.load(handle), ops_set)

  return {op_name: OpSchema(name=op_name) for op_name in sorted(ops_set)}


OFFICIAL_OPS: dict[str, OpSchema] = _load_official_ops()

__all__ = ["OFFICIAL_OPS"]
