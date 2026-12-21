"""Tests for official MLIR dialects."""

import importlib.resources as resources
import json

from ml_switcheroo.core.mlir.official_dialects import OFFICIAL_OPS, _collect_ops_from_snapshot_payload


def test_official_ops_exist() -> None:
  """Verify `OFFICIAL_OPS` loads all official MLIR operations from `ml_ecosystem_snapshots`."""
  assert len(OFFICIAL_OPS) > 0

  v23_path = resources.files("ml_ecosystem_snapshots.snapshots").joinpath("mlir_v23.1.8.json")
  with v23_path.open("r", encoding="utf-8") as f:
    v23_doc = json.load(f)
  for item in v23_doc["categories"]["operations"]:
    assert item["api_path"] in OFFICIAL_OPS

  exhaustive_path = resources.files("ml_ecosystem_snapshots.frameworks").joinpath("mlir_exhaustive.json")
  with exhaustive_path.open("r", encoding="utf-8") as f:
    exhaustive_list = json.load(f)
  for item in exhaustive_list:
    assert item["api_path"] in OFFICIAL_OPS

  extra_set: set[str] = set()
  _collect_ops_from_snapshot_payload("ignored_scalar", extra_set)
  _collect_ops_from_snapshot_payload({"categories": "bad"}, extra_set)
  _collect_ops_from_snapshot_payload({"categories": {"operations": "bad"}}, extra_set)
  _collect_ops_from_snapshot_payload(["not_a_dict", {"api_path": "no_dot"}], extra_set)
  assert extra_set == set()
