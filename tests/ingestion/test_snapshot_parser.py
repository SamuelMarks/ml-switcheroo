"""Tests for the GhostRef snapshot parser."""

import json
from pathlib import Path

import pytest
from pydantic import JsonValue, ValidationError
from typing_extensions import override

from ml_switcheroo.ingestion.snapshot_parser import (
  FrameworkSnapshot,
  SnapshotArgument,
  SnapshotOperation,
  parse_snapshot_file,
  parse_snapshot_string,
)


@pytest.fixture
def valid_snapshot_data() -> dict[str, JsonValue]:
  """Fixture for valid snapshot JSON data.

  Returns:
      Configured `valid_snapshot_data` fixture value (dict[str, JsonValue]).
  """
  return {
    "framework_name": "pytorch",
    "version": "2.0.0",
    "operations": [
      {
        "name": "torch.nn.Linear",
        "kind": "class",
        "arguments": [
          {"name": "in_features", "type_hint": "int", "default": None, "description": "size of each input sample"},
          {"name": "out_features", "type_hint": "int", "default": None, "description": "size of each output sample"},
          {
            "name": "bias",
            "type_hint": "bool",
            "default": "True",
            "description": "If set to False, the layer will not learn an additive bias.",
          },
        ],
        "returns": "Linear",
        "docstring": "Applies a linear transformation to the incoming data.",
        "is_overload": False,
      }
    ],
    "metadata": {"cuda_available": True},
  }


def test_snapshot_argument_model() -> None:
  """Test SnapshotArgument validation."""
  arg = SnapshotArgument(name="x", type_hint="float", default="0.0")
  assert arg.name == "x"
  assert arg.type_hint == "float"
  assert arg.default == "0.0"

  with pytest.raises(ValidationError):
    SnapshotArgument.model_validate({"type_hint": "float"})  # missing required 'name'


def test_snapshot_operation_model() -> None:
  """Test SnapshotOperation validation."""
  op = SnapshotOperation(name="my_op", kind="function")
  assert op.name == "my_op"
  assert op.kind == "function"
  assert op.arguments == []
  assert op.is_overload is False


def test_framework_snapshot_model(valid_snapshot_data: dict[str, JsonValue]) -> None:
  """Test FrameworkSnapshot validation with full data.

  Args:
      valid_snapshot_data: Input `valid_snapshot_data` parameter value (`dict[str, JsonValue]`).
  """
  snapshot = FrameworkSnapshot.model_validate(valid_snapshot_data)
  assert snapshot.framework_name == "pytorch"
  assert len(snapshot.operations) == 1
  assert snapshot.operations[0].name == "torch.nn.Linear"
  assert snapshot.metadata == {"cuda_available": True}


def test_parse_snapshot_string_valid(valid_snapshot_data: dict[str, JsonValue]) -> None:
  """Test parsing a valid JSON string.

  Args:
      valid_snapshot_data: Input `valid_snapshot_data` parameter value (`dict[str, JsonValue]`).
  """
  json_str = json.dumps(valid_snapshot_data)
  snapshot = parse_snapshot_string(json_str)
  assert snapshot.framework_name == "pytorch"


def test_parse_snapshot_string_invalid_json() -> None:
  """Test parsing an invalid JSON string."""
  with pytest.raises(ValueError, match="Failed to decode JSON string"):
    parse_snapshot_string("{invalid_json: true,")


def test_parse_snapshot_string_invalid_schema() -> None:
  """Test parsing a string that fails schema validation."""
  invalid_data = {"framework_name": "pytorch"}  # Missing version
  with pytest.raises(ValueError, match="Snapshot data does not match expected schema"):
    parse_snapshot_string(json.dumps(invalid_data))


def test_parse_snapshot_file_valid(tmp_path: Path, valid_snapshot_data: dict[str, JsonValue]) -> None:
  """Test parsing a valid JSON file.

  Args:
      tmp_path: Pytest temporary directory path fixture.
      valid_snapshot_data: Input `valid_snapshot_data` parameter value (`dict[str, JsonValue]`).
  """
  file_path = tmp_path / "snapshot.json"
  file_path.write_text(json.dumps(valid_snapshot_data), encoding="utf-8")
  snapshot = parse_snapshot_file(file_path)
  assert snapshot.framework_name == "pytorch"


def test_parse_snapshot_file_not_found(tmp_path: Path) -> None:
  """Test parsing a non-existent file.

  Args:
      tmp_path: Pytest temporary directory path fixture.
  """
  file_path = tmp_path / "does_not_exist.json"
  with pytest.raises(FileNotFoundError, match="Snapshot file not found"):
    parse_snapshot_file(file_path)


def test_parse_snapshot_file_invalid_json(tmp_path: Path) -> None:
  """Test parsing a file with invalid JSON.

  Args:
      tmp_path: Pytest temporary directory path fixture.
  """
  file_path = tmp_path / "bad.json"
  file_path.write_text("{bad: [}", encoding="utf-8")
  with pytest.raises(ValueError, match="Failed to decode JSON from"):
    parse_snapshot_file(file_path)


def test_parse_snapshot_file_invalid_schema(tmp_path: Path) -> None:
  """Test parsing a file with invalid schema.

  Args:
      tmp_path: Pytest temporary directory path fixture.
  """
  file_path = tmp_path / "invalid.json"
  file_path.write_text('{"framework_name": "pytorch"}', encoding="utf-8")
  with pytest.raises(ValueError, match="Snapshot data does not match expected schema"):
    parse_snapshot_file(file_path)


def test_parse_v006_envelope_and_hierarchy() -> None:
  """Test parsing a v0.0.6 SnapshotEnvelope with categories, classes, fields, functions, args, and docstrings."""
  envelope_data: dict[str, JsonValue] = {
    "target": "torch",
    "version": "2.15.0+cpu",
    "schema_version": "2.0.0",
    "generated_at": "2026-11-10T00:00:00Z",
    "categories": {
      "layer": [
        {
          "name": "Linear",
          "api_path": "torch.nn.Linear",
          "kind": "class",
          "docstring": "Applies an affine linear transformation.",
          "returns_type": "NoneType",
          "params": [
            {
              "name": "in_features",
              "annotation": "int",
              "default": None,
              "description": "size of each input sample",
              "kind": "POSITIONAL_OR_KEYWORD",
              "is_mandatory": True,
            },
            {
              "name": "bias",
              "annotation": "bool",
              "default": True,
              "description": "If set to False, the layer will not learn an additive bias.",
              "kind": "POSITIONAL_OR_KEYWORD",
              "is_mandatory": False,
            },
          ],
          "overloads": ["(in_features: int, out_features: int, bias: bool = True)"],
        }
      ],
      "array": [
        {
          "name": "top_level_fn",
          "api_path": "",
          "kind": "function",
          "docstring": "Top-level function without dot in name.",
          "returns_type": "Tensor",
          "params": [
            {
              "name": "x",
              "type_hint": "Tensor",
              "default": "0",
              "description": "Input tensor",
            }
          ],
        }
      ],
      "non_list_ignored": "ignored",
    },
  }
  snapshot = parse_snapshot_string(json.dumps(envelope_data))
  assert snapshot.framework_name == "torch"
  assert snapshot.version == "2.15.0+cpu"
  assert len(snapshot.operations) == 2

  classes = snapshot.classes()
  assert len(classes) == 1
  assert classes[0].name == "Linear"
  assert classes[0].api_path == "torch.nn.Linear"
  assert classes[0].returns == "NoneType"
  assert classes[0].is_overload is True
  assert len(classes[0].fields) == 2
  assert classes[0].fields[0].type_hint == "int"
  assert classes[0].fields[0].annotation == "int"
  assert classes[0].fields[1].default == "True"

  funcs = snapshot.functions()
  assert len(funcs) == 1
  assert funcs[0].name == "top_level_fn"
  assert funcs[0].api_path == "top_level_fn"
  assert funcs[0].arguments[0].annotation == "Tensor"

  hierarchy = snapshot.module_hierarchy()
  assert "torch.nn" in hierarchy
  assert "torch" in hierarchy

  # Branch where kind=='class' and fields is explicitly provided, or api_path is empty on op
  op_direct = SnapshotOperation(name="BareOp", api_path="", kind="class")
  snap_direct = FrameworkSnapshot(framework_name="custom", version="1.0", operations=[op_direct])
  snap_direct.operations[0].api_path = ""
  assert "custom" in snap_direct.module_hierarchy()
  raw_cls_with_fields = SnapshotOperation.model_validate({"name": "ClsWithFields", "kind": "class", "fields": []})
  assert raw_cls_with_fields.fields == []


def test_parse_proven_snapshot_variants(tmp_path: Path) -> None:
  """Verify `parse_proven_snapshot`, cumulative certification, Ghost Protocol v2 fields, and ISA/MLIR adapters.

  Args:
      tmp_path: Pytest temporary directory fixture.
  """
  from unittest.mock import patch

  from ml_ecosystem_snapshots.models import GhostIsaRef, GhostMlirRef, GhostPythonRef, SnapshotEnvelope
  from ml_ecosystem_snapshots.proofs import prove_envelope_valid
  from ml_switcheroo_ir import Err, Invalid, Ok, Valid

  from ml_switcheroo.core.compiler.isa.analysis import IsaAnalyzer, extract_ghost_isa_refs
  from ml_switcheroo.core.compiler.isa.cst import IsaImmediate, IsaInstruction, IsaOperand, IsaRegister
  from ml_switcheroo.frameworks.mlir import MlirAdapter
  from ml_switcheroo.frameworks.nvidia_sass import NvidiaSassAdapter
  from ml_switcheroo.frameworks.rdna import RdnaAdapter
  from ml_switcheroo.frameworks.stablehlo import StableHloAdapter
  from ml_switcheroo.ingestion.snapshot_parser import (
    certify_full_snapshot,
    certify_snapshot_deterministic,
    certify_snapshot_hydrated,
    consolidate_snapshot_ghost_refs,
    parse_proven_snapshot,
    parse_snapshot_envelope_json,
    parse_snapshot_file_result,
    validate_ghost_refs,
  )

  valid_wire: dict[str, JsonValue] = {
    "target": "jax",
    "version": "0.12.1",
    "schema_version": "2.0.0",
    "categories": {
      "array": [
        {
          "name": "divide",
          "api_path": "jax.numpy.divide",
          "kind": "function",
          "domain_type": "python",
          "is_c_extension": True,
          "accepted_kwargs": ["out"],
          "aliases": ["jax.numpy.true_divide"],
          "params": [],
        },
        {
          "name": "divide",
          "api_path": "jax.numpy.divide",
          "kind": "function",
          "domain_type": "python",
          "aliases": ["jnp.divide"],
          "params": [],
        },
      ],
    },
  }
  proven_val = prove_envelope_valid(valid_wire)
  assert isinstance(proven_val, Valid)
  parsed_from_unhydrated = parse_proven_snapshot(proven_val.value)
  assert parsed_from_unhydrated.framework_name == "jax"

  det_res = certify_snapshot_deterministic(valid_wire)
  assert isinstance(det_res, Ok)
  parsed_from_hydrated = parse_proven_snapshot(det_res.value)
  assert len(parsed_from_hydrated.operations) == 1
  assert parsed_from_hydrated.operations[0].is_c_extension is True
  assert parsed_from_hydrated.operations[0].accepted_kwargs == ["out"]
  assert "jnp.divide" in parsed_from_hydrated.operations[0].aliases

  env = SnapshotEnvelope.model_validate(valid_wire)
  assert parse_proven_snapshot(env).framework_name == "jax"

  # parse_snapshot_envelope_json Ok and Err branches
  assert isinstance(parse_snapshot_envelope_json(json.dumps(valid_wire)), Ok)
  assert isinstance(parse_snapshot_envelope_json("{bad json"), Err)
  assert isinstance(parse_snapshot_envelope_json("[]"), Err)

  # Error branches on certification helpers
  assert isinstance(certify_snapshot_hydrated({"target": "", "version": ""}), Err)
  assert isinstance(certify_snapshot_deterministic({"target": "", "version": ""}), Err)
  bad_hyd_wire: dict[str, JsonValue] = {
    "target": "jax",
    "version": "0.12.1",
    "schema_version": "2.0.0",
    "categories": {"array": [{"kind": "function"}, {"name": "only_name"}]},
  }
  assert isinstance(certify_snapshot_hydrated(bad_hyd_wire), Err)
  with pytest.raises(ValueError, match="ProvenSnapshot data does not match expected schema"):
    parse_snapshot_string(json.dumps(bad_hyd_wire))
  # SnapshotEnvelope valid & SnapshotOperation valid, but ExtendedGhostRef hydration fails -> fallback
  unhyd_wire: dict[str, JsonValue] = {
    "target": "jax",
    "version": "0.12.1",
    "schema_version": "2.0.0",
    "categories": {"array": [{"name": "op", "kind": "function", "signature_completeness": "bogus"}]},
  }
  fallback_snap = parse_snapshot_string(json.dumps(unhyd_wire))
  assert fallback_snap.framework_name == "jax"

  leak_wire: dict[str, JsonValue] = {
    "target": "jax",
    "version": "0.12.1",
    "schema_version": "2.0.0",
    "categories": {
      "array": [
        {
          "name": "leak_fn",
          "api_path": "jax.leak_fn",
          "kind": "function",
          "params": [{"name": "x", "default": "<object object at 0x7fff1234abcd>"}],
        }
      ]
    },
  }
  assert isinstance(certify_snapshot_deterministic(leak_wire), Err)

  pkg_dir = tmp_path / "jax"
  pkg_dir.mkdir()
  (pkg_dir / "__init__.py").write_text("def divide(x, y):\n  return x / y\n", encoding="utf-8")
  simple_wire: dict[str, JsonValue] = {
    "target": "jax",
    "version": "0.12.1",
    "schema_version": "2.0.0",
    "categories": {"array": [{"name": "divide", "api_path": "jax.divide", "kind": "function", "params": []}]},
  }
  assert isinstance(certify_full_snapshot(simple_wire, pkg_dir, min_score=0.0), Ok)
  assert isinstance(certify_full_snapshot({"target": "", "version": ""}, pkg_dir), Err)

  # parse_snapshot_file_result Ok & Err branches
  assert isinstance(parse_snapshot_file_result(tmp_path / "missing_snap.json"), Err)
  valid_file = tmp_path / "valid_env.json"
  valid_file.write_text(json.dumps(simple_wire), encoding="utf-8")
  assert isinstance(parse_snapshot_file_result(valid_file), Ok)
  bad_json_f = tmp_path / "bad.json"
  bad_json_f.write_text("{bad", encoding="utf-8")
  assert isinstance(parse_snapshot_file_result(bad_json_f), Err)
  arr_f = tmp_path / "arr.json"
  arr_f.write_text("[]", encoding="utf-8")
  assert isinstance(parse_snapshot_file_result(arr_f), Err)
  bad_schema_f = tmp_path / "bad_schema.json"
  bad_schema_f.write_text('{"framework_name": "x"}', encoding="utf-8")
  assert isinstance(parse_snapshot_file_result(bad_schema_f), Err)
  with patch.object(Path, "read_text", side_effect=OSError("io fail")):
    assert isinstance(parse_snapshot_file_result(valid_file), Err)

  # parse_snapshot_file and parse_snapshot_string non-dict branches
  with pytest.raises(ValueError, match="expected object"):
    parse_snapshot_file(arr_f)
  with pytest.raises(ValueError, match="expected object"):
    parse_snapshot_string("[]")

  # parse_proven_snapshot non-dict / invalid wire defensive branches
  from ml_switcheroo.ingestion import snapshot_parser as sp_mod

  with patch.object(sp_mod, "SNAPSHOT_ENVELOPE_JSON_CODEC") as mock_codec:
    mock_codec.encode.return_value = []
    with pytest.raises(ValueError, match="non-object"):
      parse_proven_snapshot(env)
  with patch.object(sp_mod, "SNAPSHOT_ENVELOPE_JSON_CODEC") as mock_codec2:
    mock_codec2.encode.return_value = {"framework_name": "x", "operations": 123}
    with pytest.raises(ValueError, match="ProvenSnapshot data does not match expected schema"):
      parse_proven_snapshot(env)

  # SnapshotOperation.from_ghost_ref & to_ghost_ref across Python, ISA, MLIR, and ExtendedGhostRef
  py_ref = GhostPythonRef(name="add", api_path="torch.add", kind="function", is_c_extension=True)
  isa_ref = GhostIsaRef(
    name="FFMA",
    api_path="nvidia_sass.FFMA",
    kind="instruction",
    domain_type="instruction",
    operand_signatures=[["R", "R", "R", "R"]],
    issue_rate=2.0,
  )
  mlir_ref = GhostMlirRef(
    name="stablehlo.add",
    api_path="stablehlo.add",
    kind="operation",
    domain_type="operation",
    operands=[],
    attributes={},
  )
  from ml_ecosystem_snapshots.models import ExtendedGhostRef

  ext_ref = ExtendedGhostRef(name="ext", api_path="pkg.ext", kind="function", aliases=["pkg.ext2"])
  with patch.object(sp_mod, "GHOST_REF_JSON_CODEC") as mock_gr_codec:
    mock_gr_codec.encode.return_value = "non_dict"
    assert SnapshotOperation.from_ghost_ref(ext_ref).aliases == ["pkg.ext2"]
  op_py = SnapshotOperation.from_ghost_ref(py_ref)
  op_isa = SnapshotOperation.from_ghost_ref(isa_ref)
  op_mlir = SnapshotOperation.from_ghost_ref(mlir_ref)
  assert op_py.to_ghost_ref().is_ok()
  assert op_isa.to_ghost_ref().is_ok()
  assert op_mlir.to_ghost_ref().is_ok()
  assert len(consolidate_snapshot_ghost_refs([py_ref, py_ref])) == 1

  # validate_ghost_refs NonEmpty[SnapshotDomainError] & Valid
  v_ok = validate_ghost_refs(
    [
      {"name": "FFMA", "kind": "instruction", "domain_type": "instruction", "issue_rate": 2.0},
      {"name": "stablehlo.add", "kind": "operation", "domain_type": "operation"},
    ]
  )
  assert isinstance(v_ok, Valid)
  assert len(v_ok.value) == 2
  v_err = validate_ghost_refs([{"kind": "function"}, {"name": "missing_kind"}])
  assert isinstance(v_err, Invalid)
  assert len(v_err.errors) == 2

  # ISA analysis + NvidiaSass / RDNA / MLIR / StableHLO Ghost Protocol v2 integration
  sass_snap = FrameworkSnapshot(framework_name="nvidia_sass", version="1.0", operations=[op_isa])
  extracted_isa = extract_ghost_isa_refs(sass_snap)
  assert "FFMA" in extracted_isa
  assert "FFMA" in extract_ghost_isa_refs([isa_ref])
  assert extract_ghost_isa_refs(None) == {}

  class _MemOperand(IsaOperand):
    """Custom non-register/non-immediate ISA operand for testing `'OP'` token classification."""

    @override
    def to_text(self) -> str:
      """Render custom operand text.

      Returns:
          Literal `'[R0]'`.
      """
      return "[R0]"

  good_inst = IsaInstruction(
    opcode="FFMA",
    operands=[IsaRegister("R0"), IsaRegister("R1"), IsaRegister("R2"), IsaRegister("R3")],
  )
  bad_inst = IsaInstruction(opcode="FFMA", operands=[IsaImmediate(1.0), _MemOperand()])
  unknown_inst = IsaInstruction(opcode="NOP")
  assert IsaAnalyzer.estimate_block_cycles([good_inst, unknown_inst], extracted_isa) == 1.5
  assert IsaAnalyzer.validate_operand_signatures([good_inst, unknown_inst], extracted_isa) == []
  sig_diags = IsaAnalyzer.validate_operand_signatures([bad_inst], extracted_isa)
  assert len(sig_diags) == 1

  from ml_switcheroo.frameworks.base import FrameworkSnapshot as AdapterFrameworkSnapshot

  sass_adapter = NvidiaSassAdapter()
  sass_adapter._snapshot_data = AdapterFrameworkSnapshot.from_raw(
    {
      "version": "1.0",
      "categories": {
        "isa": [
          {
            "name": "FFMA",
            "api_path": "nvidia_sass.FFMA",
            "kind": "instruction",
            "domain_type": "instruction",
            "operand_signatures": [["R", "R", "R", "R"]],
            "issue_rate": 2.0,
          }
        ]
      },
    }
  )
  sass_graph = sass_adapter.parse_nvidia_sass_to_graph(
    "L_0:\n  FFMA R0, R1, R2, R3;\n  BRA L_0;\nL_1:\n  FFMA R4, R1, R2, R3;\n"
  )
  assert any(n.attributes.get("issue_rate") == 2.0 for n in sass_graph.nodes.values())

  rdna_adapter = RdnaAdapter()
  rdna_adapter._snapshot_data = AdapterFrameworkSnapshot.from_raw(
    {
      "version": "1.0",
      "categories": {
        "isa": [
          {
            "name": "v_fmac_f32",
            "api_path": "rdna.v_fmac_f32",
            "kind": "instruction",
            "domain_type": "instruction",
            "operand_signatures": [["V", "V", "V"]],
            "issue_rate": 1.0,
          }
        ]
      },
    }
  )
  rdna_graph = rdna_adapter.parse_rdna_to_graph(
    "L_0:\n  v_fmac_f32 v0, v1, v2\n  s_branch L_0\nL_1:\n  v_fmac_f32 v3, v1, v2\n"
  )
  assert any(n.attributes.get("operand_arity") == 3 for n in rdna_graph.nodes.values())

  mlir_adapter_snap = AdapterFrameworkSnapshot.from_raw(
    {
      "version": "1.0",
      "categories": {
        "ops": [
          {
            "name": "stablehlo.add",
            "api_path": "stablehlo.add",
            "kind": "operation",
            "domain_type": "operation",
          }
        ]
      },
    }
  )
  mlir_adapter = MlirAdapter()
  mlir_adapter._snapshot_data = None
  assert mlir_adapter.get_operation_specs() == {}
  mlir_adapter._snapshot_data = mlir_adapter_snap
  assert "stablehlo.add" in mlir_adapter.get_operation_specs()

  shlo_adapter = StableHloAdapter()
  shlo_adapter._snapshot_data = None
  assert shlo_adapter.get_operation_specs() == {}
  shlo_adapter._snapshot_data = mlir_adapter_snap
  assert "stablehlo.add" in shlo_adapter.get_operation_specs()

  # Remaining branch parity across snapshot_parser & isa/analysis
  from ml_ecosystem_snapshots import SnapshotEnvelopeFault
  from ml_ecosystem_snapshots.models import GhostRef as BaseGhostRef
  from ml_switcheroo_ir import NonEmpty

  from ml_switcheroo.core.compiler.isa.analysis import enrich_isa_node_attrs

  multi_batch = sp_mod._first_batch_error(
    NonEmpty(head=SnapshotEnvelopeFault(reason="a"), tail=(SnapshotEnvelopeFault(reason="b"),))
  )
  assert multi_batch is not None
  stub_err_wire: dict[str, JsonValue] = {
    "target": "jax",
    "version": "0.12.1",
    "schema_version": "2.0.0",
    "categories": {"array": [{"name": "def", "api_path": "jax.def", "kind": "function", "params": []}]},
  }
  assert isinstance(certify_snapshot_deterministic(stub_err_wire), Err)
  assert isinstance(certify_snapshot_deterministic(bad_hyd_wire), Err)
  plain_op = SnapshotOperation(name="priv_op", kind="function", is_public=False)
  assert plain_op.is_public is False
  assert isinstance(plain_op.to_ghost_ref(), Ok)
  assert enrich_isa_node_attrs("none_spec", None) == {"inferred_from": "none_spec"}
  base_gref = BaseGhostRef(name="plain", api_path="pkg.plain", kind="function")
  assert SnapshotOperation.from_ghost_ref(base_gref).name == "plain"
  ing_mlir_snap = FrameworkSnapshot(framework_name="mlir", version="1.0", operations=[op_mlir])
  assert len(ing_mlir_snap.mlir_operations()) == 1

  non_isa_inst_op = SnapshotOperation(name="fake_inst", kind="instruction", domain_type="python")
  mixed_ing_snap = FrameworkSnapshot(framework_name="sass", version="1.0", operations=[op_isa, non_isa_inst_op])
  assert "FFMA" in extract_ghost_isa_refs(mixed_ing_snap)
  assert "FFMA" in extract_ghost_isa_refs([isa_ref, py_ref])

  class _DemoAnalyzer(IsaAnalyzer):
    """Subclass setting `CMP_OPCODE` to test unmapped kind branch."""

    CMP_OPCODE = "ISETP"

  assert _DemoAnalyzer.analyze_block("UnmappedKind", [IsaInstruction(opcode="ISETP", operands=[IsaImmediate(4)])]) == {}
  multi_sig_isa = GhostIsaRef(
    name="MOV",
    api_path="sass.MOV",
    kind="instruction",
    domain_type="instruction",
    operand_signatures=[["IMM"], ["R"]],
  )
  assert (
    IsaAnalyzer.validate_operand_signatures(
      [IsaInstruction(opcode="MOV", operands=[IsaRegister("R0")])],
      {"MOV": multi_sig_isa},
    )
    == []
  )

  # Exercise v0.0.10 list returns, is_mandatory=None, inferred domain_type/operand_signatures, and elements()
  arg_none_mand = SnapshotArgument.model_validate({"name": "x", "is_mandatory": None})
  assert arg_none_mand.is_mandatory is False

  op_list_ret_with_type = SnapshotOperation.model_validate(
    {
      "name": "arith.addf",
      "kind": "operation",
      "returns": [{"name": "result", "type": "AnyFloat"}],
      "returns_type": "AnyFloat",
      "domain_metadata": {"dialect": "arith"},
    }
  )
  assert op_list_ret_with_type.returns == "AnyFloat"
  assert op_list_ret_with_type.domain_type == "operation"

  op_list_ret_no_type = SnapshotOperation.model_validate(
    {
      "name": "multi_res",
      "kind": "operation",
      "returns": [{"name": "r0", "type": "f32"}, {"name": "r1", "type": ""}, "i32", "", 123],
      "returns_type": None,
    }
  )
  assert op_list_ret_no_type.returns == "f32, i32"

  op_list_ret_empty = SnapshotOperation.model_validate(
    {
      "name": "void_op",
      "kind": "operation",
      "returns": [{"name": "r0"}],
      "returns_type": None,
    }
  )
  assert op_list_ret_empty.returns is None

  op_isa_inferred = SnapshotOperation.model_validate(
    {
      "name": "v_dual_add_f32",
      "kind": "instruction",
      "domain_metadata": {"operand_signatures": [["VGPR", "VGPR", "VGPR"], "skip"]},
    }
  )
  assert op_isa_inferred.domain_type == "instruction"
  assert op_isa_inferred.operand_signatures == [["VGPR", "VGPR", "VGPR"]]

  elem_op = SnapshotOperation(name="div", kind="element")
  macro_elem_op = SnapshotOperation(name="frac", kind="function")
  dsl_snap = FrameworkSnapshot(
    framework_name="latex_dsl",
    version="0.0.6",
    operations=[elem_op, macro_elem_op, plain_op],
    categories={"elements": [macro_elem_op]},
  )
  assert dsl_snap.elements() == [elem_op, macro_elem_op]
