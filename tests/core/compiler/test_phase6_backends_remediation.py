"""Phase 6 verification tests across bridged, WAT, IR, C++, MLIR, StableHLO, and Visual backends."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import libcst as cst
import pytest
from ml_switcheroo_ir import (
  DType,
  Invalid,
  LogicalEdge,
  LogicalGraph,
  LogicalNode,
  NonEmpty,
)
from ml_switcheroo_ir.validation.core import ValidationError, ValidationLevel
from pydantic import JsonValue

from ml_switcheroo.core.compiler.backend import coerce_to_acyclic_proven
from ml_switcheroo.core.compiler.backends.compiler_bridge import compile_proven_graph_with_backend
from ml_switcheroo.core.compiler.backends.cpp import CppBackend
from ml_switcheroo.core.compiler.backends.html import HtmlBackend
from ml_switcheroo.core.compiler.backends.ir import PROVEN_GRAPH_JSON_IR_ISO, PROVEN_GRAPH_PYTHON_IR_ISO, IrBackend
from ml_switcheroo.core.compiler.backends.mlir_backend import MlirBackend
from ml_switcheroo.core.compiler.backends.stablehlo import STABLEHLO_MODULE_GRAPH_ISO, StableHloBackend
from ml_switcheroo.core.compiler.backends.visual_latex import LatexBackend
from ml_switcheroo.core.compiler.backends.visual_tikz import TikzBackend
from ml_switcheroo.core.compiler.backends.wasm_backend import WasmBackend
from ml_switcheroo.core.compiler.frontends.ir import IrFrontend, IrJsonParser
from ml_switcheroo.core.latex.parser import LatexParser
from ml_switcheroo.core.mlir.cst import AttributeNode, OperationNode
from ml_switcheroo.core.mlir.emitter_expr import build_mlir_escape_trivia
from ml_switcheroo.core.mlir.generator import MlirToPythonGenerator
from ml_switcheroo.core.mlir.parser import MlirParser
from ml_switcheroo.core.mlir.stablehlo_emitter import StableHloEmitter
from ml_switcheroo.core.wasm.cst import WatParser
from ml_switcheroo.frameworks.ir import IrAdapter
from ml_switcheroo.semantics.manager import SemanticsManager


def test_compiler_bridge_schema_invalid_and_wat_scalar_ops() -> None:
  """Verify `compiler_bridge` emits schema-error escape hatches and `WasmBackend` supports scalar f32 ops."""
  g = LogicalGraph(
    name="SchemaFailNet",
    nodes={"x": LogicalNode("x", "Input"), "y": LogicalNode("y", "Relu")},
    edges=[LogicalEdge("x", "y")],
  )
  proven = coerce_to_acyclic_proven(g)
  inv = Invalid(
    errors=NonEmpty(
      head=ValidationError(node_id="y", attribute="op", message="schema mismatch", level=ValidationLevel.ERROR)
    )
  )
  with patch("ml_switcheroo.core.compiler.backends.compiler_bridge.validate_graph_schema", return_value=inv):
    out = compile_proven_graph_with_backend(proven, target="cuda")
  assert "// <SWITCHEROO_FAILED_TO_TRANS>" in out
  assert "schema mismatch" in out

  # Exercise all scalar f32 WAT opcodes + positional target_idx ordering + WatParser roundtrip
  wat_g = LogicalGraph(
    name="ScalarWat",
    nodes={
      "z_lhs": LogicalNode("z_lhs", "Input"),
      "a_rhs": LogicalNode("a_rhs", "Input"),
      "sub": LogicalNode("sub", "Sub"),
      "div": LogicalNode("div", "Div"),
      "abs": LogicalNode("abs", "Abs"),
      "neg": LogicalNode("neg", "Neg"),
      "sqrt": LogicalNode("sqrt", "Sqrt"),
      "mn": LogicalNode("mn", "Min"),
      "mx": LogicalNode("mx", "Max"),
      "out": LogicalNode("out", "Output"),
    },
    edges=[
      LogicalEdge("z_lhs", "sub"),
      LogicalEdge("a_rhs", "sub"),
      LogicalEdge("sub", "div"),
      LogicalEdge("a_rhs", "div", target_idx=1),
      LogicalEdge("div", "abs"),
      LogicalEdge("abs", "neg"),
      LogicalEdge("neg", "sqrt"),
      LogicalEdge("sqrt", "mn", target_idx=0),
      LogicalEdge("a_rhs", "mn", target_idx=1),
      LogicalEdge("mn", "mx", target_idx=0),
      LogicalEdge("z_lhs", "mx", target_idx=1),
      LogicalEdge("mx", "out"),
    ],
  )
  wat_text = WasmBackend().compile(wat_g)
  for expected in ("f32.sub", "f32.div", "f32.abs", "f32.neg", "f32.sqrt", "f32.min", "f32.max"):
    assert expected in wat_text
  # In topological sort, `a_rhs` is `$arg0` and `z_lhs` is `$arg1`, so `z_lhs - a_rhs` pushes `$arg1` then `$arg0`
  sub_idx = wat_text.index("f32.sub")
  gets_before_sub = [line.strip() for line in wat_text[:sub_idx].splitlines() if "local.get" in line]
  assert gets_before_sub[:2] == ["local.get $arg1", "local.get $arg0"]
  assert len(WatParser(wat_text).parse().functions) == 1


def test_ir_positional_order_typed_attributes_and_adapter_config() -> None:
  """Verify `IrBackend`, `IrFrontend`, and `IrAdapter` preserve non-commutative operand order and attribute types."""
  g = LogicalGraph(
    name="NonCommutativeSub",
    nodes={
      "y_first": LogicalNode("y_first", "Input"),
      "a_second": LogicalNode("a_second", "Input"),
      "diff": LogicalNode(
        "diff",
        "Sub",
        attributes={
          "scale": 2.5,
          "axes": [0, 1],
          "flags": [True, False],
          "floats": [1.5, 2.5],
          "labels": ["u", "v"],
          "raw_bytes": b"abc",
        },
      ),
      "out": LogicalNode("out", "Output"),
    },
    edges=[
      LogicalEdge("y_first", "diff"),
      LogicalEdge("a_second", "diff"),
      LogicalEdge("diff", "out"),
    ],
    inputs=["y_first", "a_second"],
    outputs=["out"],
  )

  # Direct helper coverage for dict / None / mixed attributes
  assert IrBackend._serialize_attr_json({"b": 1, "a": None}) == {"a": None, "b": 1}
  assert IrJsonParser._coerce_json_attr({"k": 1}) == '{"k": 1}'
  assert IrJsonParser._coerce_json_attr(None) == "None"

  json_ir = IrBackend(format="json").compile(g)
  parsed_json = json.loads(json_ir)
  diff_entry = next(n for n in parsed_json["nodes"] if n["id"] == "diff")
  assert diff_entry["inputs"] == ["y_first", "a_second"]
  assert diff_entry["attributes"]["scale"] == 2.5
  assert diff_entry["attributes"]["axes"] == [0, 1]
  assert diff_entry["attributes"]["flags"] == [True, False]
  assert diff_entry["attributes"]["floats"] == [1.5, 2.5]
  assert diff_entry["attributes"]["labels"] == ["u", "v"]
  assert any(e.get("target_idx") == 1 for e in parsed_json["edges"])

  lifted_json = IrFrontend(json_ir).parse_to_graph()
  assert lifted_json.nodes["diff"].inputs == ["y_first", "a_second"]
  assert lifted_json.nodes["diff"].attributes["axes"] == [0, 1]

  # Explicit edges without `inputs` array preserving `target_idx`
  explicit_only = json.dumps(
    {
      "name": "ExplicitSlots",
      "nodes": [
        {"id": "y", "op_type": "Input"},
        {"id": "x", "op_type": "Input"},
        {"id": "sub", "op_type": "Sub"},
      ],
      "edges": [
        {"source": "x", "target": "sub", "target_idx": 1},
        {"source": "y", "target": "sub", "target_idx": 0},
        {"source": "z_auto", "target": "y"},
      ],
    }
  )
  parsed_explicit = IrJsonParser().parse(explicit_only)
  sub_edges = [e for e in parsed_explicit.edges if e.target == "sub"]
  assert [(e.source, e.target_idx) for e in sorted(sub_edges, key=lambda item: item.target_idx)] == [
    ("y", 0),
    ("x", 1),
  ]

  py_ir = IrBackend(format="python").compile(g)
  assert "target_idx=1" in py_ir
  lifted_py = IrFrontend(py_ir).parse_to_graph()
  assert lifted_py.nodes["diff"].inputs == ["y_first", "a_second"]

  proven = coerce_to_acyclic_proven(g)
  assert PROVEN_GRAPH_JSON_IR_ISO.to_target(proven).is_ok()
  assert PROVEN_GRAPH_PYTHON_IR_ISO.to_target(proven).is_ok()

  ir_adapter = IrAdapter()
  assert "op_type='Input'" in ir_adapter.test_config["convert_input"]
  assert "kind=" not in ir_adapter.test_config["convert_input"]


def test_cpp_backend_edge_wiring_semantics_attrs_and_escape_hatches(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Verify `CppBackend` wires edges when `node.inputs` is empty, forwards attrs, and emits escape hatches.

  Args:
      tmp_path: Isolated temporary directory for synthetic ODL test definitions.
      monkeypatch: Pytest monkeypatch fixture isolating `resolve_semantics_dir`.
  """
  monkeypatch.setattr("ml_switcheroo.semantics.manager.resolve_semantics_dir", lambda: tmp_path)
  sem = SemanticsManager()
  sem.update_definition(
    "CustomCppOp",
    {"variants": {"cpp": {"api": "at::special_i0"}, "torch": {"api": "torch.special_i0"}}},
  )
  sem.update_definition(
    "CustomTorchTopOp",
    {"variants": {"torch": {"api": "torch.frexp"}}},
  )
  sem.update_definition(
    "CustomTorchKnownLeaf",
    {"variants": {"torch": {"api": "torch.nn.functional.gelu"}}},
  )
  sem.update_definition(
    "UnmappedOtherFrameworkOp",
    {"variants": {"jax": {"api": "jax.numpy.unwrap"}}},
  )
  sem.update_definition(
    "TorchStatefulClassOp",
    {"variants": {"torch": {"api": "torch.nn.CustomLayer"}}},
  )
  sem.update_definition(
    "TorchNestedSubmoduleOp",
    {"variants": {"torch": {"api": "torch.linalg.custom_unknown"}}},
  )

  backend_no_sem = CppBackend(semantics=None)
  assert backend_no_sem._resolve_aten_symbol("TotallyUnknownOp") is None

  backend = CppBackend(semantics=sem)
  assert backend._resolve_aten_symbol("TotallyUnknownOp") is None
  assert backend._resolve_aten_symbol("TorchStatefulClassOp") is None
  assert backend._resolve_aten_symbol("TorchNestedSubmoduleOp") is None
  with patch.object(sem, "get_definition", return_value=("Bad", {"variants": "not_a_dict"})):
    assert backend._resolve_aten_symbol("MalformedDefOp") is None
  g = LogicalGraph(
    name="CppFullTest",
    nodes={
      "x": LogicalNode("x", "Input"),
      "s1": LogicalNode("s1", "sum", attributes={"dim": 1, "axis": "symbolic", "keepdim": True, "note": "ignored"}),
      "c1": LogicalNode("c1", "CustomCppOp"),
      "c2": LogicalNode("c2", "CustomTorchTopOp"),
      "c3": LogicalNode("c3", "CustomTorchKnownLeaf"),
      "lin": LogicalNode("lin", "Linear", attributes={"in_features": 4, "out_features": 2}),
      "unk": LogicalNode("unk", "UnmappedOtherFrameworkOp"),
      "out": LogicalNode("out", "Output"),
    },
    edges=[
      LogicalEdge("x", "s1"),
      LogicalEdge("s1", "c1"),
      LogicalEdge("c1", "c2"),
      LogicalEdge("c2", "c3"),
      LogicalEdge("c3", "lin"),
      LogicalEdge("c3", "unk"),
      LogicalEdge("c3", "out"),
    ],
  )
  cpp_code = backend.compile(g)
  assert "torch::sum(x, 1, true)" in cpp_code
  assert "at::special_i0(s1)" in cpp_code
  assert "torch::frexp(c1)" in cpp_code
  assert "torch::gelu(c2)" in cpp_code
  assert cpp_code.count("// <SWITCHEROO_FAILED_TO_TRANS>") == 2
  assert "Stateful layer 'Linear'" in cpp_code
  assert "UnmappedOtherFrameworkOp" in cpp_code
  assert "torch::linear" not in cpp_code


def test_mlir_and_stablehlo_operand_wiring_binops_block_args_and_escape_hatches() -> None:
  """Verify MLIR/StableHLO SSA operand wiring, Python infix binops, `@main` block args, and roundtrip parsing."""
  g = LogicalGraph(
    name="MlirShloGraph",
    nodes={
      "x": LogicalNode(
        "x",
        "Input",
        shape_metadata=(2, 4),
        dtype=DType.float32,
        attributes={"leading_trivia": "# input tensor x"},
      ),
      "y": LogicalNode("y", "Input", shape_metadata=(2, 4), dtype=DType.float32),
      "add": LogicalNode("add", "Add", shape_metadata=(2, 4), dtype=DType.float32),
      "mystery": LogicalNode("mystery", "MysteryCustomOp", shape_metadata=(2, 4), dtype=DType.float32),
      "out": LogicalNode("out", "Output"),
    },
    edges=[
      LogicalEdge("x", "add", target_idx=0),
      LogicalEdge("y", "add", target_idx=1),
      LogicalEdge("add", "mystery"),
      LogicalEdge("mystery", "out"),
    ],
  )

  mlir_text = MlirBackend().compile(g)
  assert '(%x, %y) {type = "Add"}' in mlir_text
  assert "(!sw.unknown, !sw.unknown) -> tensor<2x4xf32>" in mlir_text
  assert '"sw.return" (%mystery) : (!sw.unknown) -> ()' in mlir_text
  parsed_mlir = MlirParser(mlir_text).parse()
  assert len(parsed_mlir.body.operations) == 1

  shlo_backend = StableHloBackend(semantics=SemanticsManager())
  shlo_text = shlo_backend.compile(g)
  assert "func.func @main(%x: tensor<2x4xf32>, %y: tensor<2x4xf32>)" in shlo_text
  assert "// input tensor x" in shlo_text
  assert "dense<0.0>" not in shlo_text
  assert "%add = stablehlo.add %x, %y : tensor<2x4xf32>" in shlo_text
  assert "// <SWITCHEROO_FAILED_TO_TRANS>" in shlo_text
  assert "stablehlo.custom_call %add" in shlo_text
  assert "return %mystery" in shlo_text

  # Verify both `STABLEHLO_MODULE_GRAPH_ISO` and parsed custom `func.func @main(%x: ...)` lift `Input` params
  proven = coerce_to_acyclic_proven(
    LogicalGraph(
      nodes={
        "x": LogicalNode("x", "Input"),
        "a": LogicalNode("a", "Abs"),
        "out": LogicalNode("out", "Output"),
      },
      edges=[LogicalEdge("x", "a"), LogicalEdge("a", "out")],
    )
  )
  shlo_mod = shlo_backend.compile_to_module(proven)
  iso_graph_res = STABLEHLO_MODULE_GRAPH_ISO.to_target(shlo_mod)
  assert iso_graph_res.is_ok()

  parsed_shlo = MlirParser(shlo_backend.compile_proven(proven)).parse()
  gen_py = MlirToPythonGenerator().generate(parsed_shlo).code
  assert "def main(x" in gen_py

  # Verify `StableHloEmitter` lowers Python infix `+`, `-`, `*`, `/`, `@`, `**` without semantics injection
  shlo_emitter = StableHloEmitter(SemanticsManager())
  py_binops = cst.parse_module(
    "def f(a: Tensor, b: Tensor) -> Tensor:\n"
    "    c = (a + b) - (a * b)\n"
    "    d = (c / b) @ (a ** b)\n"
    "    u = unmapped_pkg.op(d)\n"
    "    return u\n"
  )
  emitted_binops = shlo_emitter.convert(py_binops).to_text()
  for expected_op in (
    "stablehlo.add",
    "stablehlo.subtract",
    "stablehlo.multiply",
    "stablehlo.divide",
    "stablehlo.dot",
    "stablehlo.power",
    "// <SWITCHEROO_FAILED_TO_TRANS>",
  ):
    assert expected_op in emitted_binops
  assert "stablehlo.add (" not in emitted_binops  # no invalid custom-op operand parens

  # Already-escaped `sw.op` idempotence in `_resolve_sw_op`
  pre_escaped = OperationNode(
    name="sw.op",
    attributes=[AttributeNode(name="type", value='"unmapped.x"')],
    leading_trivia=build_mlir_escape_trivia("x", "stablehlo", "r", "h"),
  )
  assert shlo_emitter._resolve_sw_op(pre_escaped) is pre_escaped

  class _NoneApiLegacySem:
    """Minimal legacy semantics stub returning `api: None` on `stablehlo` variant."""

    def get_definition(self, name: str) -> tuple[str, dict[str, JsonValue]] | None:
      """Return a definition with `api=None` for `stablehlo`.

      Args:
          name: Lookup API name.

      Returns:
          Tuple with `api=None`.
      """
      _ = name
      return ("Op", {"variants": {"stablehlo": {"api": None}}})

  assert StableHloEmitter(_NoneApiLegacySem())._lookup_stablehlo_op("binop.add") == "stablehlo.add"


def test_visual_backends_latex_escaping_midl_fallback_multi_edge_and_shapes(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Verify TikZ/LaTeX special character escaping, inline `midl` macros, multi-input edges, and shapes.

  Args:
      monkeypatch: Pytest monkeypatch fixture.
  """
  long_val = "alpha_beta_gamma_delta_epsilon_50%_&1_#2_$3_{4}_^5_~6"
  g = LogicalGraph(
    name="Visual_DAG",
    nodes={
      "in1": LogicalNode("in1", "Input", shape_metadata=(2, 8)),
      "in2": LogicalNode("in2", "Input", shape_metadata=(2, 8)),
      "func_add": LogicalNode(
        "func_add",
        "func_add",
        shape_metadata=(2, 8),
        attributes={"note": long_val},
      ),
      "fc": LogicalNode("fc", "Linear", shape_metadata=(2, 4)),
      "out": LogicalNode("out", "Output"),
    },
    edges=[
      LogicalEdge("in1", "func_add", target_idx=0),
      LogicalEdge("in2", "func_add", target_idx=1),
      LogicalEdge("func_add", "fc", target_idx=0),
      LogicalEdge("in2", "fc", target_idx=1),
      LogicalEdge("fc", "out"),
    ],
  )
  monkeypatch.setattr(
    g,
    "_pending_edges",
    [LogicalEdge("in1", "func_add", target_idx=0)],
    raising=False,
  )

  tikz_code = TikzBackend().compile(g)
  assert "epsilon\\_50\\%\\_\\&1\\_\\#2\\_\\$3\\_\\{4\\}\\_\\textasciicircum{}5\\_\\textasciitilde{}6" in tikz_code

  latex_code = LatexBackend().compile(g)
  assert r"\IfFileExists{midl.sty}{\usepackage{midl}}" in latex_code
  assert r"\providecommand{\Op}" in latex_code
  assert "[2, 8]" in latex_code
  assert "[2, 4]" in latex_code
  assert "input, in2" in latex_code  # Both multi-input DAG edges preserved!
  assert "op_func_add, in2" in latex_code

  # Verify LatexParser unescapes `\_`, `\%`, `\&`, `\#` cleanly and ignores secondary `\Input` override
  escaped_midl = (
    r"\begin{DefModel}{My\_Model}" + "\n"
    r"  \Attribute{fc\_1}{Linear}{in\_features=8, out\_features=4}" + "\n"
    r"  \Input{x\_1}{[2, 8]}" + "\n"
    r"  \Input{x\_2}{[2, 8]}" + "\n"
    r"  \StateOp{h\_1}{fc\_1}{x\_1}{[2, 4]}" + "\n"
    r"  \Return{h\_1}" + "\n"
    r"\end{DefModel}"
  )
  parsed_py = LatexParser(escaped_midl).parse().code
  assert "class My_Model" in parsed_py
  assert "self.fc_1" in parsed_py
  assert "def forward(self, x_1)" in parsed_py

  html_code = HtmlBackend().compile(g)
  assert "args: in1, in2" in html_code
  assert "args: func_add, in2" in html_code
  assert "[2, 8]" in html_code
  assert "[2, 4]" in html_code
