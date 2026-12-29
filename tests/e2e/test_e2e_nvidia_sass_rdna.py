"""Test suite for the e2e Sass and Rdna ODL targets."""

from pydantic import JsonValue
from typing_extensions import override

from ml_switcheroo.core.compiler.ir import LogicalGraph
from ml_switcheroo.semantics.manager import SemanticsManager


def test_odl_sass_rdna() -> None:
  """Verify `SemanticsManager` handles ODL SASS RDNA as expected."""
  mgr = SemanticsManager()

  variant = mgr.resolve_variant("conv2d", "nvidia_sass") or mgr.resolve_variant("Conv2d", "nvidia_sass")
  assert variant is not None
  assert variant["api"] == "Macro.Conv2d"

  variant_rdna = mgr.resolve_variant("conv2d", "rdna") or mgr.resolve_variant("Conv2d", "rdna")
  assert variant_rdna is not None
  assert variant_rdna["api"] == "; Macro.Conv2d"

  variant_add = mgr.resolve_variant("Add", "nvidia_sass")
  assert variant_add is not None
  assert variant_add["api"] == "FADD"


def test_nvidia_sass_roundtrip_new_macros() -> None:
  """Verifies the roundtrip compilation of the new NVIDIA_SASS macros."""
  from ml_switcheroo.core.compiler.backends.nvidia_sass import NvidiaSassBackend
  from ml_switcheroo.core.compiler.frontends.nvidia_sass.lifter import NvidiaSassLifter
  from ml_switcheroo.core.compiler.frontends.nvidia_sass.parser import NvidiaSassParser
  from ml_switcheroo.core.compiler.ir import LogicalNode

  # A dummy semantics manager that maps directly
  class DummySemantics(SemanticsManager):
    """Test double `DummySemantics` used in e2e nvidia SASS RDNA tests."""

    def __init__(self) -> None:
      """Initialize empty semantics manager without disk hydration."""
      super().__init__(load_defaults=False)

    @override
    def get_definition(self, api_name: str) -> tuple[str, dict[str, JsonValue]] | None:
      """Gets a mock definition.

      Args:
          api_name: Operation name to resolve.

      Returns:
          Resulting `tuple[str, dict[str, JsonValue]] | None` from get definition.
      """
      return (api_name, {})

    @override
    def resolve_variant(self, abstract_id: str, target_framework: str) -> dict[str, JsonValue] | None:
      """Resolves a mock variant.

      Args:
          abstract_id: Abstract operation identifier string.
          target_framework: Framework identifier string (e.g., torch, jax, mlx).

      Returns:
          Resulting `dict[str, JsonValue] | None` from resolve variant.
      """
      if target_framework == "nvidia_sass":
        if abstract_id == "Abs":
          return {"api": "FABS"}
        return {"api": f"Macro.{abstract_id}"}
      return None

  mgr = DummySemantics()
  backend = NvidiaSassBackend(mgr)
  lifter = NvidiaSassLifter()

  macros_to_test = ["Conv3d", "ReLU", "Flatten", "Reshape", "Mean"]

  for kind in macros_to_test:
    g_in = LogicalGraph(nodes={"n1": LogicalNode("n1", op_type=kind, attributes={"k": 3, "elements": 10})})
    sass_text = backend.compile(g_in)

    assert f"BEGIN {kind}" in sass_text, f"Missing BEGIN comment for {kind}"

    parser = NvidiaSassParser(sass_text)
    ast_nodes = parser.parse().statements  # The parser statements are typed in other files, maybe ASTNodes
    g_out = lifter.lift(ast_nodes)

    assert len(g_out.nodes) == 1, f"Failed to lift {kind} correctly"
    out_node = next(iter(g_out.nodes.values()))
    assert out_node.op_type == kind, f"Lifted node kind mismatch for {kind}"

  # Test Abs (canonicalized FABS -> FADD Rd, RZ, |R4|)
  g_in2 = LogicalGraph(nodes={"n1": LogicalNode("n1", op_type="Abs")})
  sass_text2 = backend.compile(g_in2)
  assert "fadd" in sass_text2.lower()
  assert "|r4|" in sass_text2.lower()

  parser2 = NvidiaSassParser(sass_text2)
  ast_nodes2 = parser2.parse().statements
  g_out2 = lifter.lift(ast_nodes2)

  # Because it's 1:1 without a BEGIN block, it parses as an assembly instruction node
  assert len(g_out2.nodes) == 1
  out_node2 = next(iter(g_out2.nodes.values()))
  assert out_node2.op_type == "asm.fadd" or out_node2.op_type == "asm.FADD"


def test_rdna_sass_grounding_no_dummies() -> None:
  """Verifies that RDNA and SASS instructions are grounded and free of synthetic dummies."""
  mgr = SemanticsManager()
  all_ops = list(mgr.data.keys())

  # Ensure dummy entries are absent
  dummy_matches = [op for op in all_ops if "DUMMY_RDNA_INST" in op]
  assert not dummy_matches, f"Found synthetic dummy RDNA instructions: {dummy_matches}"

  # Verify presence of real RDNA instructions
  assert "v_add_f32_e32" in mgr.data or "global_load_dword" in mgr.data
  assert "s_branch" in mgr.data

  # Verify presence of real SASS instructions
  assert "FADD" in mgr.data or "BRA" in mgr.data
  assert "IADD3" in mgr.data
  assert "MOV" in mgr.data
  assert "FFMA" in mgr.data


def test_direct_rdna_sass_bidirectional_pivot() -> None:
  """Verifies the bidirectional translation between AMD RDNA and NVIDIA SASS assemblies via IR."""
  from ml_switcheroo.core.compiler.backends.nvidia_sass import NvidiaSassBackend
  from ml_switcheroo.core.compiler.backends.rdna import RdnaBackend
  from ml_switcheroo.core.compiler.frontends.nvidia_sass.lifter import NvidiaSassLifter
  from ml_switcheroo.core.compiler.frontends.nvidia_sass.parser import NvidiaSassParser
  from ml_switcheroo.core.compiler.frontends.rdna.lifter import RdnaLifter
  from ml_switcheroo.core.compiler.frontends.rdna.parser import RdnaParser
  from ml_switcheroo.core.compiler.ir import LogicalEdge, LogicalGraph, LogicalNode

  class MockSemantics(SemanticsManager):
    """Mock semantics manager for assembly translation."""

    def __init__(self) -> None:
      """Initialize empty semantics manager without disk hydration."""
      super().__init__(load_defaults=False)

    @override
    def get_definition(self, api_name: str) -> tuple[str, dict[str, JsonValue]] | None:
      """Return definition for operation kind.

      Args:
          api_name: Logical operation kind identifier.

      Returns:
          Resulting `tuple[str, dict[str, JsonValue]] | None` from get definition.
      """
      return (api_name, {})

    @override
    def resolve_variant(self, abstract_id: str, target_framework: str) -> dict[str, JsonValue] | None:
      """Resolve variant for framework.

      Args:
          abstract_id: Abstract operation identifier string.
          target_framework: Framework identifier string (e.g., torch, jax, mlx).

      Returns:
          Resulting `dict[str, JsonValue] | None` from resolve variant.
      """
      if target_framework == "nvidia_sass":
        return {"api": f"Macro.{abstract_id}"}
      if target_framework == "rdna":
        return {"api": f"; Macro.{abstract_id}"}
      return None

  mgr = MockSemantics()
  rdna_backend = RdnaBackend(mgr)
  sass_backend = NvidiaSassBackend(mgr)
  rdna_lifter = RdnaLifter()
  sass_lifter = NvidiaSassLifter()

  # 1. Start with high-level DAG: Input -> Conv2d -> ReLU -> Output
  nodes = {
    "x": LogicalNode("x", op_type="Input"),
    "c1": LogicalNode("c1", op_type="Conv2d", attributes={"k": 3, "stride": 1}),
    "r1": LogicalNode("r1", op_type="ReLU"),
    "out": LogicalNode("out", op_type="Output"),
  }
  g_initial = LogicalGraph(
    name="TestNet",
    nodes=nodes,
    edges=[
      LogicalEdge("x", "c1"),
      LogicalEdge("c1", "r1"),
      LogicalEdge("r1", "out"),
    ],
  )

  # 2. Compile to RDNA assembly
  rdna_asm = rdna_backend.compile(g_initial)
  assert "BEGIN Conv2d (c1)" in rdna_asm
  assert "BEGIN ReLU (r1)" in rdna_asm

  # 3. Lift RDNA assembly into neutral LogicalGraph
  rdna_ast = RdnaParser(rdna_asm).parse().statements
  g_from_rdna = rdna_lifter.lift(rdna_ast)
  assert any(n.op_type == "Conv2d" for n in g_from_rdna.nodes.values())
  assert any(n.op_type == "ReLU" for n in g_from_rdna.nodes.values())

  # 4. Transpile lifted graph to NVIDIA SASS assembly
  sass_asm = sass_backend.compile(g_from_rdna)
  assert "BEGIN Conv2d" in sass_asm
  assert "BEGIN ReLU" in sass_asm

  # 5. Lift NVIDIA SASS assembly back into neutral LogicalGraph
  sass_ast = NvidiaSassParser(sass_asm).parse().statements
  g_from_sass = sass_lifter.lift(sass_ast)
  assert any(n.op_type == "Conv2d" for n in g_from_sass.nodes.values())
  assert any(n.op_type == "ReLU" for n in g_from_sass.nodes.values())

  # 6. Transpile lifted SASS graph back to AMD RDNA assembly
  rdna_asm_roundtrip = rdna_backend.compile(g_from_sass)
  assert "BEGIN Conv2d" in rdna_asm_roundtrip
  assert "BEGIN ReLU" in rdna_asm_roundtrip
