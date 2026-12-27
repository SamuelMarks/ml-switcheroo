"""Test suite for engine pipeline."""

from unittest.mock import MagicMock, patch

import libcst as cst
import pytest

from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.engine import ASTEngine, ConversionResult
from ml_switcheroo.core.graph import LogicalGraph


def test_engine_run_compiler_pipeline_python() -> None:
  """Verify `LogicalGraph` handles engine run compiler pipeline python as expected."""

  def _impl(mock_get_backend: MagicMock, mock_frontend_class: MagicMock) -> None:
    """Verify `LogicalGraph` handles engine run compiler pipeline python as expected.

    Args:
        mock_get_backend: Mock object for get backend.
        mock_frontend_class: Mock object for frontend class.
    """
    mock_frontend = mock_frontend_class.return_value
    mock_graph = LogicalGraph()
    mock_frontend.parse_to_graph.return_value = mock_graph

    mock_backend_class = MagicMock()
    mock_backend_class.__name__ = "PythonBackend"
    mock_backend = mock_backend_class.return_value
    mock_backend.compile.return_value = "compiled_python"
    mock_get_backend.return_value = mock_backend_class

    config = RuntimeConfig(source_framework="torch", target_framework="jax", enable_sharding=True)
    engine = ASTEngine(config=config)  # Forces compiler pipeline via enable_sharding

    # We mock ingest_code inside engine to just return a basic CST to avoid complex python parsing
    with patch("ml_switcheroo.core.engine.ingest_code") as mock_ingest:
      mock_ingest.return_value = cst.parse_module("code")
      res: ConversionResult = engine._run_compiler_pipeline("code", MagicMock())

      assert res.success is True
      assert res.code == "compiled_python"

  (patch("ml_switcheroo.core.engine.PythonFrontend"))((patch("ml_switcheroo.core.engine.get_backend_class"))(_impl))()


def test_engine_run_compiler_pipeline_sass() -> None:
  """Verify engine run compiler pipeline sass behavior via registry _FRONTENDS."""

  def _impl(mock_get_backend: MagicMock) -> None:
    """Verify engine run compiler pipeline sass behavior via registry _FRONTENDS.

    Args:
        mock_get_backend: Mock object for get backend.
    """
    mock_backend_class = MagicMock()
    mock_backend_class.__name__ = "OtherBackend"
    mock_get_backend.return_value = mock_backend_class
    mock_backend_class.return_value.compile.return_value = "compiled_sass"

    engine = ASTEngine.from_options(source="nvidia_sass", target="html")
    res: ConversionResult = engine._run_compiler_pipeline("FADD R0, R1, R2;", MagicMock())

    assert res.success is True
    assert res.code == "compiled_sass"

  (patch("ml_switcheroo.core.engine.get_backend_class"))(_impl)()


def test_engine_run_compiler_pipeline_rdna() -> None:
  """Verify engine run compiler pipeline rdna behavior via registry _FRONTENDS."""

  def _impl(mock_get_backend: MagicMock) -> None:
    """Verify engine run compiler pipeline rdna behavior via registry _FRONTENDS.

    Args:
        mock_get_backend: Mock object for get backend.
    """
    mock_backend_class = MagicMock()
    mock_backend_class.__name__ = "OtherBackend"
    mock_get_backend.return_value = mock_backend_class
    mock_backend_class.return_value.compile.return_value = "compiled_rdna"

    engine = ASTEngine.from_options(source="rdna", target="html")
    res: ConversionResult = engine._run_compiler_pipeline("v_add_f32 v0, v1, v2", MagicMock())

    assert res.success is True
    assert res.code == "compiled_rdna"

  (patch("ml_switcheroo.core.engine.get_backend_class"))(_impl)()


def test_engine_run_compiler_pipeline_stablehlo() -> None:
  """Verify `LogicalGraph` handles engine run compiler pipeline stablehlo as expected."""

  def _impl(mock_ingest: MagicMock, mock_get_backend: MagicMock, mock_frontend_class: MagicMock) -> None:
    """Verify `LogicalGraph` handles engine run compiler pipeline stablehlo as expected.

    Args:
        mock_ingest: Mock object for ingest.
        mock_get_backend: Mock object for get backend.
        mock_frontend_class: Mock object for frontend class.
    """
    mock_ingest.return_value = cst.parse_module("code")
    mock_frontend = mock_frontend_class.return_value
    mock_frontend.parse_to_graph.return_value = LogicalGraph()

    mock_backend_class = MagicMock()
    mock_backend_class.__name__ = "OtherBackend"
    mock_backend_class.return_value.compile.return_value = "compiled_stablehlo"
    mock_get_backend.return_value = mock_backend_class

    engine = ASTEngine.from_options(source="stablehlo", target="html")
    res: ConversionResult = engine._run_compiler_pipeline("code", MagicMock())

    assert res.success is True
    assert res.code == "compiled_stablehlo"

  (patch("ml_switcheroo.core.engine.PythonFrontend"))(
    (patch("ml_switcheroo.core.engine.get_backend_class"))((patch("ml_switcheroo.core.engine.ingest_code"))(_impl))
  )()


def test_engine_run_rewriter_pipeline() -> None:
  """Verify `ASTEngine.from_options` emits `linter_error` for engine run rewriter pipeline."""

  def _impl(
    mock_fixer: MagicMock,
    mock_resolver: MagicMock,
    mock_scanner: MagicMock,
    mock_pipeline_class: MagicMock,
    mock_ingest: MagicMock,
  ) -> None:
    """Verify `ASTEngine.from_options` emits `linter_error` for engine run rewriter pipeline.

    Args:
        mock_fixer: Mock object for fixer.
        mock_resolver: Mock object for resolver.
        mock_scanner: Mock object for scanner.
        mock_pipeline_class: Mock object for pipeline class.
        mock_ingest: Mock object for ingest.
    """
    mock_ingest.return_value = cst.parse_module("code")

    mock_pipeline = mock_pipeline_class.return_value
    mock_pipeline.run.return_value = cst.parse_module("rewritten_code")

    mock_scanner_inst = mock_scanner.return_value
    mock_scanner_inst.get_result.return_value = True

    mock_resolver_inst = mock_resolver.return_value
    mock_resolver_inst.resolve.return_value = []

    mock_fixer_inst = mock_fixer.return_value
    mock_fixer_inst.visit = lambda node: cst.parse_module("fixed_code")

    # Needs to ensure visit returns something
    class MockTree:
      """Test double `MockTree` implementing `visit` for engine pipeline tests."""

      code = "final_code"

      def visit(self, visitor: cst.CSTVisitor) -> "MockTree":
        """Visits.

        Args:
            visitor: Input `visitor` parameter value (`cst.CSTVisitor`).

        Returns:
            Resulting `'MockTree'` from visit.
        """
        if type(visitor).__name__ == "GlobalUsageScanner":
          return self
        return self

    mock_pipeline.run.return_value = MockTree()

    engine = ASTEngine.from_options(source="torch", target="jax", strict_mode=True)  # strict mode on to trigger linter

    from ml_switcheroo.core.diagnostics import Diagnostic, DiagnosticSeverity

    with patch(
      "ml_switcheroo.core.engine.lint_structure",
      return_value=[Diagnostic(code="LINT", severity=DiagnosticSeverity.ERROR, message="linter_error")],
    ):
      res: ConversionResult = engine._run_rewriter_pipeline("code", MagicMock())

      assert res.success is True
      assert res.code == "final_code"
      assert res.errors is not None
      assert "linter_error" in res.errors

  (patch("ml_switcheroo.core.engine.ingest_code"))(
    (patch("ml_switcheroo.core.engine.RewriterPipeline"))(
      (patch("ml_switcheroo.core.engine.GlobalUsageScanner"))(
        (patch("ml_switcheroo.core.engine.ImportResolver"))((patch("ml_switcheroo.core.engine.ImportFixer"))(_impl))
      )
    )
  )()


def test_engine_run_rewriter_pipeline_graph_opt() -> None:
  """Verify `LogicalGraph` handles engine run rewriter pipeline graph opt as expected."""

  def _impl(
    mock_emitter: MagicMock,
    mock_patcher: MagicMock,
    mock_differ: MagicMock,
    mock_opt: MagicMock,
    mock_extractor: MagicMock,
    mock_pipeline: MagicMock,
    mock_ingest: MagicMock,
  ) -> None:
    """Verify `LogicalGraph` handles engine run rewriter pipeline graph opt as expected.

    Args:
        mock_emitter: Mock object for emitter.
        mock_patcher: Mock object for patcher.
        mock_differ: Mock object for differ.
        mock_opt: Mock object for opt.
        mock_extractor: Mock object for extractor.
        mock_pipeline: Mock object for pipeline.
        mock_ingest: Mock object for ingest.
    """
    mock_ingest.return_value = cst.parse_module("code")

    mock_extractor_inst = mock_extractor.return_value
    mock_extractor_inst.graph = LogicalGraph()
    # Add a dummy node to trigger the "if original_graph.nodes:" branch
    from ml_switcheroo.core.compiler.ir import LogicalNode

    mock_extractor_inst.graph.nodes = {"n1": LogicalNode(id="n1", op_type="dummy")}
    mock_extractor_inst.node_map = {}

    mock_opt_inst = mock_opt.return_value
    mock_opt_inst.optimize.return_value = LogicalGraph()

    mock_differ_inst = mock_differ.return_value
    mock_differ_inst.diff.return_value = ["plan"]  # Some dummy plan

    class MockTree:
      """Test double `MockTree` implementing `visit` for engine pipeline tests."""

      code = "final"

      def visit(self, visitor: cst.CSTVisitor) -> "MockTree":
        """Visits.

        Args:
            visitor: Input `visitor` parameter value (`cst.CSTVisitor`).

        Returns:
            Resulting `'MockTree'` from visit.
        """
        return self

    mock_ingest.return_value = MockTree()
    mock_pipeline.return_value.run.return_value = MockTree()

    config = RuntimeConfig(
      source_framework="torch", target_framework="jax", enable_graph_optimization=True, enable_sharding=True
    )
    engine = ASTEngine(config=config)

    # We need to patch the sharding passes to just return the graph
    with (
      patch("ml_switcheroo.core.compiler.sharding_extractor.ShardingExtractionPass") as me,
      patch("ml_switcheroo.core.compiler.fusion.QKVDefusionPass") as md1,
      patch("ml_switcheroo.core.compiler.qwen_fusion.SwiGLUDefusionPass") as md2,
      patch("ml_switcheroo.core.compiler.qwen_fusion.VisionPatchEmbeddingDefusionPass") as md3,
      patch("ml_switcheroo.core.compiler.sharding.ShardingInferencePass") as mi,
      patch("ml_switcheroo.core.compiler.fusion.QKVFusionPass") as mf1,
      patch("ml_switcheroo.core.compiler.qwen_fusion.SwiGLUFusionPass") as mf2,
      patch("ml_switcheroo.core.compiler.qwen_fusion.VisionPatchEmbeddingFusionPass") as mf3,
    ):
      for mock_pass in [me, md1, md2, md3, mi, mf1, mf2, mf3]:
        mock_pass.return_value.apply.side_effect = lambda g: g

      res: ConversionResult = engine._run_rewriter_pipeline("code", MagicMock())
      assert res.success is True

  (patch("ml_switcheroo.core.engine.ingest_code"))(
    (patch("ml_switcheroo.core.engine.RewriterPipeline"))(
      (patch("ml_switcheroo.core.engine.GraphExtractor"))(
        (patch("ml_switcheroo.core.graph_optimizer.GraphOptimizer"))(
          (patch("ml_switcheroo.core.compiler.differ.GraphDiffer"))(
            (patch("ml_switcheroo.core.rewriter.patcher.GraphPatcher"))(
              (patch("ml_switcheroo.core.compiler.backends.python_snippet.PythonSnippetEmitter"))(_impl)
            )
          )
        )
      )
    )
  )()


def test_engine_run_compiler_pipeline_unknown_isa() -> None:
  """Verify engine run compiler pipeline unknown ISA works as expected."""
  # We can't use an unknown ISA in ASTEngine initialization because RuntimeConfig validates it.
  # So we bypass the validation by patching is_isa_source locally in the test instead
  engine = ASTEngine.from_options(source="nvidia_sass", target="html")  # use valid frameworks
  engine.source = "unknown_isa"  # Override after init

  with (
    patch("ml_switcheroo.core.engine.is_isa_source", return_value=True),
    pytest.raises(NotImplementedError, match="No frontend for unknown_isa"),
  ):
    engine._run_compiler_pipeline("code", MagicMock())


def test_engine_run_compiler_pipeline_no_backend() -> None:
  """Verify `RuntimeConfig` raises `ValueError` during engine run compiler pipeline no backend."""

  def _impl(mock_get_backend: MagicMock, mock_frontend_class: MagicMock) -> None:
    """Verify `RuntimeConfig` raises `ValueError` during engine run compiler pipeline no backend.

    Args:
        mock_get_backend: Mock object for get backend.
        mock_frontend_class: Mock object for frontend class.
    """
    mock_get_backend.return_value = None
    config = RuntimeConfig(source_framework="torch", target_framework="jax", enable_sharding=True)
    engine = ASTEngine(config=config)
    engine.target = "unknown_backend"  # override to avoid pydantic
    with (
      patch("ml_switcheroo.core.engine.ingest_code"),
      pytest.raises(ValueError, match="No backend found for unknown_backend"),
    ):
      engine._run_compiler_pipeline("code", MagicMock())

  (patch("ml_switcheroo.core.engine.PythonFrontend"))((patch("ml_switcheroo.core.engine.get_backend_class"))(_impl))()


def test_engine_run_compiler_pipeline_graph_opt() -> None:
  """Verify `LogicalGraph` handles engine run compiler pipeline graph opt as expected."""

  def _impl(mock_opt: MagicMock, mock_get_backend: MagicMock, mock_frontend_class: MagicMock) -> None:
    """Verify `LogicalGraph` handles engine run compiler pipeline graph opt as expected.

    Args:
        mock_opt: Mock object for opt.
        mock_get_backend: Mock object for get backend.
        mock_frontend_class: Mock object for frontend class.
    """
    mock_opt_inst = mock_opt.return_value
    mock_opt_inst.optimize.return_value = LogicalGraph()

    mock_backend_class = MagicMock()
    mock_backend_class.__name__ = "PythonBackend"
    mock_backend_class.return_value.compile.return_value = "code_str"
    mock_get_backend.return_value = mock_backend_class

    config = RuntimeConfig(
      source_framework="torch", target_framework="jax", enable_sharding=True, enable_graph_optimization=True
    )
    engine = ASTEngine(config=config)
    with (
      patch("ml_switcheroo.core.engine.ingest_code"),
      patch("ml_switcheroo.core.compiler.sharding_extractor.ShardingExtractionPass") as me,
      patch("ml_switcheroo.core.compiler.fusion.QKVDefusionPass") as md1,
      patch("ml_switcheroo.core.compiler.qwen_fusion.SwiGLUDefusionPass") as md2,
      patch("ml_switcheroo.core.compiler.qwen_fusion.VisionPatchEmbeddingDefusionPass") as md3,
      patch("ml_switcheroo.core.compiler.sharding.ShardingInferencePass") as mi,
      patch("ml_switcheroo.core.compiler.fusion.QKVFusionPass") as mf1,
      patch("ml_switcheroo.core.compiler.qwen_fusion.SwiGLUFusionPass") as mf2,
      patch("ml_switcheroo.core.compiler.qwen_fusion.VisionPatchEmbeddingFusionPass") as mf3,
    ):
      for mock_pass in [me, md1, md2, md3, mi, mf1, mf2, mf3]:
        mock_pass.return_value.apply.side_effect = lambda g: g

      engine._run_compiler_pipeline("code", MagicMock())
      mock_opt.assert_called_once()

  (patch("ml_switcheroo.core.engine.PythonFrontend"))(
    (patch("ml_switcheroo.core.engine.get_backend_class"))(
      (patch("ml_switcheroo.core.graph_optimizer.GraphOptimizer"))(_impl)
    )
  )()


def test_engine_run_rewriter_pipeline_graph_opt_no_plan() -> None:
  """Verify `LogicalGraph` handles engine run rewriter pipeline graph opt no plan as expected."""

  def _impl(
    mock_differ: MagicMock,
    mock_opt: MagicMock,
    mock_extractor: MagicMock,
    mock_pipeline: MagicMock,
    mock_ingest: MagicMock,
  ) -> None:
    """Verify `LogicalGraph` handles engine run rewriter pipeline graph opt no plan as expected.

    Args:
        mock_differ: Mock object for differ.
        mock_opt: Mock object for opt.
        mock_extractor: Mock object for extractor.
        mock_pipeline: Mock object for pipeline.
        mock_ingest: Mock object for ingest.
    """
    mock_differ.return_value.diff.return_value = []  # Empty plan
    mock_extractor_inst = mock_extractor.return_value
    mock_extractor_inst.graph = LogicalGraph()
    from ml_switcheroo.core.compiler.ir import LogicalNode

    mock_extractor_inst.graph.nodes = {"n1": LogicalNode(id="n1", op_type="dummy")}
    mock_extractor_inst.node_map = {}

    class MockTree:
      """Test double `MockTree` implementing `visit` for engine pipeline tests."""

      code = "final"

      def visit(self, visitor: cst.CSTVisitor) -> "MockTree":
        """Visits.

        Args:
            visitor: Input `visitor` parameter value (`cst.CSTVisitor`).

        Returns:
            Resulting `'MockTree'` from visit.
        """
        return self

    mock_ingest.return_value = MockTree()
    mock_pipeline.return_value.run.return_value = MockTree()

    config = RuntimeConfig(source_framework="torch", target_framework="jax", enable_graph_optimization=True)
    engine = ASTEngine(config=config)
    res: ConversionResult = engine._run_rewriter_pipeline("code", MagicMock())
    assert res.success is True

  (patch("ml_switcheroo.core.engine.ingest_code"))(
    (patch("ml_switcheroo.core.engine.RewriterPipeline"))(
      (patch("ml_switcheroo.core.engine.GraphExtractor"))(
        (patch("ml_switcheroo.core.graph_optimizer.GraphOptimizer"))(
          (patch("ml_switcheroo.core.compiler.differ.GraphDiffer"))(_impl)
        )
      )
    )
  )()


def test_engine_run_rewriter_pipeline_graph_opt_fail() -> None:
  """Verify `RuntimeError` handles engine run rewriter pipeline graph opt fail as expected."""

  def _impl(mock_extractor: MagicMock, mock_pipeline: MagicMock, mock_ingest: MagicMock) -> None:
    """Verify `RuntimeError` handles engine run rewriter pipeline graph opt fail as expected.

    Args:
        mock_extractor: Mock object for extractor.
        mock_pipeline: Mock object for pipeline.
        mock_ingest: Mock object for ingest.
    """
    mock_extractor.side_effect = RuntimeError("Graph Extraction Failed")

    class MockTree:
      """Test double `MockTree` implementing `visit` for engine pipeline tests."""

      code = "final"

      def visit(self, visitor: cst.CSTVisitor) -> "MockTree":
        """Visits.

        Args:
            visitor: Input `visitor` parameter value (`cst.CSTVisitor`).

        Returns:
            Resulting `'MockTree'` from visit.
        """
        return self

    mock_ingest.return_value = MockTree()
    mock_pipeline.return_value.run.return_value = MockTree()

    config = RuntimeConfig(source_framework="torch", target_framework="jax", enable_graph_optimization=True)
    engine = ASTEngine(config=config)
    res: ConversionResult = engine._run_rewriter_pipeline("code", MagicMock())
    assert res.success is True  # Should proceed with raw CST
    assert res.errors is not None
    assert len(res.errors) == 0

  (patch("ml_switcheroo.core.engine.ingest_code"))(
    (patch("ml_switcheroo.core.engine.RewriterPipeline"))((patch("ml_switcheroo.core.engine.GraphExtractor"))(_impl))
  )()


def test_engine_run_rewriter_pipeline_escape_hatch() -> None:
  """Verify `ASTEngine.from_options` handles engine run rewriter pipeline escape hatch as expected."""

  def _impl(mock_pipeline: MagicMock, mock_ingest: MagicMock) -> None:
    """Verify `ASTEngine.from_options` handles engine run rewriter pipeline escape hatch as expected.

    Args:
        mock_pipeline: Mock object for pipeline.
        mock_ingest: Mock object for ingest.
    """

    class MockTree:
      """Test double `MockTree` implementing `visit` for engine pipeline tests."""

      # Needs to exactly match the start marker string
      code = "# <SWITCHEROO_FAIL_123"

      def visit(self, visitor: cst.CSTVisitor) -> "MockTree":
        """Visits.

        Args:
            visitor: Input `visitor` parameter value (`cst.CSTVisitor`).

        Returns:
            Resulting `'MockTree'` from visit.
        """
        return self

    mock_ingest.return_value = MockTree()
    mock_pipeline.return_value.run.return_value = MockTree()

    engine = ASTEngine.from_options(source="torch", target="jax")

    # We must patch EscapeHatch.START_MARKER to match our code
    with patch("ml_switcheroo.core.engine.EscapeHatch.START_MARKER", "# <SWITCHEROO_FAIL_"):
      res: ConversionResult = engine._run_rewriter_pipeline("code", MagicMock())
      assert res.errors is not None
      assert len(res.errors) > 0
      assert "Escape Hatches Detected" in res.errors[0]

  (patch("ml_switcheroo.core.engine.ingest_code"))((patch("ml_switcheroo.core.engine.RewriterPipeline"))(_impl))()


def test_engine_run_compiler_pipeline_ingest_fallback() -> None:
  """Verify `LogicalGraph` handles engine run compiler pipeline ingest fallback as expected."""

  def _impl(mock_get_backend: MagicMock, mock_frontend_class: MagicMock) -> None:
    """Verify `LogicalGraph` handles engine run compiler pipeline ingest fallback as expected.

    Args:
        mock_get_backend: Mock object for get backend.
        mock_frontend_class: Mock object for frontend class.
    """
    mock_frontend = mock_frontend_class.return_value
    mock_graph = LogicalGraph()
    mock_frontend.parse_to_graph.return_value = mock_graph

    mock_backend_class = MagicMock()
    mock_backend_class.__name__ = "PythonBackend"
    mock_backend = mock_backend_class.return_value
    mock_backend.compile.return_value = "compiled_python"
    mock_get_backend.return_value = mock_backend_class

    config = RuntimeConfig(source_framework="torch", target_framework="jax", enable_sharding=True)
    engine = ASTEngine(config=config)

    # Force ingest_code to raise an exception, triggering the fallback
    with patch("ml_switcheroo.core.engine.ingest_code", side_effect=RuntimeError("Ingest Failed")):
      res: ConversionResult = engine._run_compiler_pipeline("code", MagicMock())
      assert res.success is True
      assert res.code == "compiled_python"

  (patch("ml_switcheroo.core.engine.PythonFrontend"))((patch("ml_switcheroo.core.engine.get_backend_class"))(_impl))()


def test_pipeline_strategy_base_and_engine_safety_fallbacks() -> None:
  """Verify `PipelineStrategy` abstract hooks, `StaticSafetyScanner` fallbacks, and empty-graph opt skip."""
  from ml_switcheroo.core.strategies import PipelineStrategy, make_compile_env
  from ml_switcheroo.core.tracer import TraceLogger

  base_strategy = PipelineStrategy()
  eng = ASTEngine.from_options(source="torch", target="jax")
  with pytest.raises(NotImplementedError):
    base_strategy.can_handle(eng)
  with pytest.raises(NotImplementedError):
    base_strategy.execute_monadic("x = 1")
  with pytest.raises(NotImplementedError):
    base_strategy.execute(eng, "x = 1", TraceLogger())

  # Also test make_compile_env on an EngineHost without hook_registry attribute
  bare_host = MagicMock(
    spec=["source", "target", "config", "semantics", "run_compiler_pipeline", "run_rewriter_pipeline"]
  )
  env = make_compile_env(bare_host, TraceLogger())
  assert env.engine is bare_host

  # Empty graph with enable_graph_optimization=True takes the False branch of `if original_graph.nodes:`
  opt_eng = ASTEngine(
    config=RuntimeConfig(source_framework="torch", target_framework="jax", enable_graph_optimization=True)
  )
  empty_opt_res = opt_eng.run("x = 1\n")
  assert empty_opt_res.success is True

  # StaticSafetyScanner raising RuntimeError is gracefully caught in both compiler and rewriter pipelines
  with patch("ml_switcheroo.analysis.static_safety.StaticSafetyScanner.scan", side_effect=RuntimeError("scan err")):
    comp_eng = ASTEngine.from_options(source="nvidia_sass", target="rdna")
    assert comp_eng.run("FADD R0, R1, R2;").success is True
    assert eng.run("x = 1\n").success is True


def test_multi_hop_stablehlo_and_ir_preserve_hop1_warnings_and_traces() -> None:
  """Verify Hop-1 warnings and trace events are preserved across StableHLO and IR multi-hop pipelines."""
  from ml_switcheroo.core.tracer import TraceEvent, TraceEventType

  # 1. Source -> StableHLO -> Target preserves static safety warning from Hop 1 (x[x > 0] is dynamic shape!)
  shlo_cfg = RuntimeConfig(source_framework="torch", target_framework="jax", intermediate="stablehlo")
  shlo_eng = ASTEngine(config=shlo_cfg)
  shlo_res = shlo_eng.run("def f(x):\n    return x[x > 0]\n")
  assert shlo_res.success is True
  assert any("DYNAMIC_SHAPE" in w for w in shlo_res.warnings)
  assert len(shlo_res.trace_events) > 0

  # 2. Source -> ml_switcheroo_ir -> Target preserves Hop-1 warnings and trace events on both Ok and Err
  hop1_evt = TraceEvent(
    id="hop1-trace-id", type=TraceEventType.INSPECTION, timestamp=1.0, description="hop1"
  ).model_dump()
  hop2_evt = TraceEvent(
    id="hop2-trace-id", type=TraceEventType.INSPECTION, timestamp=2.0, description="hop2"
  ).model_dump()

  hop1_ok = ConversionResult(
    code='{"name": "M", "nodes": [], "edges": []}',
    success=True,
    warnings=["[HOP1_WARN] dynamic hazard"],
    trace_events=[hop1_evt],
  )
  hop2_ok = ConversionResult(
    code="import jax.numpy as jnp\n",
    success=True,
    warnings=["[HOP2_WARN] purity advisory"],
    trace_events=[hop2_evt],
  )
  hop2_err = ConversionResult(
    code="",
    success=False,
    errors=["hop2 lowering failed"],
    warnings=[],
    trace_events=[hop2_evt],
  )

  ir_cfg = RuntimeConfig(source_framework="torch", target_framework="jax", intermediate="ir")
  ir_eng = ASTEngine(config=ir_cfg)

  with patch.object(ASTEngine, "from_options") as mock_from_opts:
    sub1 = MagicMock()
    sub1.run.return_value = hop1_ok
    sub2 = MagicMock()
    sub2.run.return_value = hop2_ok
    mock_from_opts.side_effect = [sub1, sub2]
    merged_ok = ir_eng.run("x = 1")
    assert merged_ok.success is True
    assert merged_ok.warnings == ["[HOP1_WARN] dynamic hazard", "[HOP2_WARN] purity advisory"]
    trace_ids = {e.get("id") for e in merged_ok.trace_events}
    assert {"hop1-trace-id", "hop2-trace-id"}.issubset(trace_ids)

  with patch.object(ASTEngine, "from_options") as mock_from_opts_err:
    sub1_e = MagicMock()
    sub1_e.run.return_value = hop1_ok
    sub2_e = MagicMock()
    sub2_e.run.return_value = hop2_err
    mock_from_opts_err.side_effect = [sub1_e, sub2_e]
    merged_err = ir_eng.run("x = 1")
    assert merged_err.success is False
    assert merged_err.errors == ["[CST Syntax @ <memory>] hop2 lowering failed"]
    assert merged_err.warnings == ["[HOP1_WARN] dynamic hazard"]
