"""Orchestration Engine for AST Transformations.

This module provides the ``ASTEngine``, generating code via:

 **Compiler Pipeline**: For ISA/Visuals (Source -> Graph -> Backend -> Target).

**Rewriter Pipeline**: For High-Level Frameworks (Source -> CST -> Pipeline(Structure, API, Aux) -> Target).

Supports optional **Graph-Guided Rewriting** (Loopback).
"""

import typing
from dataclasses import dataclass, field

import libcst as cst
from ml_switcheroo_ir import Err

from ml_switcheroo.analysis.linter import StructuralLinter as StructuralLinter
from ml_switcheroo.analysis.linter import lint_structure
from ml_switcheroo.config import (
  RuntimeConfig,
  RuntimeConfigOverrides,
  validate_intermediate_format,
)
from ml_switcheroo.core.compiler.backend import CompilerBackend
from ml_switcheroo.core.compiler.frontends.python import PythonFrontend
from ml_switcheroo.core.compiler.ir import LogicalGraph

# Compiler Components
from ml_switcheroo.core.compiler.registry import (
  FrontendEnv,
  get_backend_class,
  instantiate_backend,
  is_isa_source,
  resolve_frontend_witness,
)
from ml_switcheroo.core.conversion_result import ConversionResult as ConversionResult
from ml_switcheroo.core.escape_hatch import EscapeHatch
from ml_switcheroo.core.graph import GraphExtractor
from ml_switcheroo.core.hooks import HookRegistry, bind_hook_registry, get_default_hook_registry
from ml_switcheroo.core.import_fixer import ImportFixer, ImportResolver
from ml_switcheroo.core.ingestion import ingest_code

# Rewriter Components
from ml_switcheroo.core.rewriter.context import RewriterContext
from ml_switcheroo.core.rewriter.passes.api import ApiPass
from ml_switcheroo.core.rewriter.passes.auxiliary import AuxiliaryPass
from ml_switcheroo.core.rewriter.passes.mutation import FunctionalMutationPass
from ml_switcheroo.core.rewriter.passes.runtime_annotations import (
  RuntimeAnnotationPass,
  SourceLazyConcretizer,
)
from ml_switcheroo.core.rewriter.passes.structure import StructuralPass
from ml_switcheroo.core.rewriter.pipeline import RewriterPipeline
from ml_switcheroo.core.runtime_models import RuntimeTraceReport
from ml_switcheroo.core.runtime_tracer import (
  hydrate_graph_with_runtime_trace,
  run_on_device_trace,
)
from ml_switcheroo.core.scanners import GlobalUsageScanner
from ml_switcheroo.core.tracer import TraceLogger, bind_tracer
from ml_switcheroo.exceptions import MLSwitcherooError, TranslationError
from ml_switcheroo.frameworks.base import get_adapter
from ml_switcheroo.semantics.manager import SemanticsManager

if typing.TYPE_CHECKING:
  from ml_switcheroo.analysis.symbol_table import SymbolTable

# Visualization
from ml_switcheroo.utils.visualizer import MermaidGenerator

if typing.TYPE_CHECKING:
  from ml_switcheroo.core.monad import CompileM, CompileStepResult
  from ml_switcheroo.core.strategies import CompileEnv
  from ml_switcheroo.errors import SwitcherooDomainError


@dataclass
class EngineExecutionContext:
  """Execution-scoped state shared across a single ``ASTEngine.run`` invocation (including multi-hop bridges).

  Attributes:
      tracer: Scoped ``TraceLogger`` accumulating nested phase events without mutating global tracer state.
  """

  tracer: TraceLogger = field(default_factory=TraceLogger)


class ASTEngine:
  """Execute main driver for the conversion process."""

  def __init__(
    self,
    semantics: SemanticsManager | None = None,
    config: RuntimeConfig | None = None,
    *,
    hook_registry: HookRegistry | None = None,
  ) -> None:
    """Initialize the engine with semantics and runtime configuration.

    Args:
        semantics: Optional ``SemanticsManager`` instance (defaults to ``SemanticsManager()``).
        config: Optional ``RuntimeConfig`` object (defaults to ``RuntimeConfig.load()``).
        hook_registry: Optional isolated ``HookRegistry`` instance for plugin hooks.

    Raises:
        ConfigurationError: If ``config.intermediate`` specifies an unsupported intermediate format.
    """
    self.semantics: SemanticsManager = semantics or SemanticsManager()
    if config is not None:
      self.config = config
      validate_intermediate_format(self.config.intermediate)
    else:
      self.config = RuntimeConfig.load()
    if self.config.validation_report:
      self.semantics.load_validation_report(self.config.validation_report)

    self.source = self.config.effective_source
    self.target = self.config.effective_target
    self.hook_registry: HookRegistry = hook_registry if hook_registry is not None else get_default_hook_registry()
    self.hook_registry.ensure_loaded()

  @classmethod
  def from_options(
    cls,
    overrides: RuntimeConfigOverrides | None = None,
    *,
    semantics: SemanticsManager | None = None,
    source: str | None = None,
    target: str | None = None,
    strict_mode: bool | None = None,
    enable_graph_optimization: bool | None = None,
    hook_registry: HookRegistry | None = None,
  ) -> "ASTEngine":
    """Construct an ``ASTEngine`` from convenience keyword options or ``RuntimeConfigOverrides``.

    Args:
        overrides: Optional ``RuntimeConfigOverrides`` bundle for extended settings.
        semantics: Optional ``SemanticsManager`` instance.
        source: Optional source framework key override.
        target: Optional target framework key override.
        strict_mode: Optional strict mode override.
        enable_graph_optimization: Optional graph optimization pass override.
        hook_registry: Optional isolated ``HookRegistry`` instance.

    Returns:
        Configured ``ASTEngine`` instance.
    """
    ov = overrides if overrides is not None else RuntimeConfigOverrides()
    merged = RuntimeConfigOverrides(
      source=source if source is not None else ov.source,
      target=target if target is not None else ov.target,
      source_flavour=ov.source_flavour,
      target_flavour=ov.target_flavour,
      strict_mode=strict_mode if strict_mode is not None else (ov.strict_mode if ov.strict_mode is not None else False),
      intermediate=ov.intermediate,
      enable_graph_optimization=(
        enable_graph_optimization if enable_graph_optimization is not None else ov.enable_graph_optimization
      ),
      enable_sharding=ov.enable_sharding,
      plugin_settings=ov.plugin_settings,
      validation_report=ov.validation_report,
      search_path=ov.search_path,
      mode=ov.mode,
      opt_level=ov.opt_level,
      execution_backend=ov.execution_backend,
      enable_on_device_execution=ov.enable_on_device_execution,
      emit_backward_code=ov.emit_backward_code,
    )
    cfg = RuntimeConfig.load(merged)
    return cls(semantics=semantics, config=cfg, hook_registry=hook_registry)

  def run(
    self,
    code: str,
    *,
    execution_context: EngineExecutionContext | None = None,
  ) -> ConversionResult:
    """Execute the complete conversion pipeline on the input code.

    Args:
        code: Input source code string to convert.
        execution_context: Optional parent ``EngineExecutionContext`` to attach nested child sub-traces.

    Returns:
        ConversionResult containing the transpiled code, diagnostics, and trace events.

    Raises:
        ConfigurationError: If ``self.config.intermediate`` was mutated to an unsupported value.
    """
    validate_intermediate_format(self.config.intermediate)
    exec_ctx = execution_context if execution_context is not None else EngineExecutionContext()
    tracer = exec_ctx.tracer

    with bind_tracer(tracer), bind_hook_registry(self.hook_registry):
      tracer.start_phase("Pipeline Start", f"{self.source} -> {self.target}")

      try:
        if self.config.intermediate in ["ir", "ml_switcheroo_ir"]:
          from ml_switcheroo.core.monad import (
            CompileM,
            kleisli_pipeline,
            lift_domain_conversion_result,
            step_to_conversion_result,
          )
          from ml_switcheroo.core.strategies import CompileEnv
          from ml_switcheroo.errors import SwitcherooDomainError

          tracer.start_phase("Intermediate Pipeline", f"{self.source} -> IR -> {self.target}")
          compile_env = CompileEnv(engine=self, tracer=tracer, hook_registry=self.hook_registry)

          def _ir_hop_to(src_code: str) -> CompileM[CompileEnv, str, SwitcherooDomainError]:
            """Run Hop 1 (``self.source -> ir``) and lift diagnostics into ``CompileM[..., SwitcherooDomainError]``.

            Args:
                src_code: Original source code string.

            Returns:
                Monadic step yielding canonical IR text.
            """
            engine_to_ir = ASTEngine.from_options(
              semantics=self.semantics,
              source=self.source,
              target="ir",
              strict_mode=self.strict_mode,
              hook_registry=self.hook_registry,
            )
            if isinstance(engine_to_ir, ASTEngine):
              engine_to_ir.config = self.config.model_copy(
                update={
                  "source_framework": self.source,
                  "source_flavour": None,
                  "target_framework": "ir",
                  "target_flavour": None,
                  "intermediate": None,
                }
              )
            return lift_domain_conversion_result(engine_to_ir.run(src_code, execution_context=exec_ctx))

          def _ir_hop_from(ir_code: str) -> CompileM[CompileEnv, str, SwitcherooDomainError]:
            """Run Hop 2 (``ir -> self.target``) and lift diagnostics into ``CompileM[..., SwitcherooDomainError]``.

            Args:
                ir_code: Intermediate IR string produced by Hop 1.

            Returns:
                Monadic step yielding target source code.
            """
            engine_from_ir = ASTEngine.from_options(
              semantics=self.semantics,
              source="ir",
              target=self.target,
              strict_mode=self.strict_mode,
              hook_registry=self.hook_registry,
            )
            if isinstance(engine_from_ir, ASTEngine):
              engine_from_ir.config = self.config.model_copy(
                update={
                  "source_framework": "ir",
                  "source_flavour": None,
                  "target_framework": self.target,
                  "target_flavour": None,
                  "intermediate": None,
                }
              )
            return lift_domain_conversion_result(engine_from_ir.run(ir_code, execution_context=exec_ctx))

          ir_pipeline = kleisli_pipeline([_ir_hop_to, _ir_hop_from])
          chained_step = ir_pipeline(code).run(compile_env)
          tracer.end_phase()
          tracer.end_phase()
          return step_to_conversion_result(chained_step, tracer=tracer)

        from ml_switcheroo.core.strategies import STRATEGY_REGISTRY

        result: ConversionResult | None = None
        for strategy in STRATEGY_REGISTRY:
          if strategy.can_handle(self):
            result = strategy.execute(self, code, tracer)
            break

        if result is None:
          raise TranslationError(f"No conversion strategy available for '{self.source}' -> '{self.target}'.")

        tracer.end_phase()
        return ConversionResult(
          code=result.code,
          errors=result.errors,
          warnings=result.warnings,
          success=result.success,
          trace_events=tracer.export(),
          runtime_trace=result.runtime_trace,
        )
      except (
        MLSwitcherooError,
        NotImplementedError,
        SyntaxError,
        cst.ParserSyntaxError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        RuntimeError,
      ) as e:
        import logging

        logging.error(f"ASTEngine Error: {e}", exc_info=True)
        tracer.end_phase()
        return ConversionResult(
          code=code,
          errors=[f"Critical Failure: {e!s}"],
          success=False,
          trace_events=tracer.export(),
        )

  def run_monadic(
    self,
    code: str,
    *,
    execution_context: EngineExecutionContext | None = None,
  ) -> "CompileM[CompileEnv, str, SwitcherooDomainError]":
    """Execute the conversion pipeline as a pure ``CompileM[CompileEnv, str, SwitcherooDomainError]`` computation.

    Args:
        code: Input source code string to convert.
        execution_context: Optional parent ``EngineExecutionContext``.

    Returns:
        ``CompileM[CompileEnv, str, SwitcherooDomainError]`` yielding transpiled code and ``DiagnosticLog``.
    """
    from ml_switcheroo.core.monad import CompileM, lift_domain_conversion_result
    from ml_switcheroo.errors import CliConfigurationFault
    from ml_switcheroo.exceptions import ConfigurationError

    def _step(_env: "CompileEnv") -> "CompileStepResult[str, SwitcherooDomainError]":
      """Run ``self.run`` and lift its ``ConversionResult`` into ``CompileStepResult``.

      Args:
          _env: Reader ``CompileEnv``.

      Returns:
          ``CompileStepResult[str, SwitcherooDomainError]``.
      """
      try:
        conv = self.run(code, execution_context=execution_context)
      except ConfigurationError as exc:
        fail_m: CompileM[CompileEnv, str, SwitcherooDomainError] = CompileM.fail(
          CliConfigurationFault(field_name="intermediate", detail=str(exc))
        )
        return fail_m.run(_env)
      lifted_m: CompileM[CompileEnv, str, SwitcherooDomainError] = lift_domain_conversion_result(conv)
      return lifted_m.run(_env)

    return CompileM(_step)

  def parse(self, code: str) -> cst.Module:
    """Parse a Python source code string into a LibCST Module.

    Args:
        code: The Python source code as a string.

    Returns:
        A libcst.Module representation of the input source code.
    """
    return cst.parse_module(code)

  def to_source(self, tree: cst.Module) -> str:
    """Convert a LibCST Module back into its source code string representation.

    Args:
        tree: The LibCST Module to be serialized.

    Returns:
        The generated source code as a string.
    """
    return tree.code

  def _graph_to_mermaid(self, tree: cst.CSTNode) -> str:
    """Generate a Mermaid diagram definition representing the CST structure.

    Args:
        tree: The LibCST node to visualize.

    Returns:
        A string containing the Mermaid diagram definition.
    """
    return MermaidGenerator().generate(tree)

  @staticmethod
  def _collect_escape_hatch_errors(code: str, tracer: TraceLogger, *, marker_hint: str) -> list[str]:
    """Check ``code`` for multi-dialect escape-hatch markers and log a warning when present.

    Args:
        code: Generated target source text.
        tracer: Execution tracer recording phase warnings.
        marker_hint: Human-readable marker summary included in the diagnostic message.

    Returns:
        Single-element error list when escape hatches exist, otherwise ``[]``.
    """
    if EscapeHatch.count_hatches_any_dialect(code) > 0:
      msg = f"Escape Hatches Detected: Partial conversion. Inspect output for '{marker_hint}' blocks."
      tracer.log_warning(msg)
      return [msg]
    return []

  def run_compiler_pipeline(self, code: str, tracer: TraceLogger) -> ConversionResult:
    """Execute the Graph-based compiler pipeline.

    Args:
        code: The input source code string.
        tracer: The execution tracer to log phases and mutations.

    Returns:
        A ConversionResult containing the compiled target code and execution trace.
    """
    return self._run_compiler_pipeline(code, tracer)

  def _run_compiler_pipeline(self, code: str, tracer: TraceLogger) -> ConversionResult:
    """Run the Graph-based compiler pipeline for Instruction Set Architectures (ISAs).

    This pipeline handles conversion for targets like NVIDIA_SASS, RDNA, or graph-level
    optimizations such as sharding. It parses the source into a graph, optimizes it
    (if enabled), applies sharding inference, and then runs a compiler backend
    to emit target code.

    Args:
        code: The input source code string.
        tracer: The execution tracer to log phases and mutations.

    Returns:
        A ConversionResult containing the compiled target code and execution trace.

    Raises:
        NotImplementedError: If no frontend is available for the source framework.
        ValueError: If no backend is found for the target framework.
    """
    tracer.start_phase("Compiler Pipeline", f"{self.source}->Graph->{self.target}")
    graph = None
    if not is_isa_source(self.source):
      # Special case: MLIR source ingestion is handled by ingest_code which returns CST,
      # but for MLIR roundtrip we want to reach MlirBackend via graph only if possible.
      # But MlirToPythonGenerator produces CST.
      # If source is MLIR and target is MLIR, logic requires special bridge.
      # The Registry identifies 'python' as the frontend for 'mlir', which is PythonFrontend.
      # PythonFrontend works on Python Code (CST).
      # If we pass MLIR *text* to PythonFrontend, it will fail to parse as python.
      # We need to use ingest_code's logic to parse MLIR to Python CST first IF we need python intermediate.

      # However, `is_isa_source` returns False for MLIR. So we arrive here.
      # If source is not an ISA, assume python structure.
      # If the input text is actually MLIR, PythonFrontend crashes.
      # We must use ingest_code to normalize to AST, THEN extract Graph.
      try:
        # We reuse the ingestion logic to get a Python CST from the source, whatever it is
        source_adapter = get_adapter(self.source)
        cst_tree = ingest_code(code, self.source, self.target, source_adapter, tracer)
        code_for_graph = self.to_source(cst_tree)
        frontend = PythonFrontend(code_for_graph)
        graph = frontend.parse_to_graph()
      except (cst.ParserSyntaxError, SyntaxError, ValueError, TypeError, AttributeError, KeyError, RuntimeError) as exc:
        import logging

        logging.getLogger(__name__).debug("Ingestion fallback to raw PythonFrontend: %s", exc)
        tracer.log_warning(f"Ingestion failed ({exc}); falling back to direct PythonFrontend parsing.")
        frontend = PythonFrontend(code)
        graph = frontend.parse_to_graph()

    else:
      # ISA / Graph Source logic via uniform FrontendWitness
      frontend_witness = resolve_frontend_witness(self.source)
      if frontend_witness is None:
        raise NotImplementedError(f"No frontend for {self.source}")

      def _ingest_text_to_graph(raw_src: str) -> LogicalGraph:
        """Ingest MLIR/DSL text through CST ingestion into `PythonFrontend` graph lifting.

        Args:
            raw_src: Raw textual dialect source code.

        Returns:
            Lifted `LogicalGraph` instance.
        """
        source_adapter = get_adapter(self.source)
        cst_tree = ingest_code(raw_src, self.source, self.target, source_adapter, tracer)
        code_for_graph = self.to_source(cst_tree)
        return PythonFrontend(code_for_graph).parse_to_graph()

      lifted = frontend_witness.lift_to_graph(
        code,
        FrontendEnv(
          source_framework=self.source,
          target_framework=self.target,
          semantics=self.semantics,
          code_ingestor=_ingest_text_to_graph,
        ),
      )
      if isinstance(lifted, Err):
        raise lifted.error
      graph = lifted.value.graph

    if graph is None:
      raise TranslationError(f"Frontend for '{self.source}' failed to produce a LogicalGraph.")

    if self.config.enable_graph_optimization:
      from ml_switcheroo.core.compiler.compiler_passes import run_multi_pass_optimizer
      from ml_switcheroo.core.graph_optimizer import GraphOptimizer

      tracer.start_phase("Optimization", "Fusion")
      patterns = self.semantics.get_patterns()
      optimizer = GraphOptimizer(patterns, semantics=self.semantics)
      graph = optimizer.optimize(graph)
      if isinstance(graph, LogicalGraph):
        from ml_switcheroo.core.compiler.ir import clone_logical_graph

        run_multi_pass_optimizer(clone_logical_graph(graph), self.config.opt_level, tracer)
      tracer.log_mutation("Graph Optimization", "(Graph)", "(Optimized Graph)")
      tracer.log_snapshot("After Optimization", "graph TD; A-->B;", "...")
      tracer.end_phase()

    if self.config.enable_sharding:
      from ml_switcheroo.core.compiler.sharding import apply_sharding_passes

      graph = apply_sharding_passes(graph, fuse=self._is_sharding_fusion_target())

    backend_cls = get_backend_class(self.target)
    if not backend_cls:
      raise ValueError(f"No backend found for {self.target}")

    backend: CompilerBackend = instantiate_backend(
      backend_cls=backend_cls,
      target=self.target,
      semantics=self.semantics,
    )

    warnings: list[str] = []
    try:
      from ml_switcheroo.analysis.static_safety import StaticSafetyScanner

      safety_diags = StaticSafetyScanner.scan(code)
      for diag in safety_diags:
        warning_msg = f"[{diag.category.value}] {diag.message} Recommendation: {diag.recommendation}"
        warnings.append(warning_msg)
        tracer.log_warning(warning_msg)
    except (cst.ParserSyntaxError, SyntaxError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
      import logging

      logging.getLogger(__name__).debug("StaticSafetyScanner skipped in compiler pipeline: %s", exc)

    runtime_trace: RuntimeTraceReport | None = None
    if self.config.enable_on_device_execution:
      tracer.start_phase("Runtime Forward & Backward Pass", f"On-Device ({self.source} -> {self.target})")
      runtime_trace = run_on_device_trace(
        code=code,
        source_fw=self.source,
        target_fw=self.target,
        semantics=self.semantics,
        config=self.config,
      )
      hydrate_graph_with_runtime_trace(graph, runtime_trace)
      tracer.end_phase()

    if self.config.enable_on_device_execution or not is_isa_source(self.source):
      backend.configure_emission(emit_trivia_comments=True)

    output_code = backend.compile(graph)
    compiler_errors = self._collect_escape_hatch_errors(
      output_code,
      tracer,
      marker_hint="<SWITCHEROO_FAILED_TO_TRANS>",
    )

    tracer.log_mutation("Codegen", "(Graph)", output_code)
    tracer.end_phase()
    return ConversionResult(
      code=output_code,
      success=True,
      errors=compiler_errors,
      warnings=warnings,
      trace_events=tracer.export(),
      runtime_trace=runtime_trace,
    )

  def run_rewriter_pipeline(self, code: str, tracer: TraceLogger) -> ConversionResult:
    """Execute the structural CST rewriter pipeline.

    Args:
        code: The input source code string.
        tracer: The execution tracer to log phases and mutations.

    Returns:
        A ConversionResult containing the rewritten code and diagnostics.
    """
    return self._run_rewriter_pipeline(code, tracer)

  def _run_rewriter_pipeline(self, code: str, tracer: TraceLogger) -> ConversionResult:
    """Run the structural rewriter pipeline with optional graph loopback optimization.

    This pipeline performs AST-to-AST rewriting for high-level frameworks. It
    first ingests the code into a CST, optionally extracts and optimizes the
    computation graph (loopback), patches the CST with the optimized graph, and
    then applies structural, API, and auxiliary passes followed by import fixing.

    Args:
        code: The input source code string.
        tracer: The execution tracer to log phases and mutations.

    Returns:
        A ConversionResult containing the rewritten code, status, and any
        warnings or validation errors.
    """
    tracer.start_phase("Rewriter Pipeline", "AST Transformation")

    # 1. Ingestion
    source_adapter = get_adapter(self.source)
    tree = ingest_code(code, self.source, self.target, source_adapter, tracer)
    tracer.log_snapshot("After Ingestion", self._graph_to_mermaid(tree), self.to_source(tree))

    # 1.25. On-Device Forward & Backward Execution
    runtime_trace: RuntimeTraceReport | None = None
    if self.config.enable_on_device_execution:
      tracer.start_phase("Runtime Forward & Backward Pass", f"On-Device ({self.source} -> {self.target})")
      runtime_trace = run_on_device_trace(
        code=code,
        source_fw=self.source,
        target_fw=self.target,
        semantics=self.semantics,
        config=self.config,
      )
      if runtime_trace.executed and (runtime_trace.resolved_constructors or runtime_trace.loop_trip_counts):
        tree = tree.visit(SourceLazyConcretizer(runtime_trace))
      tracer.log_snapshot("After On-Device Execution", self._graph_to_mermaid(tree), self.to_source(tree))
      tracer.end_phase()

    # 1.5. Graph-Guided Optimization (The "Loopback")
    if self.config.enable_graph_optimization:
      tracer.start_phase("Graph Guided Rewriting", "Fusion & Surgery")
      try:
        from ml_switcheroo.core.compiler.backends.python_snippet import PythonSnippetEmitter
        from ml_switcheroo.core.compiler.compiler_passes import (
          CSTConstantFolder,
          run_multi_pass_optimizer,
        )
        from ml_switcheroo.core.compiler.differ import GraphDiffer
        from ml_switcheroo.core.graph_optimizer import GraphOptimizer
        from ml_switcheroo.core.rewriter.patcher import GraphPatcher

        tree = tree.visit(CSTConstantFolder())

        # A. Extraction
        extractor = GraphExtractor()
        tree.visit(extractor)
        original_graph = extractor.graph
        provenance = extractor.node_map

        if original_graph.nodes:
          # B. Optimization (Provenance-emitting Writer pass)
          patterns = self.semantics.get_patterns()
          optimizer = GraphOptimizer(patterns, semantics=self.semantics)
          proven_opt, fusion_actions = optimizer.optimize_with_provenance(original_graph)
          optimized_graph = proven_opt.graph

          if self.config.enable_sharding:
            from ml_switcheroo.core.compiler.sharding import apply_sharding_passes

            optimized_graph = apply_sharding_passes(optimized_graph, fuse=self._is_sharding_fusion_target())

          # Run middle-end multi-pass optimizer on a clone for pass telemetry while preserving differ anchors
          from ml_switcheroo.core.compiler.ir import clone_logical_graph

          compiler_graph_copy = clone_logical_graph(optimized_graph)
          run_multi_pass_optimizer(compiler_graph_copy, self.config.opt_level, tracer)

          # C. Differ (consumes optimizer PatchAction provenance directly)
          differ = GraphDiffer(semantics=self.semantics)
          plan = differ.diff(original_graph, optimized_graph, provenance_actions=fusion_actions)

          # D. Patching
          if plan:
            emitter = PythonSnippetEmitter(framework=self.target)
            patcher = GraphPatcher(plan, provenance, emitter)
            tree = tree.visit(patcher)
            tracer.log_mutation(
              "Graph Patching",
              "Original CST",
              self.to_source(tree),
            )
            tracer.log_snapshot(
              "After Graph Patching",
              self._graph_to_mermaid(tree),
              self.to_source(tree),
            )
          else:
            tracer.log_mutation("Graph Patching", "No Plan", "Skipped")
      except (cst.ParserSyntaxError, SyntaxError, ValueError, TypeError, AttributeError, KeyError, RuntimeError) as e:
        tracer.log_warning(f"Graph Optimization failed, proceeding with raw CST: {e}")

      tracer.end_phase()

    # 2. Static Pre-Analysis (SymbolTable + Lifecycle)
    symbol_table, pre_warnings = self._run_pre_rewrite_analysis(tree, tracer)
    tracer.log_snapshot("After Analysis", self._graph_to_mermaid(tree), self.to_source(tree))

    # 3. Rewriting (Pipeline)
    context = RewriterContext(
      semantics=self.semantics,
      config=self.config,
      symbol_table=symbol_table,
      runtime_trace=runtime_trace,
      hook_registry=self.hook_registry,
    ).with_tracer(tracer)

    # Construct Pipeline
    pipeline = RewriterPipeline(
      [
        StructuralPass(),  # Class and signature changes
        FunctionalMutationPass(),  # In-place mutations, indexing, PRNG state
        ApiPass(),  # Core logic, calls, attributes
        AuxiliaryPass(),  # Decorators and safety mechanisms
        RuntimeAnnotationPass(),  # On-device constructor concretization & telemetry
      ]
    )

    tree = pipeline.run(tree, context)
    tracer.log_snapshot("After Rewriting", self._graph_to_mermaid(tree), self.to_source(tree))

    # 4. Import Fixing
    if self.config.enable_import_fixer:
      resolver = ImportResolver(self.semantics)
      resolution_plan = resolver.resolve(tree, self.target)

      usage_scanner = GlobalUsageScanner()
      tree.visit(usage_scanner)
      used_names = set(usage_scanner.used_names)
      from ml_switcheroo.core.import_fixer.resolution import ResolutionPlan

      if isinstance(resolution_plan, ResolutionPlan):
        for mod_prefix, alias_name in resolution_plan.path_to_alias.items():
          if resolver._is_path_used(tree, mod_prefix):
            used_names.add(alias_name)

      source_frameworks = self.semantics.get_framework_ecosystem(self.config.source_framework)
      source_frameworks.update(self.semantics.get_framework_ecosystem(self.config.effective_source))

      fixer = ImportFixer(
        plan=resolution_plan,
        source_frameworks=source_frameworks,
        used_names=used_names,
        has_escape_hatches=EscapeHatch.count_hatches_any_dialect(tree.code) > 0,
      )
      tree = tree.visit(fixer)
      tracer.log_snapshot("After Import Fixing", self._graph_to_mermaid(tree), self.to_source(tree))

    # 5. Emission
    final_code = tree.code

    # Trace

    # 6. Checks
    errors = self._collect_escape_hatch_errors(final_code, tracer, marker_hint="# <SWITCHEROO...")

    if self.strict_mode:
      tracer.start_phase("Structural Linter", "Safety Verification")
      src_eco = self.semantics.get_framework_ecosystem(self.source)
      src_eco.update(self.semantics.get_framework_ecosystem(self.config.source_framework))
      tgt_eco = self.semantics.get_framework_ecosystem(self.target)
      struct_diags = lint_structure(tree, self.target, forbidden_roots=(src_eco - tgt_eco) or {self.source})
      list_errors = [d.message for d in struct_diags]
      if list_errors:
        tracer.log_warning(f"Linter errors: {list_errors}")
        errors.extend(list_errors)
      tracer.end_phase()

    warnings = self._collect_post_rewrite_warnings(tree, symbol_table, pre_warnings, tracer)

    tracer.end_phase()
    return ConversionResult(
      code=final_code,
      success=True,
      errors=errors,
      warnings=warnings,
      trace_events=tracer.export(),
      runtime_trace=runtime_trace,
    )

  def _run_pre_rewrite_analysis(
    self,
    tree: cst.Module,
    tracer: TraceLogger,
  ) -> "tuple[SymbolTable | None, list[str]]":
    """Run ``SymbolTableAnalyzer`` and ``InitializationTracker`` prior to CST rewriting.

    Args:
        tree: Ingested source ``cst.Module``.
        tracer: Active ``TraceLogger``.

    Returns:
        Tuple of ``(symbol_table_or_none, lifecycle_warnings)``.
    """
    from ml_switcheroo.analysis.lifecycle import InitializationTracker
    from ml_switcheroo.analysis.symbol_table import SymbolTable, SymbolTableAnalyzer

    symbol_table: SymbolTable | None = None
    warnings: list[str] = []
    try:
      analyzer = SymbolTableAnalyzer(self.semantics, raise_on_fault=False)
      tree.visit(analyzer)
      symbol_table = analyzer.table
    except (cst.ParserSyntaxError, SyntaxError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
      import logging

      logging.getLogger(__name__).debug("SymbolTableAnalyzer skipped: %s", exc)

    try:
      tracker = InitializationTracker()
      tree.visit(tracker)
      for msg in tracker.warnings:
        warnings.append(msg)
        tracer.log_warning(msg)
    except (cst.ParserSyntaxError, SyntaxError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
      import logging

      logging.getLogger(__name__).debug("InitializationTracker skipped: %s", exc)
    return symbol_table, warnings

  def _collect_post_rewrite_warnings(
    self,
    tree: cst.Module,
    symbol_table: "SymbolTable | None",
    initial_warnings: list[str],
    tracer: TraceLogger,
  ) -> list[str]:
    """Collect post-rewrite purity and static-safety warnings on ``tree``.

    Args:
        tree: Rewritten ``cst.Module``.
        symbol_table: Optional ``SymbolTable`` from pre-analysis.
        initial_warnings: Pre-analysis warnings (e.g. lifecycle warnings).
        tracer: Active ``TraceLogger``.

    Returns:
        Combined list of advisory warning strings.
    """
    warnings = list(initial_warnings)
    from ml_switcheroo.semantics.schema import PluginTraits

    @typing.runtime_checkable
    class _PluginTraitsAdapter(typing.Protocol):
      """Protocol for adapters exposing ``plugin_traits``."""

      @property
      def plugin_traits(self) -> PluginTraits:
        """Return plugin capability flags.

        Returns:
            ``PluginTraits`` model.
        """
        ...

    target_adapter = get_adapter(self.target)
    if isinstance(target_adapter, _PluginTraitsAdapter) and target_adapter.plugin_traits.enforce_purity_analysis:
      try:
        from ml_switcheroo.analysis.purity import PurityEnv, analyze_purity

        _, purity_diags = analyze_purity(
          tree,
          PurityEnv(semantics=self.semantics, source_framework=self.source, symbol_table=symbol_table),
        )
        for pdiag in purity_diags:
          pmsg = f"[purity] {pdiag.message}"
          warnings.append(pmsg)
          tracer.log_warning(pmsg)
      except (cst.ParserSyntaxError, SyntaxError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
        import logging

        logging.getLogger(__name__).debug("PurityScanner skipped: %s", exc)

    try:
      from ml_switcheroo.analysis.static_safety import StaticSafetyScanner

      safety_diags = StaticSafetyScanner.scan(tree)
      for diag in safety_diags:
        warning_msg = f"[{diag.category.value}] {diag.message} Recommendation: {diag.recommendation}"
        warnings.append(warning_msg)
        tracer.log_warning(warning_msg)
    except (cst.ParserSyntaxError, SyntaxError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
      import logging

      logging.getLogger(__name__).debug("StaticSafetyScanner skipped in rewriter pipeline: %s", exc)
    return warnings

  def _is_sharding_fusion_target(self) -> bool:
    """Check whether the target framework requires sharded QKV/SwiGLU/VisionPatch fusion passes.

    Returns:
        True if target framework uses functional XLA/pjit sharding fusion.
    """
    from ml_switcheroo.semantics.schema import PluginTraits

    @typing.runtime_checkable
    class _PluginTraitsAdapter(typing.Protocol):
      """Protocol for adapters exposing ``plugin_traits``."""

      @property
      def plugin_traits(self) -> PluginTraits:
        """Return plugin capability flags.

        Returns:
            ``PluginTraits`` model.
        """
        ...

    adapter = get_adapter(self.target)
    if isinstance(adapter, _PluginTraitsAdapter):
      pt = adapter.plugin_traits
      return bool(pt.supports_sharding or pt.enforce_purity_analysis)
    return False

  @property
  def strict_mode(self) -> bool:
    """Support property to retrieve the strict mode setting from config.

    Returns:
        True if strict mode is enabled, False otherwise.
    """
    return self.config.strict_mode
