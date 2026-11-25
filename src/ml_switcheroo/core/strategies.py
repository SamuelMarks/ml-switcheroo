"""Monadic Pipeline Strategies for ASTEngine (`CompileM[CompileEnv, str, CompileError]`).

Implements the Strategy pattern inside the pure compiler monad `CompileM`, ensuring
that multi-hop pipelines (such as `Source -> StableHLO -> Target`) monoidally
concatenate `DiagnosticLog` warnings, escape hatches, and trace events via `CompileM.and_then`.
"""

from __future__ import annotations

import dataclasses
import typing

from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.conversion_result import ConversionResult
from ml_switcheroo.core.hooks import HookRegistry, get_default_hook_registry
from ml_switcheroo.core.monad import (
  CompileError,
  CompileM,
  lift_conversion_result,
  step_to_conversion_result,
)
from ml_switcheroo.core.tracer import TraceLogger
from ml_switcheroo.semantics.manager import SemanticsManager


class EngineHost(typing.Protocol):
  """Typed protocol for the orchestration engine executing pipeline strategies.

  Attributes:
      source: Source framework/dialect identifier.
      target: Target framework/dialect identifier.
      config: Active `RuntimeConfig` instance.
      semantics: Active `SemanticsManager` instance.
  """

  source: str
  target: str
  config: RuntimeConfig
  semantics: SemanticsManager

  def run_compiler_pipeline(self, code: str, tracer: TraceLogger) -> ConversionResult:
    """Execute the graph-based compiler pipeline.

    Args:
        code: Input source code string.
        tracer: Execution tracer instance.

    Returns:
        `ConversionResult` containing compiled code and diagnostics.
    """
    ...

  def run_rewriter_pipeline(self, code: str, tracer: TraceLogger) -> ConversionResult:
    """Execute the CST-based high-level rewriter pipeline.

    Args:
        code: Input source code string.
        tracer: Execution tracer instance.

    Returns:
        `ConversionResult` containing rewritten code and diagnostics.
    """
    ...


@typing.runtime_checkable
class _HookRegistryOwnerProtocol(typing.Protocol):
  """Protocol for `EngineHost` instances exposing an explicit `hook_registry`.

  Attributes:
      hook_registry: Bound `HookRegistry` instance.
  """

  hook_registry: HookRegistry


@dataclasses.dataclass(frozen=True, slots=True)
class CompileEnv:
  """Immutable `Reader` environment threaded through `CompileM` pipeline strategies.

  Attributes:
      engine: Host orchestration engine instance.
      tracer: Explicit `TraceLogger` instance for phase and mutation telemetry.
      hook_registry: Explicit `HookRegistry` instance for plugin dispatch.
  """

  engine: EngineHost
  tracer: TraceLogger
  hook_registry: HookRegistry


def make_compile_env(engine: EngineHost, tracer: TraceLogger) -> CompileEnv:
  """Construct an immutable `CompileEnv` from `engine` and `tracer`.

  Args:
      engine: Host orchestration engine instance.
      tracer: Active `TraceLogger` instance.

  Returns:
      Populated `CompileEnv`.
  """
  reg = engine.hook_registry if isinstance(engine, _HookRegistryOwnerProtocol) else get_default_hook_registry()
  return CompileEnv(engine=engine, tracer=tracer, hook_registry=reg)


class PipelineStrategy:
  """Base class for an execution strategy in `ASTEngine` backed by `CompileM`."""

  def can_handle(self, engine: EngineHost) -> bool:
    """Determine if this strategy should handle the current engine configuration.

    Args:
        engine: The orchestration engine instance holding source/target config.

    Returns:
        `True` if this strategy supports the configured conversion, `False` otherwise.

    Raises:
        NotImplementedError: Must be implemented by concrete strategy subclasses.
    """
    _ = engine
    raise NotImplementedError

  def execute_monadic(self, code: str) -> CompileM[CompileEnv, str, CompileError]:
    """Build a monadic `CompileM` computation converting `code` under `CompileEnv`.

    Args:
        code: Input source code string to convert.

    Returns:
        `CompileM[CompileEnv, str, CompileError]` computation.

    Raises:
        NotImplementedError: Must be implemented by concrete strategy subclasses.
    """
    _ = code
    raise NotImplementedError

  def execute(self, engine: EngineHost, code: str, tracer: TraceLogger) -> ConversionResult:
    """Execute `self.execute_monadic(code)` under `CompileEnv` and materialize `ConversionResult`.

    Args:
        engine: The orchestration engine instance.
        code: The input source code string to convert.
        tracer: The execution tracer capturing pipeline phases and mutations.

    Returns:
        `ConversionResult` with generated code, status, warnings, and trace events.
    """
    env = make_compile_env(engine, tracer)
    step = self.execute_monadic(code).run(env)
    return step_to_conversion_result(step, tracer=tracer)


def _run_sub_engine_hop(
  hop_config: RuntimeConfig,
  input_code: str,
) -> CompileM[CompileEnv, str, CompileError]:
  """Execute a single `ASTEngine` hop inside `CompileM`, lifting warnings and traces into `DiagnosticLog`.

  Args:
      hop_config: `RuntimeConfig` for the sub-engine hop.
      input_code: Source text passed into this hop.

  Returns:
      `CompileM[CompileEnv, str, CompileError]` yielding the hop's output code.
  """

  def _hop(env: CompileEnv) -> CompileM[CompileEnv, str, CompileError]:
    """Run `ASTEngine` for `hop_config` using `env`'s tracer and hook registry.

    Args:
        env: Current `CompileEnv`.

    Returns:
        Lifted `CompileM` result from the sub-engine execution.
    """
    from ml_switcheroo.core.engine import ASTEngine, EngineExecutionContext

    exec_ctx = EngineExecutionContext(tracer=env.tracer)
    sub_engine = ASTEngine(
      semantics=env.engine.semantics,
      config=hop_config,
      hook_registry=env.hook_registry,
    )
    res = sub_engine.run(input_code, execution_context=exec_ctx)
    return lift_conversion_result(res)

  return CompileM[CompileEnv, CompileEnv, CompileError].ask().and_then(_hop)


class IntermediateMlirStrategy(PipelineStrategy):
  """Strategy for `intermediate='mlir'` and `intermediate='stablehlo'` multi-hop roundtrips."""

  def can_handle(self, engine: EngineHost) -> bool:
    """Check whether the engine requests an MLIR or StableHLO intermediate bridge.

    Args:
        engine: The orchestration engine instance.

    Returns:
        `True` when `intermediate` is `'mlir'` or `'stablehlo'` between non-MLIR endpoints.
    """
    return (
      engine.config.intermediate in ("mlir", "stablehlo")
      and engine.source not in ("mlir", "stablehlo")
      and engine.target not in ("mlir", "stablehlo")
    )

  def execute_monadic(self, code: str) -> CompileM[CompileEnv, str, CompileError]:
    """Sequence `Source -> Intermediate -> Target` via `CompileM.and_then` without losing hop-1 warnings.

    Args:
        code: Input source code string.

    Returns:
        `CompileM[CompileEnv, str, CompileError]` preserving multi-hop warnings and traces.
    """

    def _dispatch(env: CompileEnv) -> CompileM[CompileEnv, str, CompileError]:
      """Select and run the StableHLO or MLIR intermediate Kleisli pipeline.

      Args:
          env: Active `CompileEnv`.

      Returns:
          `CompileM` computation for the requested intermediate format.
      """
      from ml_switcheroo.core.ingestion import ingest_code
      from ml_switcheroo.core.mlir.emitter import PythonToMlirEmitter
      from ml_switcheroo.core.mlir.generator import MlirToPythonGenerator
      from ml_switcheroo.core.mlir.parser import MlirParser
      from ml_switcheroo.frameworks.base import get_adapter

      engine = env.engine
      tracer = env.tracer

      if engine.config.intermediate == "stablehlo":
        tracer.start_phase("StableHLO Bridge", f"{engine.source} -> StableHLO -> {engine.target}")
        to_shlo_cfg = engine.config.model_copy(
          update={
            "target_framework": "stablehlo",
            "target_flavour": None,
            "intermediate": None,
          }
        )
        from_shlo_cfg = engine.config.model_copy(
          update={
            "source_framework": "stablehlo",
            "source_flavour": None,
            "intermediate": None,
          }
        )
        chained = _run_sub_engine_hop(to_shlo_cfg, code).and_then(
          lambda shlo_code: _run_sub_engine_hop(from_shlo_cfg, shlo_code)
        )
        step = chained.run(env)
        tracer.end_phase()
        return CompileM(lambda _e: step)

      tracer.start_phase("MLIR Bridge", f"{engine.source} -> MLIR -> {engine.target}")
      source_adapter = get_adapter(engine.source)
      source_tree = ingest_code(code, engine.source, "mlir", source_adapter, tracer)
      mlir_module = PythonToMlirEmitter().convert(source_tree)
      mlir_text = mlir_module.to_text()
      tracer.log_mutation("MLIR Lowering", code, mlir_text)

      parsed_mlir = MlirParser(mlir_text).parse()
      lifted_tree = MlirToPythonGenerator().generate(parsed_mlir)
      lifted_code = lifted_tree.code
      tracer.log_mutation("MLIR Lifting", mlir_text, lifted_code)

      direct_cfg = engine.config.model_copy(update={"intermediate": None})
      mlir_step = _run_sub_engine_hop(direct_cfg, lifted_code).run(env)
      tracer.end_phase()
      return CompileM(lambda _e: mlir_step)

    return CompileM[CompileEnv, CompileEnv, CompileError].ask().and_then(_dispatch)


class VisualStrategy(PipelineStrategy):
  """Strategy for HTML, TikZ, and LaTeX visualizations."""

  def can_handle(self, engine: EngineHost) -> bool:
    """Check whether the target is a visual markup DSL (HTML, TikZ, or LaTeX).

    Args:
        engine: The orchestration engine instance.

    Returns:
        `True` if the target framework is `html`, `tikz`, or `latex_dsl`.
    """
    return engine.target in ["html", "tikz", "latex_dsl"]

  def execute_monadic(self, code: str) -> CompileM[CompileEnv, str, CompileError]:
    """Execute the compiler graph pipeline inside `CompileM` to render visual markup.

    Args:
        code: Input source code string.

    Returns:
        `CompileM[CompileEnv, str, CompileError]` yielding rendered visual markup.
    """
    return (
      CompileM[CompileEnv, CompileEnv, CompileError]
      .ask()
      .and_then(lambda env: lift_conversion_result(env.engine.run_compiler_pipeline(code, env.tracer)))
    )


class MlirCompilationStrategy(PipelineStrategy):
  """Strategy for MLIR and StableHLO targets."""

  def can_handle(self, engine: EngineHost) -> bool:
    """Check whether the target is MLIR or StableHLO.

    Args:
        engine: The orchestration engine instance.

    Returns:
        `True` if the target is `mlir` or `stablehlo`.
    """
    return engine.target in ["mlir", "stablehlo"]

  def execute_monadic(self, code: str) -> CompileM[CompileEnv, str, CompileError]:
    """Execute MLIR or StableHLO emission inside `CompileM`.

    Args:
        code: Input source code string.

    Returns:
        `CompileM[CompileEnv, str, CompileError]` yielding emitted MLIR or StableHLO text.
    """

    def _emit(env: CompileEnv) -> CompileM[CompileEnv, str, CompileError]:
      """Lower ingested CST or ISA graph to MLIR or StableHLO under `env`.

      Args:
          env: Active `CompileEnv`.

      Returns:
          Lifted `CompileM` computation.
      """
      from ml_switcheroo.analysis.static_safety import StaticSafetyScanner
      from ml_switcheroo.core.compiler.registry import is_isa_source
      from ml_switcheroo.core.ingestion import ingest_code
      from ml_switcheroo.core.rewriter.passes.runtime_annotations import SourceLazyConcretizer
      from ml_switcheroo.core.runtime_models import RuntimeTraceReport
      from ml_switcheroo.core.runtime_tracer import run_on_device_trace
      from ml_switcheroo.frameworks.base import get_adapter

      engine = env.engine
      tracer = env.tracer
      if is_isa_source(engine.source):
        return lift_conversion_result(engine.run_compiler_pipeline(code, tracer))

      source_adapter = get_adapter(engine.source)
      tree = ingest_code(code, engine.source, engine.target, source_adapter, tracer)

      if engine.target == "stablehlo":
        from ml_switcheroo.core.mlir.stablehlo_emitter import StableHloEmitter

        runtime_trace: RuntimeTraceReport | None = None
        if engine.config.enable_on_device_execution:
          from ml_switcheroo.core.rewriter.context import RewriterContext
          from ml_switcheroo.core.rewriter.passes.auxiliary import AuxiliaryPass

          tracer.start_phase("Runtime Forward & Backward Pass", f"On-Device ({engine.source} -> {engine.target})")
          runtime_trace = run_on_device_trace(
            code=code,
            source_fw=engine.source,
            target_fw=engine.target,
            semantics=engine.semantics,
            config=engine.config,
          )
          tree = tree.visit(SourceLazyConcretizer(runtime_trace))
          aux_ctx = RewriterContext(
            semantics=engine.semantics,
            config=engine.config,
            runtime_trace=runtime_trace,
            hook_registry=env.hook_registry,
          ).with_tracer(tracer)
          tree = AuxiliaryPass().transform(tree, aux_ctx)
          tracer.end_phase()

        warnings: list[str] = []
        for diag in StaticSafetyScanner.scan(tree):
          warning_msg = f"[{diag.category.value}] {diag.message} Recommendation: {diag.recommendation}"
          warnings.append(warning_msg)
          tracer.log_warning(warning_msg)

        emitter = StableHloEmitter(engine.semantics, runtime_trace=runtime_trace)
        mlir_code = emitter.convert(tree).to_text()
        return lift_conversion_result(
          ConversionResult(
            code=mlir_code,
            success=True,
            warnings=warnings,
            trace_events=tracer.export(),
            runtime_trace=runtime_trace,
          )
        )
      return lift_conversion_result(engine.run_compiler_pipeline(code, tracer))

    return CompileM[CompileEnv, CompileEnv, CompileError].ask().and_then(_emit)


class IsaCompilationStrategy(PipelineStrategy):
  """Strategy for hardware assembly targets and sources (SASS, RDNA) or sharded graphs."""

  def can_handle(self, engine: EngineHost) -> bool:
    """Check whether the conversion involves an ISA source/target or sharding.

    Args:
        engine: The orchestration engine instance.

    Returns:
        `True` if the source or target is an ISA or if sharding is enabled.
    """
    from ml_switcheroo.core.compiler.registry import is_isa_source, is_isa_target

    return is_isa_source(engine.source) or is_isa_target(engine.target) or engine.config.enable_sharding

  def execute_monadic(self, code: str) -> CompileM[CompileEnv, str, CompileError]:
    """Execute the compiler graph pipeline inside `CompileM` for ISA or sharded lowering.

    Args:
        code: Raw source code string.

    Returns:
        `CompileM[CompileEnv, str, CompileError]` yielding compiled target code.
    """

    def _compile_isa(env: CompileEnv) -> CompileM[CompileEnv, str, CompileError]:
      """Route ISA or MLIR on-device pipeline under `env`.

      Args:
          env: Active `CompileEnv`.

      Returns:
          Lifted `CompileM` result.
      """
      from ml_switcheroo.core.compiler.registry import is_isa_target, is_mlir_text_source

      engine = env.engine
      if (
        engine.config.enable_on_device_execution
        and not is_isa_target(engine.target)
        and is_mlir_text_source(engine.source)
      ):
        return lift_conversion_result(engine.run_rewriter_pipeline(code, env.tracer))
      return lift_conversion_result(engine.run_compiler_pipeline(code, env.tracer))

    return CompileM[CompileEnv, CompileEnv, CompileError].ask().and_then(_compile_isa)


class CstRewriterStrategy(PipelineStrategy):
  """Fallback strategy for high-level Python framework CST transpilation."""

  def can_handle(self, engine: EngineHost) -> bool:
    """Return `True` unconditionally as the default fallback strategy.

    Args:
        engine: The orchestration engine instance.

    Returns:
        `True` unconditionally.
    """
    _ = engine
    return True

  def execute_monadic(self, code: str) -> CompileM[CompileEnv, str, CompileError]:
    """Execute the high-level CST rewriter pipeline inside `CompileM`.

    Args:
        code: Input source code string.

    Returns:
        `CompileM[CompileEnv, str, CompileError]` yielding rewritten Python code.
    """
    return (
      CompileM[CompileEnv, CompileEnv, CompileError]
      .ask()
      .and_then(lambda env: lift_conversion_result(env.engine.run_rewriter_pipeline(code, env.tracer)))
    )


# Registry of strategies, order matters (Fallback should be last)
STRATEGY_REGISTRY: list[PipelineStrategy] = [
  IntermediateMlirStrategy(),
  VisualStrategy(),
  MlirCompilationStrategy(),
  IsaCompilationStrategy(),
  CstRewriterStrategy(),
]

__all__ = [
  "STRATEGY_REGISTRY",
  "CompileEnv",
  "CstRewriterStrategy",
  "EngineHost",
  "IntermediateMlirStrategy",
  "IsaCompilationStrategy",
  "MlirCompilationStrategy",
  "PipelineStrategy",
  "VisualStrategy",
  "make_compile_env",
]
