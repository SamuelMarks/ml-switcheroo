"""Monadic Pipeline Strategies for ASTEngine (`CompileM[CompileEnv, str, CompileError]`).

Implements the Strategy pattern inside the pure compiler monad `CompileM`, ensuring
that multi-hop pipelines (such as `Source -> StableHLO -> Target`) monoidally
concatenate `DiagnosticLog` warnings, escape hatches, and trace events via `CompileM.and_then`.
"""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Mapping, Sequence

from ml_switcheroo_ir import (
  DimensionType,
  Err,
  Ok,
  Result,
  ShapeUnificationError,
  TensorShape,
)
from ml_switcheroo_ir.shapes import (
  POLYNOMIAL_RING,
  POLYNOMIAL_SEMIRING,
  Polynomial,
  ShapeMismatchError,
  SymbolicConstraintTracker,
  SymbolicSolver,
  SymConst,
  SymExpr,
  SymInt,
  SymNode,
  broadcast_shapes_result,
  is_sym_expr,
  parse_symbolic_expr_result,
  poly_from_sym_expr,
  poly_to_symnode,
  substitute_sym_expr,
  sym_expr_simplify,
)
from typing_extensions import override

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

  @override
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

  @override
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

  @override
  def can_handle(self, engine: EngineHost) -> bool:
    """Check whether the target is a visual markup DSL (HTML, TikZ, or LaTeX).

    Args:
        engine: The orchestration engine instance.

    Returns:
        `True` if the target framework is `html`, `tikz`, or `latex_dsl`.
    """
    return engine.target in ["html", "tikz", "latex_dsl"]

  @override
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

  @override
  def can_handle(self, engine: EngineHost) -> bool:
    """Check whether the target is MLIR or StableHLO.

    Args:
        engine: The orchestration engine instance.

    Returns:
        `True` if the target is `mlir` or `stablehlo`.
    """
    return engine.target in ["mlir", "stablehlo"]

  @override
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

  @override
  def can_handle(self, engine: EngineHost) -> bool:
    """Check whether the conversion involves an ISA source/target or sharding.

    Args:
        engine: The orchestration engine instance.

    Returns:
        `True` if the source or target is an ISA or if sharding is enabled.
    """
    from ml_switcheroo.core.compiler.registry import is_isa_source, is_isa_target

    return is_isa_source(engine.source) or is_isa_target(engine.target) or engine.config.enable_sharding

  @override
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

  @override
  def can_handle(self, engine: EngineHost) -> bool:
    """Return `True` unconditionally as the default fallback strategy.

    Args:
        engine: The orchestration engine instance.

    Returns:
        `True` unconditionally.
    """
    _ = engine
    return True

  @override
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


def _coerce_dim_expr(dim: DimensionType) -> Result[ShapeUnificationError, SymExpr]:
  """Convert a `DimensionType` into a closed `SymExpr` AST node or return `Err(ShapeUnificationError)`.

  Args:
      dim: Candidate dimension value (`int`, `SymExpr`, `SymInt`, or symbolic `str`).

  Returns:
      `Ok(SymExpr)` or `Err(ShapeUnificationError)`.
  """
  if isinstance(dim, bool):
    return Err(ShapeUnificationError(lhs="bool", rhs="int", reason="Boolean is not a valid tensor dimension."))
  if isinstance(dim, int):
    return Ok(SymConst(dim))
  if isinstance(dim, SymInt) and is_sym_expr(dim.node):
    return Ok(dim.node)
  if is_sym_expr(dim):
    return Ok(dim)
  parsed = parse_symbolic_expr_result(str(dim).strip())
  if isinstance(parsed, Ok):
    return Ok(parsed.value)
  return Err(ShapeUnificationError(lhs=dim, rhs="SymExpr", reason=str(parsed.error)))


def unify_symbolic_creation_shape(
  raw_dims: Sequence[DimensionType],
  bindings: Mapping[str, int] | None = None,
) -> Result[ShapeUnificationError, tuple[DimensionType, ...]]:
  """Canonicalize and validate symbolic tensor creation dimensions via `SymExpr` and `SymbolicSolver`.

  Args:
      raw_dims: Candidate creation shape dimensions (`zeros`, `ones`, `full`, `randn`, etc.).
      bindings: Optional concrete variable bindings resolved via `SymbolicSolver`.

  Returns:
      `Ok(tuple[DimensionType, ...])` simplified dimensions or `Err(ShapeUnificationError)`.
  """
  tracker = SymbolicConstraintTracker()
  for var_name, val in (bindings or {}).items():
    if isinstance(val, bool) or val <= 0:
      return Err(
        ShapeUnificationError(
          lhs=var_name,
          rhs=val,
          reason=f"Creation binding '{var_name}={val}' must be a positive integer.",
        )
      )
    tracker.add_constraint(var_name, val)
  solved = tracker.solve()

  resolved: list[DimensionType] = []
  for dim in raw_dims:
    expr_res = _coerce_dim_expr(dim)
    if isinstance(expr_res, Err):
      return expr_res
    simplified = sym_expr_simplify(substitute_sym_expr(expr_res.value, solved))
    if isinstance(simplified, SymConst):
      if simplified.value < 0:
        return Err(
          ShapeUnificationError(
            lhs=dim,
            rhs=0,
            reason=f"Tensor creation dimension cannot be negative: {simplified.value}.",
          )
        )
      resolved.append(simplified.value)
    else:
      resolved.append(simplified)
  return Ok(tuple(resolved))


def _compute_input_volume_poly(
  input_shape: Sequence[DimensionType],
  solved: dict[str, int],
  lhs_shape: TensorShape,
  rhs_shape: TensorShape,
) -> Result[ShapeUnificationError, Polynomial]:
  """Multiply symbolic input dimensions into a canonical `Polynomial` volume via `POLYNOMIAL_SEMIRING`.

  Args:
      input_shape: Source tensor shape sequence.
      solved: Concrete symbolic variable bindings.
      lhs_shape: Source `TensorShape` for diagnostic context.
      rhs_shape: Target `TensorShape` for diagnostic context.

  Returns:
      `Ok(Polynomial)` representing total input elements, or `Err(ShapeUnificationError)`.
  """
  in_poly = POLYNOMIAL_SEMIRING.one()
  for dim in input_shape:
    expr_res = _coerce_dim_expr(dim)
    if isinstance(expr_res, Err):
      return expr_res
    sub_expr = sym_expr_simplify(substitute_sym_expr(expr_res.value, solved))
    p = poly_from_sym_expr(sub_expr)
    if p is None:
      return Err(
        ShapeUnificationError(
          lhs=lhs_shape,
          rhs=rhs_shape,
          reason=f"Non-polynomial input dimension '{sub_expr}' in reshape.",
        )
      )
    in_poly = POLYNOMIAL_SEMIRING.mul(in_poly, p)
  return Ok(in_poly)


def _safe_diag_shape(dims: Sequence[DimensionType]) -> TensorShape:
  """Construct a diagnostic ``TensorShape`` sanitizing invalid boolean dimensions to strings.

  Args:
      dims: Candidate dimension sequence.

  Returns:
      Safe ``TensorShape`` instance for error diagnostics.
  """
  return TensorShape(tuple(str(d) if isinstance(d, bool) else d for d in dims))


def _scan_target_reshape_dims(
  target_dims: Sequence[DimensionType],
  solved: dict[str, int],
  lhs_shape: TensorShape,
  rhs_shape: TensorShape,
) -> Result[ShapeUnificationError, tuple[list[int], Polynomial, list[DimensionType]]]:
  """Parse and accumulate non-wildcard target reshape dimensions into a `Polynomial` product.

  Args:
      target_dims: Target reshape dimension sequence.
      solved: Concrete variable bindings map.
      lhs_shape: Source `TensorShape` for diagnostics.
      rhs_shape: Target `TensorShape` for diagnostics.

  Returns:
      `Ok((neg_one_indices, known_poly, simplified_targets))` or `Err(ShapeUnificationError)`.
  """
  neg_one_indices: list[int] = []
  known_poly = POLYNOMIAL_SEMIRING.one()
  simplified_targets: list[DimensionType] = []

  for idx, t_dim in enumerate(target_dims):
    expr_res = _coerce_dim_expr(t_dim)
    if isinstance(expr_res, Err):
      return expr_res
    sub_expr = sym_expr_simplify(substitute_sym_expr(expr_res.value, solved))
    if isinstance(sub_expr, SymConst) and sub_expr.value == -1:
      neg_one_indices.append(idx)
      simplified_targets.append(-1)
      continue
    if isinstance(sub_expr, SymConst) and sub_expr.value <= 0:
      return Err(
        ShapeUnificationError(
          lhs=lhs_shape,
          rhs=rhs_shape,
          reason=f"Invalid non-positive reshape dimension {sub_expr.value}.",
        )
      )
    p = poly_from_sym_expr(sub_expr)
    if p is None:
      return Err(
        ShapeUnificationError(
          lhs=lhs_shape,
          rhs=rhs_shape,
          reason=f"Non-polynomial target dimension '{sub_expr}' in reshape.",
        )
      )
    known_poly = POLYNOMIAL_SEMIRING.mul(known_poly, p)
    simplified_targets.append(sub_expr.value if isinstance(sub_expr, SymConst) else sub_expr)
  return Ok((neg_one_indices, known_poly, simplified_targets))


def unify_symbolic_reshape_dims(
  input_shape: Sequence[DimensionType],
  target_dims: Sequence[DimensionType],
  bindings: Mapping[str, int] | None = None,
) -> Result[ShapeUnificationError, tuple[DimensionType, ...]]:
  """Unify symbolic `reshape` / `view` dimensions (including `-1` inference) via `Polynomial` algebra.

  Uses `POLYNOMIAL_SEMIRING` for total element products, `Polynomial.div_exact` to infer a single
  `-1` dimension symbolically (e.g. `(B, 3, 4)` reshaped to `(B, -1)` -> `(B, 12)` or `(2 * B, 6)`
  reshaped to `(B, -1)` -> `(B, 12)`), and `POLYNOMIAL_RING` difference checking when all target
  dimensions are explicit.

  Args:
      input_shape: Source tensor shape sequence.
      target_dims: Target reshape dimension sequence (at most one `-1` wildcard).
      bindings: Optional concrete variable bindings for `SymbolicSolver`.

  Returns:
      `Ok(tuple[DimensionType, ...])` unified target shape or `Err(ShapeUnificationError)`.
  """
  lhs_shape = _safe_diag_shape(input_shape)
  rhs_shape = _safe_diag_shape(target_dims)
  for raw_d in (*input_shape, *target_dims):
    if isinstance(raw_d, bool):
      return Err(
        ShapeUnificationError(
          lhs=lhs_shape,
          rhs=rhs_shape,
          reason=f"Boolean value {raw_d!r} is not a valid tensor dimension.",
        )
      )
  solved = dict(bindings or {})
  in_poly_res = _compute_input_volume_poly(input_shape, solved, lhs_shape, rhs_shape)
  if isinstance(in_poly_res, Err):
    return in_poly_res
  in_poly = in_poly_res.value

  scanned_res = _scan_target_reshape_dims(target_dims, solved, lhs_shape, rhs_shape)
  if isinstance(scanned_res, Err):
    return scanned_res
  neg_one_indices, known_poly, simplified_targets = scanned_res.value

  if len(neg_one_indices) > 1:
    return Err(
      ShapeUnificationError(
        lhs=lhs_shape,
        rhs=rhs_shape,
        reason="At most one '-1' wildcard dimension is permitted in reshape.",
      )
    )

  if len(neg_one_indices) == 1:
    inferred_poly = in_poly.div_exact(known_poly)
    if inferred_poly is None:
      return Err(
        ShapeUnificationError(
          lhs=lhs_shape,
          rhs=rhs_shape,
          reason=f"Input volume '{in_poly.canonical_str()}' is not divisible by '{known_poly.canonical_str()}'.",
        )
      )
    inferred_node: SymNode = poly_to_symnode(inferred_poly)
    simplified_targets[neg_one_indices[0]] = inferred_node.value if isinstance(inferred_node, SymConst) else inferred_node
    return Ok(tuple(simplified_targets))

  diff = POLYNOMIAL_RING.sub(in_poly, known_poly)
  if not diff.is_zero():
    if (
      in_poly.is_const()
      and known_poly.is_const()
      and not SymbolicSolver.is_consistent(in_poly.get_const(), known_poly.get_const())
    ):
      return Err(
        ShapeUnificationError(
          lhs=lhs_shape,
          rhs=rhs_shape,
          reason=f"Contradictory reshape volumes: '{in_poly.canonical_str()}' vs '{known_poly.canonical_str()}'.",
        )
      )
    lhs_node = poly_to_symnode(in_poly)
    rhs_node = poly_to_symnode(known_poly)
    tracker = SymbolicConstraintTracker()
    try:
      tracker.record_equality(lhs_node, rhs_node)
    except (ShapeMismatchError, TypeError, ValueError) as exc:
      return Err(
        ShapeUnificationError(
          lhs=lhs_shape,
          rhs=rhs_shape,
          reason=str(exc),
        )
      )
    inferred_map = tracker.solve()
    if not inferred_map:
      return Err(
        ShapeUnificationError(
          lhs=lhs_shape,
          rhs=rhs_shape,
          reason=f"Incompatible reshape volumes: '{in_poly.canonical_str()}' vs '{known_poly.canonical_str()}'.",
        )
      )
    return Ok(tuple(tracker.substitute(tuple(simplified_targets))))

  return Ok(tuple(simplified_targets))


def unify_symbolic_broadcast_shapes(
  lhs: Sequence[DimensionType],
  rhs: Sequence[DimensionType],
) -> Result[ShapeUnificationError, tuple[DimensionType, ...]]:
  """Unify two symbolic or concrete shapes under NumPy/Array-API broadcasting rules.

  Args:
      lhs: Left operand shape sequence.
      rhs: Right operand shape sequence.

  Returns:
      `Ok(tuple[DimensionType, ...])` broadcasted shape or `Err(ShapeUnificationError)`.
  """
  res = broadcast_shapes_result(tuple(lhs), tuple(rhs))
  if isinstance(res, Ok):
    return res
  return Err(
    ShapeUnificationError(
      lhs=_safe_diag_shape(lhs),
      rhs=_safe_diag_shape(rhs),
      reason=str(res.error),
    )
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
  "unify_symbolic_broadcast_shapes",
  "unify_symbolic_creation_shape",
  "unify_symbolic_reshape_dims",
]
