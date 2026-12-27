"""Compiler Backend Bridge for `ml-switcheroo-compiler` v0.0.6 Targets & `BackendAlgebraBundle`.

Adapts `ml_switcheroo_compiler.backends.registry.BackendRegistry` code generators
(`WebGPUCodeGenerator`, `WasmCodeGenerator`, `WebGLCodeGenerator`, `CUDA`, `ROCm`,
`Metal`, `LLVM C++`, `ONNX`, `CuPy`, `Dask`, `Numba`, `DPNP`, `Sparse`, `Awkward`,
`PyArrow Compute`, and `Pure Python`) into `ml-switcheroo`'s `CompilerBackend`
contract, `BackendAlgebraBundle`, `ConformedBackendWitness` dictionaries, `Result`,
and `CompileM` monad stack over cumulative `ProvenGraph` phases.
"""

from __future__ import annotations

import importlib
import typing

from ml_switcheroo_compiler.core.errors import BackendEmitFault, CompilerDomainError
from typing_extensions import override

from ml_switcheroo.core.compiler.backend import CompilerBackend, coerce_to_acyclic_proven
from ml_switcheroo.core.compiler.compiler_passes import ensure_compiler_and_zero_on_path
from ml_switcheroo.core.compiler.compiler_typeclasses import (
  AOTCompilerDictionary,
  AOTCompilerTypeclass,
  BackendAlgebraBundle,
  CapabilityKind,
  CodeEmitterDictionary,
  CodeEmitterTypeclass,
  ConformedBackendWitness,
  SpatialLayout,
  verify_backend_algebra_bundle,
)
from ml_switcheroo.core.compiler.ir import (
  AcyclicAndSchemaPhase,
  AcyclicSortedPhase,
  Err,
  FullyVerifiedPhase,
  LogicalGraph,
  NonEmpty,
  Ok,
  ProvenGraph,
  Result,
  SchemaValidationBatchError,
  Valid,
  Validation,
  format_ir_domain_error,
  rehydrate_compiler_subgraphs,
)
from ml_switcheroo.core.compiler.proven_pipeline import validate_graph_schema
from ml_switcheroo.core.escape_hatch import (
  DIALECT_COMMENT_SYNTAX,
  EscapeHatch,
  EscapeHatchNotice,
  LineCommentSyntax,
)
from ml_switcheroo.core.monad import CompileM
from ml_switcheroo.core.tensor_core import (
  ON_DEVICE_CORE_EAGER_DICT,
  ON_DEVICE_EXT_MATH_DICT,
  ON_DEVICE_NN_DICT,
  ON_DEVICE_TENSOR_APPROX_EQ,
  OnDeviceTraceTensor,
)
from ml_switcheroo.errors import (
  CompilerDomainFault,
  IrDomainFault,
  SwitcherooDomainError,
)
from ml_switcheroo.types import (
  CompilerBackendKey,
  FrameworkId,
  has_protocol_attrs,
  parse_compiler_backend_key,
)

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager

_Env = typing.TypeVar("_Env")


@typing.runtime_checkable
class _DeclaredCapabilitiesProtocol(typing.Protocol):
  """Protocol for generator classes or instances exposing `declared_capabilities()`."""

  def declared_capabilities(self) -> frozenset[CapabilityKind]:
    """Return static `CapabilityKind` set declared by the backend generator.

    Returns:
        Frozen set of `CapabilityKind` members.
    """


@typing.runtime_checkable
class _BackendRegistryProtocol(typing.Protocol):
  """Protocol for `ml_switcheroo_compiler.backends.registry.BackendRegistry`."""

  def get(self, key: str) -> typing.Callable[[LogicalGraph], CodeEmitterTypeclass]:
    """Look up a backend code generator constructor by registry key.

    Args:
        key: Canonical backend registry key.

    Returns:
        Code generator constructor accepting a `LogicalGraph`.
    """


@typing.runtime_checkable
class _BackendRegistryModuleProtocol(typing.Protocol):
  """Protocol for the `ml_switcheroo_compiler.backends.registry` module.

  Attributes:
      BackendRegistry: Registry class/singleton mapping keys to code generators.
  """

  BackendRegistry: _BackendRegistryProtocol


@typing.runtime_checkable
class _CompilerErrorsModuleProtocol(typing.Protocol):
  """Protocol for the `ml_switcheroo_compiler.core.errors` module.

  Attributes:
      CompilerError: Base compiler exception class.
  """

  CompilerError: type[BaseException]


def _recoverable_compiler_exceptions() -> tuple[type[BaseException], ...]:
  """Build the tuple of recoverable compiler exceptions without blind `except Exception`.

  Returns:
      Tuple of recoverable exception classes including `CompilerError` when available.
  """
  base: tuple[type[BaseException], ...] = (
    ImportError,
    KeyError,
    ValueError,
    TypeError,
    AttributeError,
    NotImplementedError,
    RuntimeError,
  )
  try:
    err_mod = importlib.import_module("ml_switcheroo_compiler.core.errors")
  except ImportError:
    return base
  if isinstance(err_mod, _CompilerErrorsModuleProtocol):
    return (*base, err_mod.CompilerError)
  return base


_BACKEND_REGISTRY_ALIASES: dict[str, str] = {
  "webgpu": "webgpu",
  "auto": "webgpu",
  "pyodide": "webgpu",
  "wasm": "edge_wasm_simd",
  "wasm_simd": "edge_wasm_simd",
  "webgl": "edge_webgl",
  "onnx": "edge_onnx",
  "edge_stablehlo": "edge_stablehlo",
}

BRIDGED_COMPILER_TARGETS: tuple[str, ...] = (
  "webgpu",
  "wasm",
  "wasm_simd",
  "webgl",
  "cuda",
  "rocm",
  "metal",
  "llvm_cpp",
  "onnx",
  "cupy",
  "dask",
  "numba",
  "dpnp",
  "sparse",
  "sparse_coo",
  "awkward",
  "pyarrow_compute",
  "pure_python",
)


def resolve_compiler_registry_key(target: FrameworkId | str) -> CompilerBackendKey:
  """Resolve a target or `ExecutionBackend` identifier into a validated `CompilerBackendKey`.

  Args:
      target: Target backend identifier (e.g., `'webgpu'`, `'wasm_simd'`, `'cuda'`).

  Returns:
      Canonical `CompilerBackendKey` registered in `BackendRegistry`.
  """
  clean = str(target).strip().lower()
  resolved = _BACKEND_REGISTRY_ALIASES.get(clean, clean) or "webgpu"
  parsed = parse_compiler_backend_key(resolved)
  return parsed.value if isinstance(parsed, Ok) else CompilerBackendKey("webgpu")


def _extract_generator_capabilities(generator: CodeEmitterTypeclass) -> frozenset[CapabilityKind]:
  """Extract declared `CapabilityKind` traits from `generator`, defaulting to `{CapabilityKind.CODE_EMIT}`.

  Args:
      generator: Instantiated backend code generator.

  Returns:
      Declared or default `frozenset[CapabilityKind]`.
  """
  if isinstance(generator, _DeclaredCapabilitiesProtocol) and has_protocol_attrs(
    generator,
    "declared_capabilities",
  ):
    caps = generator.declared_capabilities()
    if caps:
      return caps
  return frozenset({CapabilityKind.CODE_EMIT})


def resolve_backend_witness(
  proven: ProvenGraph[AcyclicSortedPhase],
  target: FrameworkId | str = "webgpu",
) -> Result[SwitcherooDomainError, ConformedBackendWitness]:
  """Instantiate and wrap a `BackendRegistry` code generator in a `ConformedBackendWitness`.

  Args:
      proven: Phantom-typed acyclic graph proof witness.
      target: Target backend identifier (defaults to `'webgpu'`).

  Returns:
      `Ok(ConformedBackendWitness)` or `Err(SwitcherooDomainError)`.
  """
  ensure_compiler_and_zero_on_path()
  reg_key = resolve_compiler_registry_key(target)
  rehydrated = rehydrate_compiler_subgraphs(proven.thaw())
  recoverable = _recoverable_compiler_exceptions()
  try:
    reg_mod = importlib.import_module("ml_switcheroo_compiler.backends.registry")
    if not isinstance(reg_mod, _BackendRegistryModuleProtocol):
      raise ImportError("ml_switcheroo_compiler.backends.registry lacks BackendRegistry")
    gen_cls = reg_mod.BackendRegistry.get(str(reg_key))
    generator = gen_cls(rehydrated)
    code_emitter = CodeEmitterDictionary(generate_fn=lambda: str(generator.generate()))
    aot_dict: AOTCompilerDictionary | None = None
    if isinstance(generator, AOTCompilerTypeclass) and has_protocol_attrs(generator, "compile_aot"):
      aot_dict = AOTCompilerDictionary(compile_aot_fn=generator.compile_aot)
    caps = _extract_generator_capabilities(generator)
    return Ok(
      ConformedBackendWitness(
        backend_key=reg_key,
        capabilities=caps,
        code_emitter=code_emitter,
        aot_compiler=aot_dict,
      )
    )
  except recoverable as exc:
    return Err(
      CompilerDomainFault(
        error=BackendEmitFault(
          backend=str(reg_key),
          node_id=None,
          op_type=None,
          reason=f"Failed to resolve compiler backend '{reg_key}': {exc}",
        )
      )
    )


@typing.overload
def compile_proven_graph_result(
  proven: ProvenGraph[FullyVerifiedPhase],
  target: FrameworkId | str = "webgpu",
  *,
  offline_ir_mode: typing.Literal[False] = False,
) -> Result[SwitcherooDomainError, str]: ...


@typing.overload
def compile_proven_graph_result(
  proven: ProvenGraph[AcyclicAndSchemaPhase],
  target: FrameworkId | str = "webgpu",
  *,
  offline_ir_mode: bool,
) -> Result[SwitcherooDomainError, str]: ...


def compile_proven_graph_result(
  proven: ProvenGraph[AcyclicAndSchemaPhase],
  target: FrameworkId | str = "webgpu",
  *,
  offline_ir_mode: bool = False,
) -> Result[SwitcherooDomainError, str]:
  """Compile a verified `ProvenGraph` into `Result[SwitcherooDomainError, str]`.

  Enforces `ProvenGraph[FullyVerifiedPhase]` by default, or `ProvenGraph[AcyclicAndSchemaPhase]`
  when `offline_ir_mode=True`.

  Args:
      proven: `ProvenGraph[FullyVerifiedPhase]` (or `ProvenGraph[AcyclicAndSchemaPhase]` in offline IR mode).
      target: Target backend identifier (defaults to `'webgpu'`).
      offline_ir_mode: When `True`, permits offline IR compilation at `AcyclicAndSchemaPhase`.

  Returns:
      `Ok(str)` emitted target code or `Err(SwitcherooDomainError)`.
  """
  _ = offline_ir_mode
  witness_res = resolve_backend_witness(proven, target=target)
  if isinstance(witness_res, Err):
    return witness_res
  return witness_res.value.emit_result()


_PYTHON_COMMENT_BRIDGED_TARGETS: frozenset[str] = frozenset(
  {
    "pure_python",
    "cupy",
    "dask",
    "numba",
    "dpnp",
    "sparse",
    "sparse_coo",
    "awkward",
    "pyarrow_compute",
  }
)


def _render_compiler_escape_hatch(
  graph_name: str,
  reg_key: CompilerBackendKey,
  target: FrameworkId | str,
  reason: str,
) -> str:
  """Render an honest dialect-comment `<SWITCHEROO_FAILED_TO_TRANS>` block when compiler emission fails.

  Args:
      graph_name: Logical graph name.
      reg_key: Resolved `CompilerBackendKey`.
      target: Requested target identifier.
      reason: Formatted `CompilerDomainError` or `IrDomainError` diagnostic message.

  Returns:
      Target-dialect comment block marking untranslated compilation failure.
  """
  clean_target = str(target).strip().lower()
  if str(reg_key) in ("edge_wasm", "edge_wasm_simd"):
    syntax = DIALECT_COMMENT_SYNTAX["wat"]
  elif clean_target in _PYTHON_COMMENT_BRIDGED_TARGETS:
    syntax = DIALECT_COMMENT_SYNTAX["python"]
  else:
    syntax = LineCommentSyntax("//")

  clean_reason = " ".join(part.strip() for part in reason.splitlines() if part.strip()) or "Compiler emission failed."
  notice = EscapeHatchNotice(
    source_construct=f"LogicalGraph({graph_name})",
    target_dialect=str(target),
    reason=clean_reason,
    hint=f"Implement or register lowering for all operations in '{graph_name}' on backend '{reg_key}'.",
  )
  return EscapeHatch.render_dialect_block(notice, syntax)


def compile_proven_graph_with_backend(
  proven: ProvenGraph[AcyclicSortedPhase],
  target: FrameworkId | str = "webgpu",
) -> str:
  """Compile a ``ProvenGraph[AcyclicSortedPhase]`` using ``ml-switcheroo-compiler``'s ``BackendRegistry``.

  Args:
      proven: Phantom-typed acyclic graph proof witness.
      target: Target backend identifier (defaults to web-native ``'webgpu'``).

  Returns:
      Generated target code or honest dialect escape-hatch diagnostic block on failure.
  """
  schema_out = validate_graph_schema(proven)
  if isinstance(schema_out, Valid):
    res = compile_proven_graph_result(schema_out.value, target=target, offline_ir_mode=True)
    if isinstance(res, Ok):
      return res.value
    err_reason = str(res.error)
  else:
    err_reason = format_ir_domain_error(SchemaValidationBatchError(diagnostics=schema_out.errors))

  reg_key = resolve_compiler_registry_key(target)
  return _render_compiler_escape_hatch(proven.frozen_graph.name or "graph", reg_key, target, err_reason)


def compile_logical_graph_with_backend(
  graph: LogicalGraph | ProvenGraph[AcyclicSortedPhase],
  target: FrameworkId | str = "webgpu",
) -> str:
  """Compile a ``LogicalGraph`` or ``ProvenGraph[AcyclicSortedPhase]`` using ``BackendRegistry``.

  Args:
      graph: ``LogicalGraph`` or ``ProvenGraph[AcyclicSortedPhase]`` to compile.
      target: Target backend identifier (defaults to web-native ``'webgpu'``).

  Returns:
      Generated target code or shader/kernel string.
  """
  proven = coerce_to_acyclic_proven(graph, allow_cycle_fallback=True)
  return compile_proven_graph_with_backend(proven, target)


class CompilerGraphBackendAdapter(CompilerBackend):
  """``CompilerBackend`` adapter delegating ``ProvenGraph[AcyclicSortedPhase]`` compilation to ``ml-switcheroo-compiler``."""

  def __init__(
    self,
    semantics: "SemanticsManager | None" = None,
    target: FrameworkId | str = "webgpu",
  ) -> None:
    """Initialize the ``CompilerGraphBackendAdapter``.

    Args:
        semantics: Optional ``SemanticsManager`` instance.
        target: Target backend name in ``ml-switcheroo-compiler`` (default: ``'webgpu'``).
    """
    super().__init__(semantics=semantics)
    self.target: str = str(target)

  def resolve_witness(
    self,
    proven: ProvenGraph[AcyclicSortedPhase],
  ) -> Result[SwitcherooDomainError, ConformedBackendWitness]:
    """Resolve the ``ConformedBackendWitness`` capability dictionary for ``proven``.

    Args:
        proven: Phantom-typed acyclic graph proof witness.

    Returns:
        ``Ok(ConformedBackendWitness)`` or ``Err(SwitcherooDomainError)``.
    """
    return resolve_backend_witness(proven, target=self.target)

  @typing.overload
  def compile_proven_result(
    self,
    proven: ProvenGraph[FullyVerifiedPhase],
    *,
    offline_ir_mode: typing.Literal[False] = False,
  ) -> Result[SwitcherooDomainError, str]: ...

  @typing.overload
  def compile_proven_result(
    self,
    proven: ProvenGraph[AcyclicAndSchemaPhase],
    *,
    offline_ir_mode: bool,
  ) -> Result[SwitcherooDomainError, str]: ...

  def compile_proven_result(
    self,
    proven: ProvenGraph[AcyclicAndSchemaPhase],
    *,
    offline_ir_mode: bool = False,
  ) -> Result[SwitcherooDomainError, str]:
    """Compile ``proven`` into ``Result[SwitcherooDomainError, str]`` without fallback masking.

    Args:
        proven: Phantom-typed graph proof witness (`FullyVerifiedPhase`, or `AcyclicAndSchemaPhase` when `offline_ir_mode=True`).
        offline_ir_mode: Whether to allow `AcyclicAndSchemaPhase` offline IR compilation.

    Returns:
        ``Ok(str)`` emitted code or ``Err(SwitcherooDomainError)``.
    """
    return compile_proven_graph_result(proven, target=self.target, offline_ir_mode=offline_ir_mode)

  def compile_proven_monadic(
    self,
    proven: ProvenGraph[FullyVerifiedPhase] | ProvenGraph[AcyclicAndSchemaPhase] | ProvenGraph[AcyclicSortedPhase],
    *,
    offline_ir_mode: bool = False,
  ) -> CompileM[_Env, str, SwitcherooDomainError]:
    """Compile ``proven`` inside the pure ``CompileM`` monad stack.

    Args:
        proven: Phantom-typed graph proof witness.
        offline_ir_mode: Whether to allow `AcyclicAndSchemaPhase` offline IR compilation.

    Returns:
        ``CompileM[_Env, str, SwitcherooDomainError]`` computation.
    """
    _ = offline_ir_mode
    schema_out = validate_graph_schema(proven)
    if not isinstance(schema_out, Valid):
      return CompileM.fail(IrDomainFault(error=SchemaValidationBatchError(diagnostics=schema_out.errors)))
    witness_res = self.resolve_witness(schema_out.value)
    if isinstance(witness_res, Err):
      return CompileM.fail(witness_res.error)
    return witness_res.value.emit_compile_m()

  @override
  def compile_proven(self, proven: ProvenGraph[AcyclicSortedPhase]) -> str:
    """Compile a ``ProvenGraph[AcyclicSortedPhase]`` into target code using ``ml-switcheroo-compiler``.

    Args:
        proven: Phantom-typed acyclic graph proof witness.

    Returns:
        Compiled kernel/source string for ``self.target``.
    """
    return compile_proven_graph_with_backend(proven, self.target)

  @property
  def algebra_bundle(self) -> BackendAlgebraBundle[OnDeviceTraceTensor, str, str]:
    """Return the registered ``BackendAlgebraBundle`` for ``self.target``.

    Returns:
        ``BackendAlgebraBundle[OnDeviceTraceTensor, str, str]`` for ``self.target``.
    """
    return resolve_target_algebra_bundle(self.target)


_NHWC_TARGETS: frozenset[str] = frozenset({"webgl", "edge_webgl", "keras", "tensorflow", "mlx", "flax_nnx", "paxml"})


def build_target_algebra_bundle(
  target: FrameworkId | str,
  *,
  code_emitter: CodeEmitterTypeclass | None = None,
  aot_compiler: AOTCompilerTypeclass | None = None,
) -> BackendAlgebraBundle[OnDeviceTraceTensor, str, str]:
  """Construct a ``BackendAlgebraBundle`` for ``target`` backed by pure-Python ``OnDeviceTraceTensor`` dictionaries.

  Args:
      target: Target backend name or alias.
      code_emitter: Optional bound ``CodeEmitterTypeclass`` witness.
      aot_compiler: Optional bound ``AOTCompilerTypeclass`` witness.

  Returns:
      Configured ``BackendAlgebraBundle[OnDeviceTraceTensor, str, str]``.
  """
  reg_key = resolve_compiler_registry_key(target)
  layout = (
    SpatialLayout.NHWC if (str(target).lower() in _NHWC_TARGETS or str(reg_key) in _NHWC_TARGETS) else SpatialLayout.NCHW
  )
  return BackendAlgebraBundle(
    backend_name=str(reg_key),
    spatial_layout=layout,
    core=ON_DEVICE_CORE_EAGER_DICT,
    math_ext=ON_DEVICE_EXT_MATH_DICT,
    nn=ON_DEVICE_NN_DICT,
    code_emitter=code_emitter,
    aot_compiler=aot_compiler,
  )


REGISTERED_BACKEND_ALGEBRA_BUNDLES: dict[str, BackendAlgebraBundle[OnDeviceTraceTensor, str, str]] = {
  tgt: build_target_algebra_bundle(tgt) for tgt in BRIDGED_COMPILER_TARGETS
}


def resolve_target_algebra_bundle(
  target: FrameworkId | str,
) -> BackendAlgebraBundle[OnDeviceTraceTensor, str, str]:
  """Look up or construct the ``BackendAlgebraBundle`` for ``target``.

  Args:
      target: Target backend identifier.

  Returns:
      ``BackendAlgebraBundle[OnDeviceTraceTensor, str, str]``.
  """
  key = str(target).strip().lower()
  if key in REGISTERED_BACKEND_ALGEBRA_BUNDLES:
    return REGISTERED_BACKEND_ALGEBRA_BUNDLES[key]
  return build_target_algebra_bundle(target)


def verify_bridged_backend_bundle(
  target: FrameworkId | str,
) -> Validation[NonEmpty[CompilerDomainError], BackendAlgebraBundle[OnDeviceTraceTensor, str, str]]:
  """Verify algebraic laws on the ``BackendAlgebraBundle`` registered for ``target``.

  Args:
      target: Target backend identifier.

  Returns:
      ``Valid(bundle)`` when all algebraic laws hold, else ``Invalid(NonEmpty[CompilerDomainError])``.
  """
  bundle = resolve_target_algebra_bundle(target)
  return verify_backend_algebra_bundle(bundle, ON_DEVICE_TENSOR_APPROX_EQ)


__all__ = [
  "BRIDGED_COMPILER_TARGETS",
  "REGISTERED_BACKEND_ALGEBRA_BUNDLES",
  "CompilerGraphBackendAdapter",
  "build_target_algebra_bundle",
  "compile_logical_graph_with_backend",
  "compile_proven_graph_result",
  "compile_proven_graph_with_backend",
  "resolve_backend_witness",
  "resolve_compiler_registry_key",
  "resolve_target_algebra_bundle",
  "verify_bridged_backend_bundle",
]
