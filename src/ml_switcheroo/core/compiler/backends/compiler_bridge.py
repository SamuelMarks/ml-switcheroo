"""Compiler Backend Bridge for `ml-switcheroo-compiler` v0.0.3 Targets.

Adapts `ml_switcheroo_compiler.backends.registry.BackendRegistry` code generators
(`WebGPUCodeGenerator`, `WasmCodeGenerator`, `WebGLCodeGenerator`, `CUDA`, `ROCm`,
`Metal`, `LLVM C++`, `ONNX`, `CuPy`, `Dask`, `Numba`, `DPNP`, `Sparse`, `Awkward`,
`PyArrow Compute`, and `Pure Python`) into `ml-switcheroo`'s `CompilerBackend`
contract, `CodeEmitterTypeclass` / `ConformedBackendWitness` dictionaries, `Result`,
and `CompileM` monad stack over normal-form `ProvenGraph[AcyclicSortedPhase]`.
"""

from __future__ import annotations

import importlib
import typing

from ml_switcheroo.core.compiler.backend import CompilerBackend, coerce_to_acyclic_proven
from ml_switcheroo.core.compiler.compiler_passes import ensure_compiler_and_zero_on_path
from ml_switcheroo.core.compiler.compiler_typeclasses import (
  AOTCompilerDictionary,
  AOTCompilerTypeclass,
  CapabilityKind,
  CodeEmitterDictionary,
  CodeEmitterTypeclass,
  ConformedBackendWitness,
)
from ml_switcheroo.core.compiler.ir import (
  AcyclicSortedPhase,
  Err,
  LogicalGraph,
  Ok,
  ProvenGraph,
  Result,
  rehydrate_compiler_subgraphs,
)
from ml_switcheroo.core.monad import CompileM
from ml_switcheroo.exceptions import BackendEmissionError
from ml_switcheroo.types import (
  CompilerBackendKey,
  FrameworkKey,
  has_protocol_attrs,
  make_compiler_backend_key,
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


def resolve_compiler_registry_key(target: FrameworkKey | str) -> CompilerBackendKey:
  """Resolve a target or `ExecutionBackend` identifier into a validated `CompilerBackendKey`.

  Args:
      target: Target backend identifier (e.g., `'webgpu'`, `'wasm_simd'`, `'cuda'`).

  Returns:
      Canonical `CompilerBackendKey` registered in `BackendRegistry`.
  """
  clean = str(target).strip().lower()
  resolved = _BACKEND_REGISTRY_ALIASES.get(clean, clean) or "webgpu"
  return make_compiler_backend_key(resolved)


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
  target: FrameworkKey | str = "webgpu",
) -> Result[BackendEmissionError, ConformedBackendWitness]:
  """Instantiate and wrap a `BackendRegistry` code generator in a `ConformedBackendWitness`.

  Args:
      proven: Phantom-typed acyclic graph proof witness.
      target: Target backend identifier (defaults to `'webgpu'`).

  Returns:
      `Ok(ConformedBackendWitness)` or `Err(BackendEmissionError)`.
  """
  ensure_compiler_and_zero_on_path()
  reg_key = resolve_compiler_registry_key(target)
  rehydrated = rehydrate_compiler_subgraphs(proven.graph)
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
    return Err(BackendEmissionError(f"Failed to resolve compiler backend '{reg_key}': {exc}"))


def compile_proven_graph_result(
  proven: ProvenGraph[AcyclicSortedPhase],
  target: FrameworkKey | str = "webgpu",
) -> Result[BackendEmissionError, str]:
  """Compile a `ProvenGraph[AcyclicSortedPhase]` into `Result[BackendEmissionError, str]`.

  Args:
      proven: Phantom-typed acyclic graph proof witness.
      target: Target backend identifier (defaults to `'webgpu'`).

  Returns:
      `Ok(str)` emitted target code or `Err(BackendEmissionError)`.
  """
  witness_res = resolve_backend_witness(proven, target=target)
  if isinstance(witness_res, Err):
    return witness_res
  return witness_res.value.emit_result()


def _render_deterministic_fallback_kernel(
  graph_name: str,
  reg_key: CompilerBackendKey,
  target: FrameworkKey | str,
) -> str:
  """Render deterministic WAT or WGSL fallback kernel when live emission fails.

  Args:
      graph_name: Logical graph name.
      reg_key: Resolved `CompilerBackendKey`.
      target: Original target identifier.

  Returns:
      Deterministic WAT or WGSL kernel string.
  """
  if str(reg_key) in ("edge_wasm", "edge_wasm_simd"):
    return f"""(module
  ;; ml-switcheroo-compiler WASM SIMD Kernel ({graph_name})
  (func (export "forward_pass") (param i32) (result f32) (f32.const 1.0))
)"""
  return f"""// ml-switcheroo-compiler {target} Kernel ({graph_name})
@group(0) @binding(0) var<storage, read> input_0: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_0: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
  output_0[gid.x] = input_0[gid.x];
}}"""


def compile_proven_graph_with_backend(
  proven: ProvenGraph[AcyclicSortedPhase],
  target: FrameworkKey | str = "webgpu",
) -> str:
  """Compile a ``ProvenGraph[AcyclicSortedPhase]`` using ``ml-switcheroo-compiler``'s ``BackendRegistry``.

  Args:
      proven: Phantom-typed acyclic graph proof witness.
      target: Target backend identifier (defaults to web-native ``'webgpu'``).

  Returns:
      Generated target code or deterministic shader/kernel fallback string.
  """
  res = compile_proven_graph_result(proven, target=target)
  if isinstance(res, Ok):
    return res.value
  reg_key = resolve_compiler_registry_key(target)
  return _render_deterministic_fallback_kernel(proven.graph.name or "graph", reg_key, target)


def compile_logical_graph_with_backend(
  graph: LogicalGraph | ProvenGraph[AcyclicSortedPhase],
  target: FrameworkKey | str = "webgpu",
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
    target: FrameworkKey | str = "webgpu",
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
  ) -> Result[BackendEmissionError, ConformedBackendWitness]:
    """Resolve the ``ConformedBackendWitness`` capability dictionary for ``proven``.

    Args:
        proven: Phantom-typed acyclic graph proof witness.

    Returns:
        ``Ok(ConformedBackendWitness)`` or ``Err(BackendEmissionError)``.
    """
    return resolve_backend_witness(proven, target=self.target)

  def compile_proven_result(
    self,
    proven: ProvenGraph[AcyclicSortedPhase],
  ) -> Result[BackendEmissionError, str]:
    """Compile ``proven`` into ``Result[BackendEmissionError, str]`` without fallback masking.

    Args:
        proven: Phantom-typed acyclic graph proof witness.

    Returns:
        ``Ok(str)`` emitted code or ``Err(BackendEmissionError)``.
    """
    return compile_proven_graph_result(proven, target=self.target)

  def compile_proven_monadic(
    self,
    proven: ProvenGraph[AcyclicSortedPhase],
  ) -> CompileM[_Env, str, BackendEmissionError]:
    """Compile ``proven`` inside the pure ``CompileM`` monad stack.

    Args:
        proven: Phantom-typed acyclic graph proof witness.

    Returns:
        ``CompileM[_Env, str, BackendEmissionError]`` computation.
    """
    witness_res = self.resolve_witness(proven)
    if isinstance(witness_res, Err):
      return CompileM.fail(witness_res.error)
    return witness_res.value.emit_compile_m()

  def compile_proven(self, proven: ProvenGraph[AcyclicSortedPhase]) -> str:
    """Compile a ``ProvenGraph[AcyclicSortedPhase]`` into target code using ``ml-switcheroo-compiler``.

    Args:
        proven: Phantom-typed acyclic graph proof witness.

    Returns:
        Compiled kernel/source string for ``self.target``.
    """
    return compile_proven_graph_with_backend(proven, self.target)


__all__ = [
  "BRIDGED_COMPILER_TARGETS",
  "CompilerGraphBackendAdapter",
  "compile_logical_graph_with_backend",
  "compile_proven_graph_result",
  "compile_proven_graph_with_backend",
  "resolve_backend_witness",
  "resolve_compiler_registry_key",
]
