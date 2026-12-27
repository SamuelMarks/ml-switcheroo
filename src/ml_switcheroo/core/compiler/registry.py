"""Compiler Registry and Typeclass Factory Witnesses.

Centralizes registration of Frontends (`Source -> ProvenGraph[SchemaValidPhase]`)
and Backends (`LogicalGraph -> Target`) using uniform `FrontendWitness` and
`BackendWitness` factories instead of mixed `FrontendSpec` unions or class-name
string dispatch.
"""

from __future__ import annotations

import dataclasses
import typing

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager

import libcst as cst
from ml_switcheroo_ir import (
  Err,
  Ok,
  ProvenGraph,
  Result,
  SchemaValidPhase,
  Valid,
  prove_schema_valid,
)
from ml_switcheroo_ir.schema.onnx_registry import OpSchema
from ml_switcheroo_ir.validation.schema_validator import Validator

from ml_switcheroo.core.compiler.backend import CompilerBackend
from ml_switcheroo.core.compiler.backends.compiler_bridge import (
  BRIDGED_COMPILER_TARGETS,
  CompilerGraphBackendAdapter,
  build_target_algebra_bundle,
  verify_bridged_backend_bundle,
)
from ml_switcheroo.core.compiler.backends.cpp import CppBackend
from ml_switcheroo.core.compiler.backends.html import HtmlBackend
from ml_switcheroo.core.compiler.backends.ir import IrBackend
from ml_switcheroo.core.compiler.backends.mlir_backend import MlirBackend
from ml_switcheroo.core.compiler.backends.nvidia_sass import NvidiaSassBackend as NvidiaSassBackend
from ml_switcheroo.core.compiler.backends.python import PythonBackend as PythonBackend
from ml_switcheroo.core.compiler.backends.rdna import RdnaBackend
from ml_switcheroo.core.compiler.backends.stablehlo import StableHloBackend
from ml_switcheroo.core.compiler.backends.visual_backends import LatexBackend, TikzBackend
from ml_switcheroo.core.compiler.compiler_typeclasses import BackendAlgebraBundle
from ml_switcheroo.core.compiler.frontends.ir import IrFrontend
from ml_switcheroo.core.compiler.frontends.nvidia_sass import NvidiaSassLifter, NvidiaSassParser
from ml_switcheroo.core.compiler.frontends.python import PythonFrontend
from ml_switcheroo.core.compiler.frontends.rdna import RdnaLifter, RdnaParser
from ml_switcheroo.core.compiler.ir import LogicalGraph
from ml_switcheroo.core.cst.base import CSTNode
from ml_switcheroo.core.escape_hatch import BlockCommentSyntax, DialectCommentSyntax, LineCommentSyntax
from ml_switcheroo.core.mlir.generator import MlirToPythonGenerator
from ml_switcheroo.core.mlir.stablehlo_parser import StableHloParser
from ml_switcheroo.core.tensor_core import OnDeviceTraceTensor
from ml_switcheroo.exceptions import FrontendError as FrontendError
from ml_switcheroo.exceptions import MLSwitcherooError

_IsaStmtT = typing.TypeVar("_IsaStmtT", bound=CSTNode)
_IsaStmtT_co = typing.TypeVar("_IsaStmtT_co", bound=CSTNode, covariant=True)
_IsaStmtT_contra = typing.TypeVar("_IsaStmtT_contra", bound=CSTNode, contravariant=True)


class IsaParsedProgramProtocol(typing.Protocol[_IsaStmtT_co]):
  """Protocol for parsed ISA AST containers exposing `statements`."""

  @property
  def statements(self) -> typing.Sequence[_IsaStmtT_co]:
    """Return parsed ISA statement sequence.

    Returns:
        Sequence of parsed ISA statement nodes.
    """


class _IsaParserInstanceProtocol(typing.Protocol[_IsaStmtT_co]):
  """Protocol for instantiated ISA parsers."""

  def parse(self) -> IsaParsedProgramProtocol[_IsaStmtT_co]:
    """Parse raw assembly text into a program container.

    Returns:
        Parsed program containing `statements`.
    """


class IsaParserClassProtocol(typing.Protocol[_IsaStmtT_co]):
  """Protocol for ISA parser classes paired with an `IsaLifterClassProtocol`."""

  def __call__(self, code: str) -> _IsaParserInstanceProtocol[_IsaStmtT_co]:
    """Instantiate parser with raw assembly source text.

    Args:
        code: Raw ISA assembly text.

    Returns:
        Initialized ISA parser instance.
    """


class _IsaLifterInstanceProtocol(typing.Protocol[_IsaStmtT_contra]):
  """Protocol for instantiated ISA lifters."""

  def lift(self, nodes: typing.Sequence[_IsaStmtT_contra]) -> LogicalGraph:
    """Lift parsed ISA statements into a `LogicalGraph`.

    Args:
        nodes: Sequence of parsed ISA statement nodes.

    Returns:
        Lifted `LogicalGraph`.
    """


class IsaLifterClassProtocol(typing.Protocol[_IsaStmtT_contra]):
  """Protocol for ISA lifter classes paired with an `IsaParserClassProtocol`."""

  def __call__(self) -> _IsaLifterInstanceProtocol[_IsaStmtT_contra]:
    """Instantiate lifter.

    Returns:
        Initialized ISA lifter instance.
    """


class IsaFrontendEntry(typing.Generic[_IsaStmtT]):
  """Typed `(ParserCls, LifterCls)` pair lifting raw ISA assembly into `LogicalGraph`.

  Attributes:
      parser_cls: ISA parser constructor.
      lifter_cls: ISA lifter constructor.
  """

  def __init__(
    self,
    parser_cls: IsaParserClassProtocol[_IsaStmtT],
    lifter_cls: IsaLifterClassProtocol[_IsaStmtT],
  ) -> None:
    """Bind an ISA parser class and lifter class together.

    Args:
        parser_cls: ISA parser constructor.
        lifter_cls: ISA lifter constructor.
    """
    self.parser_cls = parser_cls
    self.lifter_cls = lifter_cls

  def lift_code(self, code: str) -> LogicalGraph:
    """Parse `code` with `parser_cls` and lift statements with `lifter_cls`.

    Args:
        code: Raw ISA source code string.

    Returns:
        Lifted `LogicalGraph` instance.
    """
    return self.lifter_cls().lift(self.parser_cls(code).parse().statements)


class BaseFrontend:
  """Marker base class for all source-to-IR compiler frontends."""


class GraphFrontend(BaseFrontend):
  """Produce `LogicalGraph` from source code via parse/lift chain."""

  def parse_to_graph(self, code: str) -> LogicalGraph:
    """Parse source code into a `LogicalGraph` representation.

    Args:
        code: Source code string to parse.

    Returns:
        Generated `LogicalGraph`.

    Raises:
        NotImplementedError: Must be implemented by concrete frontend subclasses.
    """
    raise NotImplementedError


@dataclasses.dataclass(frozen=True, slots=True)
class FrontendEnv:
  """Immutable environment record passed to `FrontendWitness.lift_to_graph`.

  Attributes:
      source_framework: Source dialect identifier.
      target_framework: Target dialect identifier.
      semantics: Optional `SemanticsManager` instance.
      code_ingestor: Optional callback lifting text-dialect source into a `LogicalGraph`.
  """

  source_framework: str = ""
  target_framework: str = ""
  semantics: SemanticsManager | None = None
  code_ingestor: typing.Callable[[str], LogicalGraph] | None = None


_DEFAULT_FRONTEND_ENV = FrontendEnv()


@typing.runtime_checkable
class FrontendWitness(typing.Protocol):
  """Uniform typeclass witness lifting raw source text into a `ProvenGraph[SchemaValidPhase]`."""

  @property
  def is_mlir_text_frontend(self) -> bool:
    """Return whether this witness lifts MLIR/StableHLO textual syntax.

    Returns:
        `True` when the frontend parses MLIR/StableHLO text.
    """
    ...

  def lift_to_graph(
    self,
    code: str,
    env: FrontendEnv = _DEFAULT_FRONTEND_ENV,
  ) -> Result[FrontendError, ProvenGraph[SchemaValidPhase]]:
    """Parse and schema-validate `code` into a `ProvenGraph[SchemaValidPhase]`.

    Args:
        code: Raw dialect source string.
        env: Immutable `FrontendEnv` context.

    Returns:
        `Ok(ProvenGraph[SchemaValidPhase])` on success, or `Err(FrontendError)` on failure.
    """
    ...


def _build_frontend_validator(graph: LogicalGraph) -> Validator:
  """Build a structural `Validator` accepting lifted frontend op names while checking graph/edge/mesh schemas.

  Args:
      graph: Lifted `LogicalGraph` (including any nested subgraphs).

  Returns:
      Configured `Validator` instance.
  """
  op_schemas: dict[str, OpSchema] = {}
  pending: list[LogicalGraph] = [graph]
  while pending:
    current = pending.pop()
    for node in current.nodes.values():
      if node.op_type not in op_schemas:
        op_schemas[node.op_type] = OpSchema(name=node.op_type, domain=node.domain)
      pending.extend(sub for sub in node.subgraphs.values() if isinstance(sub, LogicalGraph))
  return Validator(registry=op_schemas)


@dataclasses.dataclass(frozen=True, slots=True)
class CallableFrontendWitness:
  """Concrete `FrontendWitness` wrapping a `(str, FrontendEnv) -> LogicalGraph` lifter function.

  Attributes:
      source_key: Registered source dialect identifier.
      lifter: Callable mapping `(code, env)` to a `LogicalGraph`.
      is_mlir_text_frontend: Whether the frontend ingests MLIR/StableHLO text.
  """

  source_key: str
  lifter: typing.Callable[[str, FrontendEnv], LogicalGraph]
  is_mlir_text_frontend: bool = False

  def lift_to_graph(
    self,
    code: str,
    env: FrontendEnv = _DEFAULT_FRONTEND_ENV,
  ) -> Result[FrontendError, ProvenGraph[SchemaValidPhase]]:
    """Lift `code` into `LogicalGraph` and prove `SchemaValidPhase`.

    Args:
        code: Raw source text.
        env: Immutable `FrontendEnv` context.

    Returns:
        `Ok(ProvenGraph[SchemaValidPhase])` or `Err(FrontendError)`.
    """
    try:
      raw_graph = self.lifter(code, env)
    except (
      cst.ParserSyntaxError,
      SyntaxError,
      ValueError,
      TypeError,
      KeyError,
      IndexError,
      RuntimeError,
      MLSwitcherooError,
    ) as exc:
      return Err(FrontendError(f"Frontend '{self.source_key}' failed to lift source: {exc}"))
    proven = prove_schema_valid(raw_graph, validator=_build_frontend_validator(raw_graph))
    if isinstance(proven, Valid):
      return Ok(proven.value)
    return Err(FrontendError(f"Frontend '{self.source_key}' produced invalid graph schema: {proven.errors}"))


def _lift_stablehlo_source(code: str, env: FrontendEnv) -> LogicalGraph:
  """Lift StableHLO source text into a `LogicalGraph`.

  Args:
      code: Raw StableHLO text.
      env: `FrontendEnv` optionally providing an engine `code_ingestor`.

  Returns:
      Lifted `LogicalGraph`.
  """
  if env.code_ingestor is not None:
    return env.code_ingestor(code)
  mlir_mod = StableHloParser(code).parse()
  py_code = MlirToPythonGenerator().generate(mlir_mod).code
  return PythonFrontend(py_code).parse_to_graph()


BackendFactory: typing.TypeAlias = typing.Callable[["SemanticsManager | None"], CompilerBackend]


@dataclasses.dataclass(frozen=True, slots=True)
class BackendWitness:
  """Uniform typeclass factory witness instantiating a `CompilerBackend` and `BackendAlgebraBundle`.

  Attributes:
      backend_cls: Concrete `CompilerBackend` class associated with the witness.
      factory: Pure constructor callable `(semantics) -> CompilerBackend`.
      algebra_bundle: Verified `BackendAlgebraBundle[OnDeviceTraceTensor, str, str]` for the target.
  """

  backend_cls: type[CompilerBackend]
  factory: BackendFactory
  algebra_bundle: BackendAlgebraBundle[OnDeviceTraceTensor, str, str] = dataclasses.field(
    default_factory=lambda: build_target_algebra_bundle("python")
  )

  def create(self, semantics: "SemanticsManager | None" = None) -> CompilerBackend:
    """Instantiate the `CompilerBackend` with optional `semantics`.

    Args:
        semantics: Optional `SemanticsManager` instance.

    Returns:
        Initialized `CompilerBackend`.
    """
    return self.factory(semantics)


_BACKENDS: dict[str, type[CompilerBackend]] = {
  "nvidia_sass": NvidiaSassBackend,
  "rdna": RdnaBackend,
  "cpp": CppBackend,
  "python": PythonBackend,
  "html": HtmlBackend,
  "tikz": TikzBackend,
  "latex_dsl": LatexBackend,
  "mlir": MlirBackend,
  "stablehlo": StableHloBackend,
  "ir": IrBackend,
  "ml_switcheroo_ir": IrBackend,
  **{tgt: CompilerGraphBackendAdapter for tgt in BRIDGED_COMPILER_TARGETS},
}

_SASS_ENTRY = IsaFrontendEntry(NvidiaSassParser, NvidiaSassLifter)
_RDNA_ENTRY = IsaFrontendEntry(RdnaParser, RdnaLifter)

_FRONTENDS: dict[str, FrontendWitness] = {
  "python": CallableFrontendWitness(
    source_key="python",
    lifter=lambda code, _env: PythonFrontend(code).parse_to_graph(),
  ),
  "ir": CallableFrontendWitness(
    source_key="ir",
    lifter=lambda code, _env: IrFrontend(code).parse_to_graph(),
  ),
  "ml_switcheroo_ir": CallableFrontendWitness(
    source_key="ml_switcheroo_ir",
    lifter=lambda code, _env: IrFrontend(code).parse_to_graph(),
  ),
  "nvidia_sass": CallableFrontendWitness(
    source_key="nvidia_sass",
    lifter=lambda code, _env: _SASS_ENTRY.lift_code(code),
  ),
  "rdna": CallableFrontendWitness(
    source_key="rdna",
    lifter=lambda code, _env: _RDNA_ENTRY.lift_code(code),
  ),
  "stablehlo": CallableFrontendWitness(
    source_key="stablehlo",
    lifter=_lift_stablehlo_source,
    is_mlir_text_frontend=True,
  ),
}

_BACKEND_CLASS_WITNESS_BUILDERS: dict[type[CompilerBackend], typing.Callable[[str], BackendWitness]] = {
  PythonBackend: lambda tgt: BackendWitness(
    PythonBackend,
    lambda sem: PythonBackend(framework=tgt, semantics=sem),
    build_target_algebra_bundle(tgt),
  ),
  IrBackend: lambda tgt: BackendWitness(
    IrBackend,
    lambda sem: IrBackend(semantics=sem, format="python" if tgt == "ml_switcheroo_ir" else "json"),
    build_target_algebra_bundle(tgt),
  ),
  CompilerGraphBackendAdapter: lambda tgt: BackendWitness(
    CompilerGraphBackendAdapter,
    lambda sem: CompilerGraphBackendAdapter(semantics=sem, target=tgt),
    build_target_algebra_bundle(tgt),
  ),
}


def resolve_frontend_witness(source: str) -> FrontendWitness | None:
  """Resolve a uniform `FrontendWitness` for `source` if registered.

  Args:
      source: Source dialect identifier.

  Returns:
      `FrontendWitness` if `source` is registered, else `None`.
  """
  return _FRONTENDS.get(source)


def _resolve_backend_witness_for_class(
  backend_cls: type[CompilerBackend],
  target: str,
) -> BackendWitness:
  """Build a `BackendWitness` for `(backend_cls, target)` using witness tables instead of `__name__`.

  Args:
      backend_cls: Concrete `CompilerBackend` subclass.
      target: Target dialect identifier.

  Returns:
      Configured `BackendWitness`.
  """
  builder = _BACKEND_CLASS_WITNESS_BUILDERS.get(backend_cls)
  if builder is not None:
    return builder(target)
  return BackendWitness(backend_cls, lambda sem: backend_cls(sem), build_target_algebra_bundle(target))


def get_backend_witness(target: str) -> BackendWitness | None:
  """Resolve the `BackendWitness` for `target` (defaulting to `PythonBackend` fallback).

  Args:
      target: Target dialect identifier.

  Returns:
      `BackendWitness` instance if available, else `None`.
  """
  cls = get_backend_class(target)
  if cls is None:
    return None
  return _resolve_backend_witness_for_class(cls, target)


def lift_isa_pair(
  pair: tuple[IsaParserClassProtocol[_IsaStmtT], IsaLifterClassProtocol[_IsaStmtT]],
  code: str,
) -> LogicalGraph:
  """Parse and lift ISA source code using a `(ParserCls, LifterCls)` pair.

  Args:
      pair: `(ParserCls, LifterCls)` tuple.
      code: Raw ISA source code string.

  Returns:
      Lifted `LogicalGraph` instance.
  """
  parser_cls, lifter_cls = pair
  return IsaFrontendEntry(parser_cls, lifter_cls).lift_code(code)


def get_backend_class(target: str) -> type[CompilerBackend] | None:
  """Return the backend class for `target` (falling back to `PythonBackend`).

  Args:
      target: Target framework identifier.

  Returns:
      Backend class type or `PythonBackend` fallback, or `None`.
  """
  return _BACKENDS.get(target, _BACKENDS.get("python"))


def instantiate_backend(
  backend_cls: type[CompilerBackend],
  target: str,
  semantics: "SemanticsManager | None" = None,
) -> CompilerBackend:
  """Instantiate `backend_cls` via its `BackendWitness` factory without `__name__` string dispatch.

  Args:
      backend_cls: Resolved `CompilerBackend` subclass to instantiate.
      target: Target framework or dialect identifier.
      semantics: Optional `SemanticsManager` for operator resolution.

  Returns:
      Initialized `CompilerBackend` instance.
  """
  return _resolve_backend_witness_for_class(backend_cls, target).create(semantics)


def is_isa_target(target: str) -> bool:
  """Determine if `target` requires the Graph Compiler pipeline.

  Args:
      target: Target framework identifier.

  Returns:
      `True` if `target` is an ISA or Graph-based format.
  """
  backend_cls = _BACKENDS.get(target)
  return backend_cls is not None and backend_cls not in (PythonBackend, StableHloBackend)


def is_isa_source(source: str) -> bool:
  """Determine if `source` requires Lifting (`ASM/IR -> Graph -> AST`).

  Args:
      source: Source framework identifier.

  Returns:
      `True` if `source` is an ISA or graph source requiring lifting.
  """
  return source in _FRONTENDS and source != "python"


_REGISTERED_DIALECT_COMMENTS: dict[str, DialectCommentSyntax] = {
  "torch": LineCommentSyntax("#"),
  "jax": LineCommentSyntax("#"),
  "flax": LineCommentSyntax("#"),
  "flax_nnx": LineCommentSyntax("#"),
  "numpy": LineCommentSyntax("#"),
  "keras": LineCommentSyntax("#"),
  "tensorflow": LineCommentSyntax("#"),
  "mlx": LineCommentSyntax("#"),
  "paxml": LineCommentSyntax("#"),
  "cpp": LineCommentSyntax("//"),
  "nvidia_sass": LineCommentSyntax("//"),
  "mlir": LineCommentSyntax("//"),
  "stablehlo": LineCommentSyntax("//"),
  "ir": LineCommentSyntax("//"),
  "rdna": LineCommentSyntax(";"),
  "wasm": LineCommentSyntax(";;"),
  "latex_dsl": LineCommentSyntax("%"),
  "tikz": LineCommentSyntax("%"),
  "html": BlockCommentSyntax("<!--", "-->"),
}


def get_registered_dialect_comment_syntax(dialect: str) -> DialectCommentSyntax | None:
  """Look up the registered :data:`DialectCommentSyntax` for a framework or compiler dialect.

  Args:
      dialect: Lowercased dialect or framework identifier.

  Returns:
      Matching ``DialectCommentSyntax`` if registered, otherwise ``None``.
  """
  return _REGISTERED_DIALECT_COMMENTS.get(dialect)


def is_mlir_text_source(source: str) -> bool:
  """Determine whether `source` is registered as an MLIR/StableHLO textual frontend.

  Args:
      source: Source dialect identifier.

  Returns:
      `True` when `source` resolves to a `FrontendWitness` with `is_mlir_text_frontend=True`.
  """
  witness = _FRONTENDS.get(source)
  return witness is not None and witness.is_mlir_text_frontend


__all__ = [
  "BackendFactory",
  "BackendWitness",
  "BaseFrontend",
  "CallableFrontendWitness",
  "FrontendEnv",
  "FrontendError",
  "FrontendWitness",
  "GraphFrontend",
  "IsaFrontendEntry",
  "IsaLifterClassProtocol",
  "IsaParsedProgramProtocol",
  "IsaParserClassProtocol",
  "NvidiaSassBackend",
  "PythonBackend",
  "get_backend_class",
  "get_backend_witness",
  "get_registered_dialect_comment_syntax",
  "instantiate_backend",
  "is_isa_source",
  "is_isa_target",
  "is_mlir_text_source",
  "lift_isa_pair",
  "resolve_frontend_witness",
  "verify_bridged_backend_bundle",
]
