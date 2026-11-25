"""Cohesive Static Host Protocols and Capability Witnesses for CST Rewriter Passes.

Splits the monolithic `RewriterHost` contract into focused, orthogonal protocols
(`MappingLookupHost`, `ImportMutationHost`, `HookDispatchHost`, and
`LexicalScopeHost`) alongside an immutable `RewriterCapabilities` witness record
and the abstract `RewriterPass` contract.
"""

from __future__ import annotations

import dataclasses
import typing
from abc import ABC, abstractmethod

import libcst as cst
from pydantic import JsonValue

from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.dsl import FrameworkVariant, OperationDef
from ml_switcheroo.core.hooks import HookContext
from ml_switcheroo.core.rewriter.context import RewriterContext
from ml_switcheroo.enums import RuntimeTensorOrValue
from ml_switcheroo.semantics.manager import SemanticsManager
from ml_switcheroo.semantics.schema import StructuralTraits


@typing.runtime_checkable
class StrategyRewriterProtocol(typing.Protocol):
  """Minimal base protocol required by `execute_strategy`."""

  @property
  def source_framework(self) -> str:
    """Return source framework key.

    Returns:
        Source framework key.
    """
    ...

  @property
  def target_framework(self) -> str:
    """Return target framework key.

    Returns:
        Target framework key.
    """
    ...

  def _report_failure(self, msg: str) -> None:
    """Report a rewrite failure message.

    Args:
        msg: Failure message.
    """
    ...

  def _create_name_node(self, api_str: str) -> cst.BaseExpression:
    """Construct a CST `Name` or `Attribute` node for `api_str`.

    Args:
        api_str: Dotted API path string.

    Returns:
        CST `Name` or `Attribute` expression node.
    """
    ...


@typing.runtime_checkable
class MappingLookupHost(StrategyRewriterProtocol, typing.Protocol):
  """Protocol for CST rewriter hosts resolving qualified API names and semantic mappings."""

  @property
  def semantics(self) -> SemanticsManager:
    """Return the `SemanticsManager` bound to the rewriter context.

    Returns:
        `SemanticsManager` instance.
    """
    ...

  @property
  def config(self) -> RuntimeConfig:
    """Return the `RuntimeConfig` bound to the rewriter context.

    Returns:
        `RuntimeConfig` instance.
    """
    ...

  @property
  def strict_mode(self) -> bool:
    """Return whether strict mode is enabled.

    Returns:
        `True` if strict mode is active.
    """
    ...

  def _get_qualified_name(self, node: cst.BaseExpression) -> str | None:
    """Resolve a CST expression node to its fully qualified name string.

    Args:
        node: CST expression node to resolve.

    Returns:
        Fully qualified name string if resolved, else `None`.
    """
    ...

  def _get_mapping(self, name: str, silent: bool = False) -> dict[str, JsonValue] | None:
    """Retrieve the target framework mapping for a qualified API name.

    Args:
        name: Fully qualified API name.
        silent: Whether to suppress failure reporting on missing mappings.

    Returns:
        Target variant mapping dictionary if found, else `None`.
    """
    ...

  def _report_warning(self, reason: str) -> None:
    """Record a warning message in the current statement warning buffer.

    Args:
        reason: Warning description string.
    """
    ...

  def check_version_constraints(self, min_v: str | None, max_v: str | None) -> str | None:
    """Validate target framework version constraints for an operation mapping.

    Args:
        min_v: Optional minimum version string.
        max_v: Optional maximum version string.

    Returns:
        Warning string if version constraints are violated, else `None`.
    """
    ...


@typing.runtime_checkable
class ImportMutationHost(typing.Protocol):
  """Protocol for CST rewriter hosts injecting target imports and constructing dotted AST nodes."""

  def _handle_variant_imports(self, variant: typing.Mapping[str, RuntimeTensorOrValue]) -> None:
    """Inject required imports specified by a target variant mapping.

    Args:
        variant: Target variant mapping containing `'required_imports'`.
    """
    ...

  def _create_name_node(self, api_str: str) -> cst.BaseExpression:
    """Construct a CST `Name` or `Attribute` chain from a dotted API path.

    Args:
        api_str: Dotted API path string.

    Returns:
        Constructed `cst.Name` or `cst.Attribute` node.
    """
    ...

  def _create_dotted_name(self, name_str: str) -> cst.Name | cst.Attribute:
    """Construct a CST `Name` or `Attribute` chain from a dotted name string.

    Args:
        name_str: Dotted name string.

    Returns:
        Constructed `cst.Name` or `cst.Attribute` node.
    """
    ...

  def _is_module_alias(self, node: cst.CSTNode) -> bool:
    """Check whether a CST node refers to a known module alias.

    Args:
        node: CST node to inspect.

    Returns:
        `True` if `node` is a module alias.
    """
    ...


@typing.runtime_checkable
class HookDispatchHost(typing.Protocol):
  """Protocol for CST rewriter hosts exposing `RewriterContext` and plugin `HookContext`.

  Attributes:
      context: Active `RewriterContext` bound to this rewriter host.
  """

  context: RewriterContext

  @property
  def ctx(self) -> HookContext:
    """Return the `HookContext` bound to the rewriter context.

    Returns:
        `HookContext` instance.
    """
    ...


@typing.runtime_checkable
class LexicalScopeHost(typing.Protocol):
  """Protocol for CST rewriter hosts tracking structural traits and stateful lexical bindings."""

  @property
  def source_traits(self) -> StructuralTraits:
    """Return structural traits for the source framework.

    Returns:
        Source `StructuralTraits` instance.
    """
    ...

  @property
  def target_traits(self) -> StructuralTraits:
    """Return structural traits for the target framework.

    Returns:
        Target `StructuralTraits` instance.
    """
    ...

  def _get_target_traits(self) -> StructuralTraits:
    """Return structural traits for the target framework.

    Returns:
        Target `StructuralTraits` instance.
    """
    ...

  def _get_source_lifecycle_lists(self) -> tuple[set[str], set[str]]:
    """Return lifecycle strip and warning method sets for the source framework.

    Returns:
        Tuple of `(strip_methods_set, warn_methods_set)`.
    """
    ...

  def _mark_stateful(self, var_name: str) -> None:
    """Mark a variable name as stateful in the current scope.

    Args:
        var_name: Variable identifier to mark as stateful.
    """
    ...

  def _is_stateful(self, var_name: str) -> bool:
    """Check whether a variable name is marked stateful in any active scope.

    Args:
        var_name: Variable identifier to check.

    Returns:
        `True` if `var_name` is stateful.
    """
    ...


@typing.runtime_checkable
class RewriterHost(
  MappingLookupHost,
  ImportMutationHost,
  HookDispatchHost,
  LexicalScopeHost,
  typing.Protocol,
):
  """Composite static protocol satisfied by full CST rewriters such as `ApiTransformer`."""


@typing.runtime_checkable
class _HookContextBearingProtocol(typing.Protocol):
  """Structural protocol matching context containers exposing `.hook_context`.

  Attributes:
      hook_context: Bound `HookContext` instance.
  """

  hook_context: HookContext


@typing.runtime_checkable
class _ContextHolderProtocol(typing.Protocol):
  """Structural protocol matching minimal strategy hosts exposing `.context`.

  Attributes:
      context: Rewriter context or minimal hook-bearing context stub.
  """

  context: _HookContextBearingProtocol | RewriterContext


@typing.runtime_checkable
class _PartialStrategyHostProtocol(typing.Protocol):
  """Structural protocol matching minimal test stubs exposing optional semantics/strictness."""

  @property
  def semantics(self) -> SemanticsManager:
    """Return bound `SemanticsManager`.

    Returns:
        `SemanticsManager` instance.
    """
    ...

  @property
  def strict_mode(self) -> bool:
    """Return `strict_mode` flag.

    Returns:
        Boolean flag.
    """
    ...


@typing.runtime_checkable
class _ModuleAliasPredicateHost(typing.Protocol):
  """Structural protocol matching hosts exposing `_is_module_alias`."""

  def _is_module_alias(self, node: cst.BaseExpression) -> bool:
    """Return whether `node` references a module alias.

    Args:
        node: Candidate CST expression.

    Returns:
        `True` if `node` is a module alias.
    """
    ...


@typing.runtime_checkable
class TypedMappingLookupHost(typing.Protocol):
  """Protocol for CST rewriters resolving canonical ``(abstract_id, OperationDef, FrameworkVariant)`` tuples."""

  def _resolve_typed_mapping(
    self,
    name: str,
    silent: bool = False,
  ) -> tuple[str, OperationDef, FrameworkVariant] | None:
    """Resolve ``name`` into ``(abstract_id, op_def, target_variant)`` without untyped dict round-tripping.

    Args:
        name: Fully qualified source API name.
        silent: Whether to suppress failure diagnostics on missing mappings.

    Returns:
        Tuple of ``(abstract_id, OperationDef, FrameworkVariant)`` or ``None``.
    """
    ...


@typing.runtime_checkable
class TypedImportMutationHost(typing.Protocol):
  """Protocol for CST rewriters injecting ``ImportReq`` preambles directly from ``FrameworkVariant``."""

  def _inject_typed_variant_imports(self, variant: FrameworkVariant) -> None:
    """Inject required imports directly from a validated ``FrameworkVariant``.

    Args:
        variant: Validated ``FrameworkVariant`` model.
    """
    ...


@dataclasses.dataclass(frozen=True, slots=True)
class RewriterCapabilities:
  """Immutable witness bundle of optional host capabilities resolved for call strategies.

  Attributes:
      hook_context: Active `HookContext` if bound on the rewriter, else `None`.
      semantics: Active `SemanticsManager` if bound on the rewriter, else `None`.
      strict_mode: Whether strict argument validation guards are enabled.
      import_injector: Optional callback injecting variant imports from a raw mapping.
      is_module_alias: Total predicate testing whether a CST expression is a module alias.
      typed_import_injector: Optional callback injecting variant imports directly from `FrameworkVariant`.
  """

  hook_context: HookContext | None
  semantics: SemanticsManager | None
  strict_mode: bool
  import_injector: typing.Callable[[typing.Mapping[str, RuntimeTensorOrValue]], None] | None
  is_module_alias: typing.Callable[[cst.BaseExpression], bool]
  typed_import_injector: typing.Callable[[FrameworkVariant], None] | None = None


def resolve_rewriter_capabilities(
  rewriter: RewriterHost | StrategyRewriterProtocol,
) -> RewriterCapabilities:
  """Derive a frozen `RewriterCapabilities` witness dictionary for `rewriter`.

  Args:
      rewriter: Active full `RewriterHost` or minimal `StrategyRewriterProtocol` stub.

  Returns:
      Frozen `RewriterCapabilities` instance.
  """
  hook_ctx: HookContext | None = None
  if isinstance(rewriter, HookDispatchHost):
    hook_ctx = rewriter.ctx
  elif isinstance(rewriter, _ContextHolderProtocol) and isinstance(rewriter.context, _HookContextBearingProtocol):
    hook_ctx = rewriter.context.hook_context

  sem: SemanticsManager | None = None
  strict = False
  if isinstance(rewriter, (MappingLookupHost, _PartialStrategyHostProtocol)):
    sem = rewriter.semantics
    strict = bool(rewriter.strict_mode)

  imp_fn: typing.Callable[[typing.Mapping[str, RuntimeTensorOrValue]], None] | None = (
    rewriter._handle_variant_imports if isinstance(rewriter, ImportMutationHost) else None
  )
  typed_imp_fn: typing.Callable[[FrameworkVariant], None] | None = (
    rewriter._inject_typed_variant_imports if isinstance(rewriter, TypedImportMutationHost) else None
  )
  alias_fn: typing.Callable[[cst.BaseExpression], bool] = (
    rewriter._is_module_alias
    if isinstance(rewriter, (ImportMutationHost, _ModuleAliasPredicateHost))
    else (lambda _n: False)
  )
  return RewriterCapabilities(
    hook_context=hook_ctx,
    semantics=sem,
    strict_mode=strict,
    import_injector=imp_fn,
    is_module_alias=alias_fn,
    typed_import_injector=typed_imp_fn,
  )


class RewriterPass(ABC):
  """Abstract contract for a transformation pass in the rewriting pipeline."""

  @abstractmethod
  def transform(self, module: cst.Module, context: RewriterContext) -> cst.Module:
    """Execute the transformation logic on `module`.

    Args:
        module: Input LibCST `Module`.
        context: Shared `RewriterContext` holding configuration and state.

    Returns:
        Transformed LibCST `Module`.
    """


__all__ = [
  "HookDispatchHost",
  "ImportMutationHost",
  "LexicalScopeHost",
  "MappingLookupHost",
  "RewriterCapabilities",
  "RewriterHost",
  "RewriterPass",
  "StrategyRewriterProtocol",
  "TypedImportMutationHost",
  "TypedMappingLookupHost",
  "resolve_rewriter_capabilities",
]
