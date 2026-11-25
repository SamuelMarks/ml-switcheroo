"""Type definitions and immutable lexical reader state for the Rewriter module."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import pydantic

if TYPE_CHECKING:
  from ml_switcheroo.analysis.symbol_table import SymbolTable
  from ml_switcheroo.config import RuntimeConfig
  from ml_switcheroo.core.hooks import HookRegistry
  from ml_switcheroo.core.runtime_models import RuntimeTraceReport
  from ml_switcheroo.semantics.manager import SemanticsManager


class SignatureContext(pydantic.BaseModel):
  """Track the state of the current function scope being visited.

  Used by structural and API passes to maintain context on existing arguments,
  newly injected arguments, preamble statements, and module method status.

  Attributes:
      existing_args: Parameter names already declared on the function signature.
      injected_args: Ordered `(name, annotation)` pairs queued for signature injection.
      preamble_stmts: Source statements queued for injection at the top of the function body.
      is_init: Whether the visited function is `__init__`.
      is_module_method: Whether the visited function is a direct method of a framework `Module`.
  """

  existing_args: set[str] = pydantic.Field(default_factory=set)
  injected_args: list[tuple[str, str | None]] = pydantic.Field(default_factory=list)
  preamble_stmts: list[str] = pydantic.Field(default_factory=list)
  is_init: bool = False
  is_module_method: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class LexicalRewriteEnv:
  """Immutable lexical `Reader` environment scoped per AST subtree via `dataclasses.replace`.

  Attributes:
      config: Active `RuntimeConfig` instance (optional on standalone frames).
      semantics: Active `SemanticsManager` instance (optional on standalone frames).
      symbol_table: Pre-computed `SymbolTable` if available.
      runtime_trace: On-device `RuntimeTraceReport` if available.
      hook_registry: Bound `HookRegistry` if available.
      in_module_class: Whether the current subtree is directly inside a framework `Module` class.
      enclosing_class_name: Name of the innermost enclosing `ClassDef`, or `None`.
      in_annotation: Whether the current subtree is inside a `cst.Annotation` node.
      in_forward_method: Whether the current subtree is inside a forward/inference method.
      has_rng_param: Whether the innermost enclosing function declares an explicit RNG parameter.
      signature_ctx: Active `SignatureContext` for the innermost enclosing function, if any.
  """

  config: RuntimeConfig | None = None
  semantics: SemanticsManager | None = None
  symbol_table: SymbolTable | None = None
  runtime_trace: RuntimeTraceReport | None = None
  hook_registry: HookRegistry | None = None
  in_module_class: bool = False
  enclosing_class_name: str | None = None
  in_annotation: bool = False
  in_forward_method: bool = False
  has_rng_param: bool = False
  signature_ctx: SignatureContext | None = None


__all__ = ["LexicalRewriteEnv", "SignatureContext"]
