"""Structural Rewriting Pass.

This module consolidates all structural transformation logic, including:
1.  **Class Inheritance Rewriting**: Swapping framework base classes (e.g., ``torch.nn.Module`` -> ``flax.nnx.Module``).
2.  **Function Signature Rewriting**: Injecting or stripping state/context arguments (e.g., ``rngs``, ``ctx``).
3.  **Method Renaming**: Mapping lifecycle methods (e.g., ``forward`` -> ``__call__``).
4.  **Body Injection**: Handling ``super().__init__`` calls and preamble injection.
5.  **Type Annotation Rewriting**: Mapping framework-specific types (e.g., ``torch.Tensor`` -> ``jax.Array``).
"""

import dataclasses
import typing

import libcst as cst
from ml_switcheroo_ir.schema.ghost import SemanticTier
from pydantic import JsonValue
from typing_extensions import override

from ml_switcheroo.core.escape_hatch import EscapeHatch
from ml_switcheroo.core.rewriter.context import RewriterContext
from ml_switcheroo.core.rewriter.interface import RewriterPass
from ml_switcheroo.core.rewriter.passes.structure_helpers import StructuralTransformerHelpersMixin
from ml_switcheroo.core.rewriter.types import SignatureContext
from ml_switcheroo.core.scanners import SimpleNameScanner
from ml_switcheroo.frameworks.base import StructuralTraitsBearing, get_adapter
from ml_switcheroo.semantics.schema import StructuralTraits
from ml_switcheroo.types import PartialProtocol


@typing.runtime_checkable
class _AttributeDepthBearing(typing.Protocol):
  """Protocol for transformers exposing ``_attribute_depth``.

  Attributes:
      _attribute_depth: Current nested attribute depth counter.
  """

  _attribute_depth: int


@typing.runtime_checkable
class _ModuleBaseProtocol(typing.Protocol):
  """Protocol for traits objects exposing `module_base`.

  Attributes:
      module_base: The module base (`str | None`).
  """

  module_base: str | None


class StructuralPass(RewriterPass):
  """Pas responsible for modifying the structural scaffolding of the code.

  It transforms class definitions, function signatures, and type hints
  to match the idioms of the target framework.
  """

  @override
  def transform(self, module: cst.Module, context: RewriterContext) -> cst.Module:
    """Execute the structural transformation.

    Args:
        module: The source CST.
        context: Shared rewriter state.

    Returns:
        The transformed CST.

    """
    transformer = StructuralTransformer(context)
    return module.visit(transformer)


class StructuralTransformer(cst.CSTTransformer, StructuralTransformerHelpersMixin):
  """LibCST Transformer encapsulating all structural logic.

  Maintains internal state for scope depth, annotation context, and
  target framework traits.
  """

  def __init__(self, context: RewriterContext) -> None:
    """Initialize the transformer.

    Args:
        context: The shared rewriter context.

    """
    self.context = context
    self._attribute_depth = 0
    self._cached_target_traits: StructuralTraits | None = None
    self._cached_source_traits: StructuralTraits | None = None
    self._known_module_bases: set[str] | None = None

  @property
  def _in_annotation(self) -> bool:
    """Return whether the active lexical frame is inside a type annotation.

    Returns:
        Boolean `in_annotation` flag from `self.context.lexical_env`.
    """
    return self.context.lexical_env.in_annotation

  @_in_annotation.setter
  def _in_annotation(self, value: bool) -> None:
    """Update `in_annotation` on the active lexical frame.

    Args:
        value: New boolean `in_annotation` value.
    """
    self.context._lexical_env_stack[-1] = dataclasses.replace(self.context.lexical_env, in_annotation=value)

  # --- Properties & Helpers ---

  @property
  def source_traits(self) -> StructuralTraits:
    """Lazily load structural traits for the source framework.

    Returns:
        The structural traits of the source framework configuration, or default traits
        if not specified.
    """
    if self._cached_source_traits:
      return self._cached_source_traits

    from ml_switcheroo.semantics.resolution import query_framework_traits

    fw_traits = query_framework_traits(self.context.semantics, self.context.source_framework)
    self._cached_source_traits = fw_traits.traits if fw_traits.traits is not None else StructuralTraits()
    return self._cached_source_traits

  @property
  def target_traits(self) -> StructuralTraits:
    """Lazily load structural traits for the target framework.

    Returns:
        The structural traits of the target framework configuration, or default traits
        if not specified.
    """
    if self._cached_target_traits:
      return self._cached_target_traits

    config = self.context.semantics.get_framework_config(self.context.target_framework)
    if config and "traits" in config:
      self._cached_target_traits = StructuralTraits.model_validate(config["traits"])
    else:
      self._cached_target_traits = StructuralTraits()
    return self._cached_target_traits

  def _get_target_tiers(self) -> list[str]:
    """Retrieve supported tiers (e.g. ['neural', 'array']) for the target framework.

    Returns:
        A list of semantic tier names supported by the target framework.
    """
    config = self.context.semantics.get_framework_config(self.context.target_framework)
    if config and "tiers" in config and isinstance(config["tiers"], list):
      return [str(t) for t in config["tiers"]]
    return [SemanticTier.ARRAY_API.value, SemanticTier.NEURAL.value, SemanticTier.EXTRAS.value]

  def _get_qualified_name(self, node: cst.BaseExpression) -> str | None:
    """Resolve a CST node to a dotted string using context aliases.

    This maps any shorthand imports or alias paths back to their fully qualified,
    canonical representation as tracked in the context's alias map.

    Args:
        node: The AST expression node representing the name to qualify.

    Returns:
        The fully qualified dotted string representation of the node, or None if the
        node could not be flattened.
    """
    full_str = self._cst_to_string(node)
    if not full_str:
      return None

    parts = full_str.split(".")
    root = parts[0]

    if root in self.context.alias_map:
      canonical_root = self.context.alias_map[root]
      if len(parts) > 1:
        return f"{canonical_root}.{'.'.join(parts[1:])}"
      return canonical_root

    return full_str

  def _cst_to_string(self, node: cst.BaseExpression) -> str | None:
    """Support to flatten Attribute chains into a dot-separated string.

    Args:
        node: The AST expression node (typically Attribute or Name chains) to flatten.

    Returns:
        A dot-separated string representation of the attribute chain, or None if
        the node is of an unsupported type.
    """
    if isinstance(node, cst.Name):
      return node.value
    if isinstance(node, cst.Attribute):
      base = self._cst_to_string(node.value)
      if base:
        return f"{base}.{node.attr.value}"
    return None

  @override
  def _create_dotted_name(self, name_str: str) -> cst.BaseExpression:
    """Construct a CST node sequence from a dotted string.

    Args:
        name_str: A dot-separated string representing the name path.

    Returns:
        A LibCST expression node corresponding to the given dotted path structure.
    """
    parts = name_str.split(".")
    node: cst.Name | cst.Attribute = cst.Name(parts[0])
    for part in parts[1:]:
      node = cst.Attribute(value=node, attr=cst.Name(part))
    return node

  def _is_framework_base(self, name: str) -> bool:
    """Check if a class name corresponds to any known framework Module base.

    This is used to determine if a class inheritance hierarchy matches a framework
    neural network module base (like `torch.nn.Module`).

    Args:
        name: The string name of the class base to verify.

    Returns:
        True if the name matches a registered framework module base, False otherwise.
    """
    if not name:
      return False

    if self._known_module_bases is None:
      self._known_module_bases = {
        "torch.nn.Module",
        "nn.Module",
        "flax.linen.Module",
        "flax.nnx.Module",
        "nnx.Module",
        "mlx.nn.Module",
        "keras.Model",
        "keras.layers.Layer",
        "keras.Layer",
        "tf.Module",
        "tf.keras.Model",
        "tf.keras.layers.Layer",
        "tensorflow.keras.Model",
        "pax_fiddle.Configurable",
        "praxis.base_layer.BaseLayer",
        "html_dsl.Module",
        "dsl.Module",
        "midl.Module",
      }
      for config in self.context.semantics.framework_configs.values():
        traits = config.get("traits")
        if traits:
          base = (
            traits.get("module_base")
            if isinstance(traits, dict)
            else (traits.module_base if isinstance(traits, _ModuleBaseProtocol) else None)
          )
          if isinstance(base, str) and base:
            self._known_module_bases.add(base)

    if name in self._known_module_bases:
      return True
    return any(known.endswith(f".{name}") for known in self._known_module_bases)

  def _get_source_inference_methods(self) -> set[str]:
    """Get inference/forward methods for the source framework.

    Returns:
        A set of method names identified as the main execution/inference hooks in
        the source framework (e.g., {'forward', '__call__', 'call'}).
    """
    from ml_switcheroo.semantics.resolution import query_framework_traits

    fw_traits = query_framework_traits(self.context.semantics, self.context.source_framework)
    if fw_traits.traits is not None and fw_traits.traits.known_inference_methods:
      return fw_traits.traits.known_inference_methods
    return {"forward", "__call__", "call"}

  def _get_type_mapping(self, name: str) -> dict[str, JsonValue] | None:
    """Look up the semantic type definition mapping in the database.

    Args:
        name: The fully qualified name of the source type.

    Returns:
        A dictionary containing the resolved type target variant details, or None
        if no mapping was found.
    """
    builtin_types = {
      "int",
      "float",
      "str",
      "bool",
      "bytes",
      "list",
      "dict",
      "tuple",
      "set",
      "frozenset",
      "complex",
      "None",
      "Any",
      "Optional",
      "Union",
      "Callable",
      "Iterable",
      "Sequence",
    }
    if name in builtin_types:
      return None

    tensor_types = {
      "torch.Tensor",
      "Tensor",
      "jax.Array",
      "Array",
      "jnp.ndarray",
      "jax.numpy.ndarray",
      "mlx.core.array",
      "mx.array",
      "tf.Tensor",
      "tensorflow.Tensor",
      "keras.KerasTensor",
      "np.ndarray",
      "numpy.ndarray",
    }
    if name in tensor_types:
      tgt_adapter = get_adapter(self.context.target_framework)
      adapter_tensor_type = tgt_adapter.structural_traits.tensor_type if tgt_adapter else None
      resolved_tensor_type = self.target_traits.tensor_type or adapter_tensor_type
      if resolved_tensor_type:
        return {"api": resolved_tensor_type}

    if "." in name and self._is_framework_base(name):
      tgt_adapter = get_adapter(self.context.target_framework)
      adapter_base = (
        tgt_adapter.structural_traits.module_base or tgt_adapter.structural_traits.fallback_module_base
        if isinstance(tgt_adapter, StructuralTraitsBearing)
        else None
      )
      resolved_base = self.target_traits.module_base or self.target_traits.fallback_module_base or adapter_base
      if resolved_base:
        return {"api": resolved_base}

    lookup = self.context.semantics.get_definition(name)
    if not lookup:
      return None
    abstract_id, _ = lookup
    return self.context.semantics.resolve_variant(abstract_id, self.context.target_framework)

  # --- Visitor Logic: Module Preamble Injection ---

  @staticmethod
  def _parse_module_preamble_snippet(
    code: str,
  ) -> typing.Sequence[cst.SimpleStatementLine | cst.BaseCompoundStatement]:
    """Parse a module preamble source string into CST statements.

    Args:
        code: Source code snippet to parse as a CST module.

    Returns:
        Parsed module body statements, or an empty tuple if parsing fails.
    """
    try:
      return cst.parse_module(code).body
    except (cst.ParserSyntaxError, ValueError, TypeError):
      return ()

  @override
  def leave_Module(self, original_node: cst.Module, updated_node: cst.Module) -> cst.Module:
    """Inject accumulated module-level preamble statements into the transformed module.

    Flushes and clears the internal preamble buffer to prevent double injection in
    subsequent passes. Prepends any generated imports or shim classes to the beginning
    of the module body.

    Args:
        original_node: The original CST Module node.
        updated_node: The transformed CST Module node.

    Returns:
        The finalized CST Module node with prepended preamble statements.
    """
    if not self.context.module_preamble:
      return updated_node

    new_stmts: list[cst.BaseStatement] = []
    # Deduplication now handled at insertion time in Context, so order is preserved.
    for code in self.context.module_preamble:
      new_stmts.extend(self._parse_module_preamble_snippet(code))

    # Clear buffer to prevent re-injection
    self.context.module_preamble.clear()

    if not new_stmts:
      return updated_node

    # Prepends to body (naive injection).
    # ImportFixer will tidy up imports later in the pipeline.
    return updated_node.with_changes(body=new_stmts + list(updated_node.body))

  # --- Visitor Logic: Types ---

  @override
  def visit_Annotation(self, node: cst.Annotation) -> bool | None:
    """Enter a lexical type annotation context via `push_lexical_env`.

    Args:
        node: The CST Annotation node being entered.

    Returns:
        True to continue visiting children.
    """
    _ = node
    self.context.push_lexical_env(lambda env: dataclasses.replace(env, in_annotation=True))
    return True

  @override
  @override
  def leave_Param(self, original_node: cst.Param, updated_node: cst.Param) -> cst.Param:
    """Strip unmapped framework ``Module`` parameter annotations when targeting stateless math backends.

    Args:
        original_node: Original ``cst.Param`` node.
        updated_node: Transformed ``cst.Param`` node.

    Returns:
        ``cst.Param`` with unmapped framework ``Module`` annotation removed on stateless targets.
    """
    if original_node.annotation is not None:
      ann_name = self._get_qualified_name(original_node.annotation.annotation)
      if ann_name and "." in ann_name and self._is_framework_base(ann_name):
        tgt_adapter = get_adapter(self.context.target_framework)
        adapter_base = (
          tgt_adapter.structural_traits.module_base or tgt_adapter.structural_traits.fallback_module_base
          if isinstance(tgt_adapter, StructuralTraitsBearing)
          else None
        )
        resolved_base = self.target_traits.module_base or self.target_traits.fallback_module_base or adapter_base
        if resolved_base is None:
          return updated_node.with_changes(annotation=None)
    return updated_node

  @override
  def leave_Annotation(self, original_node: cst.Annotation, updated_node: cst.Annotation) -> cst.Annotation:
    """Pop lexical type annotation context symmetrically.

    Args:
        original_node: The original CST Annotation node.
        updated_node: The transformed CST Annotation node.

    Returns:
        The updated CST Annotation node.
    """
    _ = original_node
    self.context.pop_lexical_env()
    return updated_node

  @override
  def visit_Attribute(self, node: cst.Attribute) -> bool | None:
    """Track entry into an Attribute chain.

    Args:
        node: The CST Attribute node being entered.

    Returns:
        True to continue visiting children.
    """
    self._attribute_depth += 1
    return True

  @override
  def leave_Name(self, original_node: cst.Name, updated_node: cst.Name) -> cst.BaseExpression:
    """Rewrite type names if inside a type annotation.

    Checks the current annotation flag and maps known framework types back to their
    target equivalent counterparts.

    Args:
        original_node: The original CST Name node.
        updated_node: The transformed CST Name node.

    Returns:
        The mapped CST expression representing the target type, or the updated node
        if no mapping was applicable.
    """
    if self._in_annotation and int(self._attribute_depth) == 0:
      full_name = self._get_qualified_name(original_node)
      if full_name:
        mapping = self._get_type_mapping(full_name)
        if mapping and "api" in mapping and isinstance(mapping["api"], str):
          return self._create_dotted_name(mapping["api"])
    return updated_node

  @override
  def leave_Attribute(self, original_node: cst.Attribute, updated_node: cst.Attribute) -> cst.BaseExpression:
    """Rewrite dotted type attributes (e.g. torch.Tensor) if inside an annotation.

    This ensures complex type paths are cleanly mapped as whole identifiers
    rather than treating attribute parts in isolation.

    Args:
        original_node: The original CST Attribute node.
        updated_node: The transformed CST Attribute node.

    Returns:
        The mapped CST expression representing the target type, or the updated node
        if no mapping was found.
    """
    this_obj: StructuralTransformer | PartialProtocol = self
    prev_depth = int(this_obj._attribute_depth) if isinstance(this_obj, _AttributeDepthBearing) else 1
    self._attribute_depth = max(0, prev_depth - 1)
    if self._in_annotation and self._attribute_depth == 0:
      full_name = self._get_qualified_name(original_node)
      if full_name:
        mapping = self._get_type_mapping(full_name)
        if mapping and "api" in mapping and isinstance(mapping["api"], str):
          return self._create_dotted_name(mapping["api"])

    # NOTE: When used in mixed inheritance (PivotRewriter), we must ensure
    # the next class in MRO gets called if no change is made, or if we want chain logic.
    return super().leave_Attribute(original_node, updated_node)

  # --- Visitor Logic: Imports ---

  @override
  def visit_Import(self, node: cst.Import) -> bool | None:
    """Capture module imports and aliases into context alias map.

    Args:
        node: The CST Import node being visited.

    Returns:
        False to avoid descending into import aliases.
    """
    for alias in node.names:
      full_name = self._cst_to_string(alias.name) or ""
      if alias.asname and isinstance(alias.asname.name, cst.Name):
        local_name = alias.asname.name.value
        self.context.alias_map[local_name] = full_name
      else:
        root = full_name.split(".")[0]
        self.context.alias_map[root] = root
    return False

  @override
  def visit_ImportFrom(self, node: cst.ImportFrom) -> bool | None:
    """Capture from-import aliases into context alias map.

    Args:
        node: The CST ImportFrom node being visited.

    Returns:
        False to avoid descending into imported names.
    """
    if node.relative or isinstance(node.names, cst.ImportStar) or not node.module:
      return False
    module_name = self._cst_to_string(node.module)
    for alias in node.names:
      imported_name = alias.name.value if isinstance(alias.name, cst.Name) else alias.name.attr.value
      canonical_source = f"{module_name}.{imported_name}"
      local_name = alias.asname.name.value if alias.asname and isinstance(alias.asname.name, cst.Name) else imported_name
      self.context.alias_map[local_name] = canonical_source
    return False

  # --- Visitor Logic: Classes ---

  @override
  def visit_ClassDef(self, node: cst.ClassDef) -> bool | None:
    """Detect `Module` inheritance and push a symmetric `LexicalRewriteEnv` frame.

    Args:
        node: The CST ClassDef node being visited.

    Returns:
        True to continue traversing children.
    """
    self.context.scope_stack.append(set())
    self.context.enter_statement_scope()

    is_module = False
    for base in node.bases:
      name = self._get_qualified_name(base.value)
      if name and self._is_framework_base(name):
        is_module = True
        break

    # Fallback: check raw name if alias resolution didn't catch it
    # e.g. 'nn.Module' without 'nn' being aliased in map
    if not is_module:
      for base in node.bases:
        raw_name = self._cst_to_string(base.value)
        if raw_name and ("." in raw_name or raw_name not in self.context.alias_map) and self._is_framework_base(raw_name):
          is_module = True
          break

    if is_module:
      supported_tiers = self._get_target_tiers()
      if SemanticTier.NEURAL.value not in supported_tiers and "neural" not in supported_tiers:
        self.context.current_stmt_errors.append(
          f"Target framework '{self.context.target_framework}' does not support Neural Network classes."
        )

    self.context.push_lexical_env(
      lambda env: dataclasses.replace(
        env,
        in_module_class=is_module,
        enclosing_class_name=node.name.value,
      )
    )
    return True

  @override
  def leave_ClassDef(
    self, original_node: cst.ClassDef, updated_node: cst.ClassDef
  ) -> cst.BaseStatement | cst.FlattenSentinel[cst.BaseStatement] | cst.RemovalSentinel:
    """Pop class lexical scope and rewrite inheritance bases if the popped frame was a `Module` class.

    Args:
        original_node: The original CST ClassDef node.
        updated_node: The transformed CST ClassDef node.

    Returns:
        The updated class definition node with mapped inheritance bases, or an EscapeHatch
        failure node if any validation errors occurred.
    """
    self.context.scope_stack.pop()
    class_errors, _ = self.context.leave_statement_scope()
    popped_env = self.context.pop_lexical_env()

    if popped_env.in_module_class:
      tgt_adapter = get_adapter(self.context.target_framework)
      adapter_fallback_base = (
        tgt_adapter.structural_traits.fallback_module_base if isinstance(tgt_adapter, StructuralTraitsBearing) else None
      )
      target_base = self.target_traits.module_base or self.target_traits.fallback_module_base or adapter_fallback_base

      new_bases: list[cst.Arg] = []
      for base in updated_node.bases:
        name = self._get_qualified_name(base.value)
        if not name:
          name = self._cst_to_string(base.value)
        if name and self._is_framework_base(name):
          if target_base:
            new_bases.append(cst.Arg(value=self._create_dotted_name(target_base)))
          elif not class_errors:
            new_bases.append(base)
        else:
          new_bases.append(base)

      if new_bases and new_bases[-1].comma != cst.MaybeSentinel.DEFAULT:
        new_bases[-1] = new_bases[-1].with_changes(comma=cst.MaybeSentinel.DEFAULT)

      if new_bases:
        updated_node = updated_node.with_changes(bases=new_bases)
      else:
        updated_node = updated_node.with_changes(
          bases=[],
          lpar=cst.MaybeSentinel.DEFAULT,
          rpar=cst.MaybeSentinel.DEFAULT,
        )

      if class_errors:
        msg = "\n".join(class_errors)
        hint = (
          f"Pure '{self.context.target_framework}' has no stateful Module class hierarchy; "
          "refactor layer attributes into explicit parameter arrays/PyTrees passed to pure functions."
        )
        return EscapeHatch.mark_failure(updated_node, msg, hint=hint)

    return updated_node

  # --- Visitor Logic: Functions ---

  @override
  def visit_FunctionDef(self, node: cst.FunctionDef) -> bool | None:
    """Push local function context onto signature and scope stacks.

    Extracts existing parameter arguments and prepares a `SignatureContext` detailing
    whether the function represents an initializer or a framework module method.

    Args:
        node: The CST FunctionDef node being visited.

    Returns:
        True to traverse function children, or None.
    """
    self.context.scope_stack.append(set())

    existing_args = {
      param.name.value for param in (*node.params.posonly_params, *node.params.params, *node.params.kwonly_params)
    }

    src_init_name = self.source_traits.init_method_name or "__init__"
    is_init = node.name.value in ("__init__", src_init_name)
    sig_ctx = SignatureContext(
      existing_args=existing_args,
      is_init=is_init,
      is_module_method=self.context.in_module_class,
    )
    self.context.signature_stack.append(sig_ctx)
    self.context.push_lexical_env(
      lambda env: dataclasses.replace(
        env,
        in_module_class=False,
        signature_ctx=sig_ctx,
      )
    )
    return True

  def _rename_module_method(
    self,
    updated_node: cst.FunctionDef,
    sig_ctx: SignatureContext,
    traits: StructuralTraits,
  ) -> cst.FunctionDef:
    """Rename forward/inference or ``__init__`` lifecycle methods according to ``traits``.

    Args:
        updated_node: Candidate ``cst.FunctionDef`` node.
        sig_ctx: Active ``SignatureContext`` popped for the method.
        traits: Target framework ``StructuralTraits``.

    Returns:
        Renamed or unchanged ``cst.FunctionDef`` node.
    """
    curr_name = updated_node.name.value
    target_fwd = traits.forward_method
    if target_fwd and curr_name in self._get_source_inference_methods() and curr_name != target_fwd:
      updated_node = updated_node.with_changes(name=cst.Name(target_fwd))
    target_init = traits.init_method_name or "__init__"
    if sig_ctx.is_init and curr_name != target_init:
      updated_node = updated_node.with_changes(name=cst.Name(target_init))
    return updated_node

  @staticmethod
  def _clear_param_annotation(func_node: cst.FunctionDef, param_name: str) -> cst.FunctionDef:
    """Clear any framework-specific type annotation from ``param_name`` while keeping the parameter.

    Args:
        func_node: Function definition node to update.
        param_name: Parameter name whose annotation should be cleared.

    Returns:
        Updated ``cst.FunctionDef`` with ``param_name``'s annotation removed.
    """
    new_params = [p.with_changes(annotation=None) if p.name.value == param_name else p for p in func_node.params.params]
    new_kwonly = [
      p.with_changes(annotation=None) if p.name.value == param_name else p for p in func_node.params.kwonly_params
    ]
    return func_node.with_changes(params=func_node.params.with_changes(params=new_params, kwonly_params=new_kwonly))

  def _reconcile_init_magic_and_super(
    self,
    updated_node: cst.FunctionDef,
    sig_ctx: SignatureContext,
    traits: StructuralTraits,
  ) -> cst.FunctionDef:
    """Queue magic constructor parameters, strip incompatible magic args, and reconcile ``super().__init__``.

    Args:
        updated_node: Candidate ``__init__`` ``cst.FunctionDef`` node.
        sig_ctx: Active ``SignatureContext`` whose ``injected_args`` may be appended.
        traits: Target framework ``StructuralTraits``.

    Returns:
        Updated ``cst.FunctionDef`` node.
    """
    injections = list(traits.inject_magic_args)
    tgt_adapter = get_adapter(self.context.target_framework)
    adapter_fallback_inj = (
      tgt_adapter.structural_traits.fallback_magic_injection if isinstance(tgt_adapter, StructuralTraitsBearing) else None
    )
    adapter_fallback_base = (
      tgt_adapter.structural_traits.fallback_module_base if isinstance(tgt_adapter, StructuralTraitsBearing) else None
    )
    target_base = traits.module_base or traits.fallback_module_base or adapter_fallback_base
    supported_tiers = self._get_target_tiers()
    target_is_stateless = target_base is None and (
      SemanticTier.NEURAL.value not in supported_tiers and "neural" not in supported_tiers
    )
    fallback_inj = traits.fallback_magic_injection or adapter_fallback_inj
    if not injections and fallback_inj:
      injections.append(fallback_inj)

    for arg_name, arg_type in injections:
      if arg_name not in sig_ctx.existing_args and all(n != arg_name for n, _ in sig_ctx.injected_args):
        sig_ctx.injected_args.append((arg_name, arg_type))

    args_to_strip = set(traits.strip_magic_args)
    if traits.auto_strip_magic_args:
      args_to_strip.update(self.context.semantics.known_magic_args)
      args_to_strip -= {a[0] for a in injections}

    for arg_name in args_to_strip:
      if target_is_stateless:
        body_scanner = SimpleNameScanner(arg_name)
        updated_node.body.visit(body_scanner)
        if body_scanner.found:
          updated_node = self._clear_param_annotation(updated_node, arg_name)
          continue
      updated_node = self._strip_argument_from_signature(updated_node, arg_name)
      updated_node = self._strip_docstring_arg(updated_node, arg_name)

    return self._ensure_super_init(updated_node) if traits.requires_super_init else self._strip_super_init(updated_node)

  @override
  def leave_FunctionDef(self, original_node: cst.FunctionDef, updated_node: cst.FunctionDef) -> cst.FunctionDef:
    """Apply signature transformations, renaming, and body injections when leaving functions.

    Args:
        original_node: The original CST FunctionDef node.
        updated_node: The transformed CST FunctionDef node.

    Returns:
        The fully restructured, renamed, and formatted CST FunctionDef node.
    """
    self.context.scope_stack.pop()
    self.context.pop_lexical_env()
    if not self.context.signature_stack:
      return updated_node

    sig_ctx = self.context.signature_stack.pop()
    traits = self.target_traits

    if sig_ctx.is_module_method:
      updated_node = self._rename_module_method(updated_node, sig_ctx, traits)
      if sig_ctx.is_init:
        updated_node = self._reconcile_init_magic_and_super(updated_node, sig_ctx, traits)

    for name, annotation in sig_ctx.injected_args:
      updated_node = self._inject_argument_to_signature(updated_node, name, annotation)
    if sig_ctx.preamble_stmts:
      updated_node = self._apply_preamble(updated_node, sig_ctx.preamble_stmts)
    if sig_ctx.injected_args:
      updated_node = self._update_docstring(updated_node, sig_ctx.injected_args)

    return updated_node

  # --- Helpers: AST Mutation ---
