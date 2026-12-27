"""LibCST Visitors for structural parsing of ML frameworks.

This module provides visitors to extract relevant state and execution logic
from PyTorch, Keras, JAX, and MLX code using LibCST.
"""

import dataclasses
from collections.abc import Callable, Mapping

import libcst as cst
from typing_extensions import override

from ml_switcheroo.core.monad import CompileM, kleisli_pipeline
from ml_switcheroo.errors import CstSyntaxFault, DialectCapabilityFault, SwitcherooDomainError


class PyTorchVisitor(cst.CSTVisitor):
  """Visitor to extract state and logic from PyTorch models.

  Extracts:
      - state_allocations: Variables initialized with nn.Parameter or register_buffer.
      - forward_nodes: AST nodes within the forward method.
  """

  def __init__(self) -> None:
    """Initialize the PyTorchVisitor."""
    super().__init__()
    self.in_init: bool = False
    self.in_forward: bool = False
    self.state_allocations: dict[str, cst.CSTNode] = {}
    self.forward_nodes: list[cst.CSTNode] = []

  @override
  def visit_FunctionDef(self, node: cst.FunctionDef) -> bool | None:
    """Track whether we are in __init__ or forward methods.

    Args:
        node: The function definition node.

    Returns:
        None to continue traversal.
    """
    if node.name.value == "__init__":
      self.in_init = True
    elif node.name.value == "forward":
      self.in_forward = True
    return None

  @override
  def leave_FunctionDef(self, original_node: cst.FunctionDef) -> None:
    """Exit the tracking of __init__ or forward methods.

    Args:
        original_node: The function definition node that was visited.
    """
    if original_node.name.value == "__init__":
      self.in_init = False
    elif original_node.name.value == "forward":
      self.in_forward = False

  @staticmethod
  def _call_leaf_name(func: cst.BaseExpression) -> str | None:
    """Return the bare callable identifier from a ``cst.Name`` or ``cst.Attribute`` node.

    Args:
        func: Call target expression node.

    Returns:
        Leaf identifier string if ``func`` is a ``Name`` or ``Attribute``, otherwise ``None``.
    """
    if isinstance(func, cst.Attribute):
      return func.attr.value
    if isinstance(func, cst.Name):
      return func.value
    return None

  @override
  def visit_Assign(self, node: cst.Assign) -> bool | None:
    """Extract state allocations in __init__.

    Args:
        node: The assignment node.

    Returns:
        None to continue traversal.
    """
    if not (self.in_init and isinstance(node.value, cst.Call)):
      return None

    call_node = node.value
    leaf = self._call_leaf_name(call_node.func)
    if leaf == "Parameter":
      for target in node.targets:
        target_node = target.target
        if (
          isinstance(target_node, cst.Attribute)
          and isinstance(target_node.value, cst.Name)
          and target_node.value.value == "self"
        ):
          self.state_allocations[target_node.attr.value] = call_node
    elif leaf == "register_buffer" and len(call_node.args) >= 2:
      arg_name_node = call_node.args[0].value
      if isinstance(arg_name_node, cst.SimpleString):
        self.state_allocations[arg_name_node.value.strip("\"'")] = call_node.args[1].value
    return None

  @override
  def visit_SimpleStatementLine(self, node: cst.SimpleStatementLine) -> bool | None:
    """Capture forward execution graph nodes (statements) or register_buffer calls.

    Args:
        node: The statement node.

    Returns:
        None to continue traversal.
    """
    if self.in_forward:
      self.forward_nodes.append(node)
    elif self.in_init:
      for stmt in node.body:
        if isinstance(stmt, cst.Expr) and isinstance(stmt.value, cst.Call):
          call_node = stmt.value
          func = call_node.func
          is_register_buffer = False
          if (
            isinstance(func, cst.Attribute)
            and func.attr.value == "register_buffer"
            and isinstance(func.value, cst.Name)
            and func.value.value == "self"
          ):
            is_register_buffer = True
          if is_register_buffer and len(call_node.args) >= 1:
            arg_name_node = call_node.args[0].value
            if isinstance(arg_name_node, cst.SimpleString):
              # strip quotes
              name = arg_name_node.value.strip("\"'")
              if len(call_node.args) >= 2:
                self.state_allocations[name] = call_node.args[1].value
    return None


class KerasVisitor(cst.CSTVisitor):
  """Visitor to extract state and logic from Keras models.

  Extracts:
      - state_allocations: Variables initialized in build() or __init__.
      - call_nodes: AST nodes within the call() method.
  """

  def __init__(self) -> None:
    """Initialize the KerasVisitor."""
    super().__init__()
    self.in_init_or_build: bool = False
    self.in_call: bool = False
    self.state_allocations: dict[str, cst.CSTNode] = {}
    self.call_nodes: list[cst.CSTNode] = []

  @override
  def visit_FunctionDef(self, node: cst.FunctionDef) -> bool | None:
    """Track whether we are in __init__, build, or call methods.

    Args:
        node: The function definition node.

    Returns:
        None to continue traversal.
    """
    if node.name.value in ("__init__", "build"):
      self.in_init_or_build = True
    elif node.name.value == "call":
      self.in_call = True
    return None

  @override
  def leave_FunctionDef(self, original_node: cst.FunctionDef) -> None:
    """Exit the tracking of methods.

    Args:
        original_node: The function definition node.
    """
    if original_node.name.value in ("__init__", "build"):
      self.in_init_or_build = False
    elif original_node.name.value == "call":
      self.in_call = False

  @override
  def visit_Assign(self, node: cst.Assign) -> bool | None:
    """Extract state allocations in __init__ or build.

    Args:
        node: The assignment node.

    Returns:
        None to continue traversal.
    """
    if self.in_init_or_build:
      for target in node.targets:
        target_node = target.target
        if (
          isinstance(target_node, cst.Attribute)
          and isinstance(target_node.value, cst.Name)
          and target_node.value.value == "self"
        ):
          self.state_allocations[target_node.attr.value] = node.value
    return None

  @override
  def visit_SimpleStatementLine(self, node: cst.SimpleStatementLine) -> bool | None:
    """Capture call execution graph nodes.

    Args:
        node: The statement node.

    Returns:
        None to continue traversal.
    """
    if self.in_call:
      self.call_nodes.append(node)
    return None


class JAXVisitor(cst.CSTVisitor):
  """Visitor to extract logic from JAX code.

  Extracts:
      - jit_nodes: Functions wrapped in jax.jit.
      - vmap_nodes: Functions wrapped in jax.vmap.
  """

  def __init__(self) -> None:
    """Initialize the JAXVisitor."""
    super().__init__()
    self.jit_nodes: list[cst.FunctionDef] = []
    self.vmap_nodes: list[cst.FunctionDef] = []

  @override
  def visit_FunctionDef(self, node: cst.FunctionDef) -> bool | None:
    """Check for jit and vmap decorators.

    Args:
        node: The function definition node.

    Returns:
        None to continue traversal.
    """
    for decorator in node.decorators:
      dec_node = decorator.decorator
      if isinstance(dec_node, cst.Attribute) and dec_node.attr.value == "jit":
        self.jit_nodes.append(node)
      elif isinstance(dec_node, cst.Call):
        func = dec_node.func
        if (isinstance(func, cst.Attribute) and func.attr.value == "jit") or (
          isinstance(func, cst.Name) and func.value == "jit"
        ):
          self.jit_nodes.append(node)
        elif (isinstance(func, cst.Attribute) and func.attr.value == "vmap") or (
          isinstance(func, cst.Name) and func.value == "vmap"
        ):
          self.vmap_nodes.append(node)
      elif isinstance(dec_node, cst.Name) and dec_node.value == "jit":
        self.jit_nodes.append(node)
      elif (isinstance(dec_node, cst.Name) and dec_node.value == "vmap") or (
        isinstance(dec_node, cst.Attribute) and dec_node.attr.value == "vmap"
      ):
        self.vmap_nodes.append(node)
    return None


class MLXVisitor(cst.CSTVisitor):
  """Visitor to extract logic from MLX code."""

  def __init__(self) -> None:
    """Initialize the MLXVisitor."""
    super().__init__()
    self.state_allocations: dict[str, cst.CSTNode] = {}

  @override
  def visit_Assign(self, node: cst.Assign) -> bool | None:
    """Extract generic state allocations for MLX.

    Args:
        node: The assignment node.

    Returns:
        None to continue traversal.
    """
    for target in node.targets:
      target_node = target.target
      if (
        isinstance(target_node, cst.Attribute)
        and isinstance(target_node.value, cst.Name)
        and target_node.value.value == "self"
      ):
        self.state_allocations[target_node.attr.value] = node.value
    return None


class ASTNormalizer(cst.CSTTransformer):
  """Normalize identifier aliases across a LibCST module according to an optional ``alias_map``.

  Attributes:
      alias_map: Mapping of local alias identifiers to canonical identifiers.
  """

  def __init__(self, alias_map: Mapping[str, str] | None = None) -> None:
    """Initialize ``ASTNormalizer`` with an optional identifier ``alias_map``.

    Args:
        alias_map: Optional mapping rewriting matching ``cst.Name`` identifiers.
    """
    super().__init__()
    self.alias_map: dict[str, str] = dict(alias_map) if alias_map is not None else {}

  @override
  def leave_Name(self, original_node: cst.Name, updated_node: cst.Name) -> cst.Name:
    """Rewrite ``updated_node`` when its identifier is mapped in ``self.alias_map``.

    Args:
        original_node: The original name node.
        updated_node: The updated name node.

    Returns:
        Rewritten ``cst.Name`` if mapped in ``self.alias_map``, otherwise ``updated_node``.
    """
    _ = original_node
    replacement = self.alias_map.get(updated_node.value)
    if replacement is not None and replacement != updated_node.value:
      return updated_node.with_changes(value=replacement)
    return updated_node


@dataclasses.dataclass(frozen=True, slots=True)
class VisitorExtractionSummary:
  """Immutable structural extraction summary produced by ``extract_framework_ast_monadic``.

  Attributes:
      framework: Dialect key inspected (``'torch'``, ``'keras'``, ``'jax'``, or ``'mlx'``).
      state_keys: Sorted tuple of state allocation attribute names discovered.
      forward_node_count: Count of forward/call execution AST statements extracted.
  """

  framework: str
  state_keys: tuple[str, ...]
  forward_node_count: int


def _extract_pytorch_summary(mod: cst.Module, dialect_name: str) -> VisitorExtractionSummary:
  """Run ``PyTorchVisitor`` over ``mod`` and return ``VisitorExtractionSummary``.

  Args:
      mod: Normalized ``cst.Module``.
      dialect_name: Canonical dialect identifier.

  Returns:
      ``VisitorExtractionSummary`` for PyTorch AST inspection.
  """
  visitor = PyTorchVisitor()
  mod.visit(visitor)
  return VisitorExtractionSummary(
    framework=dialect_name,
    state_keys=tuple(sorted(visitor.state_allocations.keys())),
    forward_node_count=len(visitor.forward_nodes),
  )


def _extract_keras_summary(mod: cst.Module, dialect_name: str) -> VisitorExtractionSummary:
  """Run ``KerasVisitor`` over ``mod`` and return ``VisitorExtractionSummary``.

  Args:
      mod: Normalized ``cst.Module``.
      dialect_name: Canonical dialect identifier.

  Returns:
      ``VisitorExtractionSummary`` for Keras AST inspection.
  """
  visitor = KerasVisitor()
  mod.visit(visitor)
  return VisitorExtractionSummary(
    framework=dialect_name,
    state_keys=tuple(sorted(visitor.state_allocations.keys())),
    forward_node_count=len(visitor.call_nodes),
  )


def _extract_jax_summary(mod: cst.Module, dialect_name: str) -> VisitorExtractionSummary:
  """Run ``JAXVisitor`` over ``mod`` and return ``VisitorExtractionSummary``.

  Args:
      mod: Normalized ``cst.Module``.
      dialect_name: Canonical dialect identifier.

  Returns:
      ``VisitorExtractionSummary`` for JAX AST inspection.
  """
  visitor = JAXVisitor()
  mod.visit(visitor)
  return VisitorExtractionSummary(
    framework=dialect_name,
    state_keys=(),
    forward_node_count=len(visitor.jit_nodes) + len(visitor.vmap_nodes),
  )


def _extract_mlx_summary(mod: cst.Module, dialect_name: str) -> VisitorExtractionSummary:
  """Run ``MLXVisitor`` over ``mod`` and return ``VisitorExtractionSummary``.

  Args:
      mod: Normalized ``cst.Module``.
      dialect_name: Canonical dialect identifier.

  Returns:
      ``VisitorExtractionSummary`` for MLX AST inspection.
  """
  visitor = MLXVisitor()
  mod.visit(visitor)
  return VisitorExtractionSummary(
    framework=dialect_name,
    state_keys=tuple(sorted(visitor.state_allocations.keys())),
    forward_node_count=0,
  )


_VISITOR_EXTRACTOR_TABLE: Mapping[str, Callable[[cst.Module, str], VisitorExtractionSummary]] = {
  "torch": _extract_pytorch_summary,
  "keras": _extract_keras_summary,
  "jax": _extract_jax_summary,
  "mlx": _extract_mlx_summary,
}


def extract_framework_ast_monadic(
  code: str,
  framework: str = "torch",
) -> CompileM[None, VisitorExtractionSummary, SwitcherooDomainError]:
  """Parse, normalize, and structurally inspect ``code`` via ``CompileM`` and ``kleisli_pipeline``.

  Args:
      code: Python source code string to inspect.
      framework: Dialect key (``'torch'``, ``'keras'``, ``'jax'``, or ``'mlx'``).

  Returns:
      ``CompileM[None, VisitorExtractionSummary, SwitcherooDomainError]`` computation.
  """

  def _parse(src: str) -> CompileM[None, cst.Module, SwitcherooDomainError]:
    """Parse ``src`` into a LibCST ``Module``.

    Args:
        src: Raw Python code.

    Returns:
        ``CompileM`` yielding ``cst.Module`` or ``CstSyntaxFault``.
    """
    try:
      return CompileM.pure(cst.parse_module(src))
    except cst.ParserSyntaxError as exc:
      return CompileM.fail(CstSyntaxFault(source_path=None, line=exc.raw_line, column=exc.raw_column, detail=str(exc)))

  def _normalize(mod: cst.Module) -> CompileM[None, cst.Module, SwitcherooDomainError]:
    """Normalize ``mod`` with ``ASTNormalizer``.

    Args:
        mod: Parsed ``cst.Module``.

    Returns:
        ``CompileM`` yielding normalized ``cst.Module``.
    """
    return CompileM.pure(mod.visit(ASTNormalizer()))

  ast_pipeline = kleisli_pipeline([_normalize])

  def _inspect(mod: cst.Module) -> CompileM[None, VisitorExtractionSummary, SwitcherooDomainError]:
    """Dispatch the dialect-specific ``CSTVisitor`` over ``mod``.

    Args:
        mod: Normalized ``cst.Module``.

    Returns:
        ``CompileM`` yielding ``VisitorExtractionSummary`` or ``DialectCapabilityFault``.
    """
    dialect_name = framework.strip().lower()
    extractor = _VISITOR_EXTRACTOR_TABLE.get(dialect_name)
    if extractor is not None:
      return CompileM.pure(extractor(mod, dialect_name))
    return CompileM.fail(
      DialectCapabilityFault(
        framework=framework,
        required_capability="CSTVisitor",
        detail=f"Unsupported ingestion visitor dialect '{framework}'.",
      )
    )

  return _parse(code).and_then(ast_pipeline).and_then(_inspect)
