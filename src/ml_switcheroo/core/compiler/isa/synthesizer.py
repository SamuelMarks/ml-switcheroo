"""Unified ISA Synthesizer.

Provides the shared middle-end logic for hardware ISA synthesizers (`nvidia_sass`, `rdna`),
including macro registry loading, liveness-tracked `from_graph` lowering, and `to_python`
LibCST lifting.
"""

import inspect
import json
import os
import types
import typing
from abc import abstractmethod

import libcst as cst
from ml_ecosystem_snapshots.compiler_manifests import load_compiler_manifest
from ml_switcheroo_ir import AttributeValue, Ok
from pydantic import JsonValue
from typing_extensions import TypeIs

from ml_switcheroo.core.compiler.backend import coerce_to_acyclic_proven
from ml_switcheroo.core.compiler.ir import AcyclicSortedPhase, LogicalGraph, ProvenGraph
from ml_switcheroo.core.compiler.isa.allocator import GenericRegisterAllocator
from ml_switcheroo.core.compiler.isa.cst import (
  IsaComment,
  IsaImmediate,
  IsaInstruction,
  IsaLabel,
  IsaNode,
  IsaRegister,
)
from ml_switcheroo.core.escape_hatch import EscapeHatch, EscapeHatchNotice, LineCommentSyntax
from ml_switcheroo.core.rewriter.context import SemanticsProtocol
from ml_switcheroo.exceptions import BackendEmissionError
from ml_switcheroo.semantics.schema import parse_strict_odl_yaml_str

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager

NodeT = typing.TypeVar("NodeT", bound=IsaNode)
RegT = typing.TypeVar("RegT", bound=IsaRegister)

MacroExpansion3Callable = typing.Callable[
  [GenericRegisterAllocator[RegT], str, typing.Mapping[str, AttributeValue]],
  typing.Sequence[NodeT],
]
MacroExpansion4Callable = typing.Callable[
  [GenericRegisterAllocator[RegT], str, typing.Mapping[str, AttributeValue], typing.Sequence[RegT]],
  typing.Sequence[NodeT],
]
MacroExpansionCallable: typing.TypeAlias = MacroExpansion3Callable[RegT, NodeT] | MacroExpansion4Callable[RegT, NodeT]


class _IsaSemanticsProtocol(typing.Protocol):
  """Structural protocol for semantics managers used by `IsaSynthesizer`."""

  def get_definition(self, api_name: str) -> tuple[str, dict[str, JsonValue]] | None:
    """Look up an operation definition by concrete API or abstract ID.

    Args:
        api_name: Concrete API path or abstract operation ID.

    Returns:
        Tuple of `(abstract_id, details)` if found, else None.
    """
    ...

  def resolve_variant(self, abstract_id: str, target_framework: str) -> dict[str, JsonValue] | None:
    """Resolve the implementation of an abstract operation for `target_framework`.

    Args:
        abstract_id: Canonical abstract operation identifier.
        target_framework: Target framework key.

    Returns:
        Target variant dictionary if found, else None.
    """
    ...


@typing.runtime_checkable
class _NamedRegisterProtocol(typing.Protocol):
  """Protocol for ISA registers exposing a `.name` property.

  Attributes:
      name: The name (`str`).
  """

  name: str


class IsaSynthesizer(typing.Generic[NodeT, RegT]):
  """Unified Base Class for Hardware ISA Synthesizers.

  Attributes:
      TARGET_NAME: The target name (`str`).
      ORPHAN_PREFIX: Dialect prefix used by `IsaLifter` for raw orphan instructions (`str`).
      COMMENT_CLS: The comment cls (`type[IsaComment]`).
      INSTRUCTION_CLS: The instruction cls (`type[IsaInstruction]`).
      LABEL_CLS: The label cls (`type[IsaLabel]`).
      IMMEDIATE_CLS: The immediate cls (`type[IsaImmediate]`).
      LABEL_COMMENT_PREFIX: The label comment prefix (`str`).
      EMIT_BEGIN_END_COMMENTS_IN_PY: The emit begin end comments in py (`bool`).
      emit_trivia_comments: The emit trivia comments (`bool`).
  """

  TARGET_NAME: str = ""
  ORPHAN_PREFIX: str = ""
  COMMENT_CLS: type[IsaComment] = IsaComment
  INSTRUCTION_CLS: type[IsaInstruction] = IsaInstruction
  LABEL_CLS: type[IsaLabel] = IsaLabel
  IMMEDIATE_CLS: type[IsaImmediate] = IsaImmediate
  LABEL_COMMENT_PREFIX: str = "Label"
  EMIT_BEGIN_END_COMMENTS_IN_PY: bool = False
  emit_trivia_comments: bool = False

  def __init__(
    self,
    semantics: "SemanticsManager | SemanticsProtocol | None",
    allocator: GenericRegisterAllocator[RegT],
    macros_yaml_path: str,
    macros_json_path: str,
    macro_module: types.ModuleType,
    emit_trivia_comments: bool = False,
    manifest_name: str | None = None,
  ) -> None:
    """Initialize the ISA synthesizer with semantics, register allocator, and macro mappings.

    Args:
        semantics: ``SemanticsManager`` instance for resolving abstract operations.
        allocator: Register allocator managing physical register assignments.
        macros_yaml_path: Optional override filesystem path to a YAML macro registry file.
        macros_json_path: Optional override filesystem path to a JSON macro registry file.
        macro_module: Python module containing macro expansion functions.
        emit_trivia_comments: Whether to emit non-runtime ``leading_trivia`` / ``trailing_trivia`` comments.
        manifest_name: Bundled ``ml_ecosystem_snapshots.compiler_manifests`` stem (e.g. ``'nvidia_sass_macros'``).

    Raises:
        BackendEmissionError: If ``semantics`` is ``None``.
    """
    if not self._is_isa_semantics(semantics):
      raise BackendEmissionError("BaseIsaSynthesizer requires a non-None SemanticsManager instance.")
    self.semantics: _IsaSemanticsProtocol = semantics
    self.allocator: GenericRegisterAllocator[RegT] = allocator
    self.emit_trivia_comments: bool = emit_trivia_comments

    self.macro_registry: dict[str, MacroExpansionCallable[RegT, NodeT]] = {}
    mapping = self._load_macro_mapping(macros_yaml_path, macros_json_path, manifest_name)

    macro_members = dict(inspect.getmembers(macro_module))
    for key, func_name in mapping.items():
      candidate = macro_members.get(func_name)
      if self._is_macro_expander(candidate):
        self.macro_registry[key] = candidate

  @staticmethod
  def _load_macro_mapping(
    macros_yaml_path: str,
    macros_json_path: str,
    manifest_name: str | None,
  ) -> dict[str, str]:
    """Resolve macro expander bindings from override paths or ``ml_ecosystem_snapshots.compiler_manifests``.

    Args:
        macros_yaml_path: Optional override YAML path.
        macros_json_path: Optional override JSON path.
        manifest_name: Optional bundled compiler manifest stem.

    Returns:
        Dictionary mapping abstract operation names to macro expander function names.
    """
    if macros_yaml_path and os.path.exists(macros_yaml_path):
      try:
        with open(macros_yaml_path, "r", encoding="utf-8") as handle:
          parsed_yaml = parse_strict_odl_yaml_str(handle.read())
        if isinstance(parsed_yaml, Ok) and isinstance(parsed_yaml.value, dict):
          return {str(k): str(v) for k, v in parsed_yaml.value.items()}
      except OSError:
        return {}

    if macros_json_path and os.path.exists(macros_json_path):
      try:
        with open(macros_json_path, "r", encoding="utf-8") as handle:
          loaded_json: JsonValue = json.load(handle)
        if isinstance(loaded_json, dict):
          return {str(k): str(v) for k, v in loaded_json.items()}
      except (OSError, json.JSONDecodeError):
        return {}

    if manifest_name:
      manifest_res = load_compiler_manifest(manifest_name)
      if isinstance(manifest_res, Ok):
        return {str(k): str(v) for k, v in manifest_res.value.items()}

    return {}

  @staticmethod
  def _is_isa_semantics(
    obj: "SemanticsManager | SemanticsProtocol | _IsaSemanticsProtocol | None",
  ) -> typing.TypeGuard[_IsaSemanticsProtocol]:
    """Narrow `obj` to `_IsaSemanticsProtocol`.

    Args:
        obj: Semantics manager or mock object.

    Returns:
        True when `obj` is non-None.
    """
    return obj is not None

  def _is_macro_expander(
    self,
    fn: MacroExpansionCallable[RegT, NodeT] | types.FunctionType | None,
  ) -> typing.TypeGuard[MacroExpansionCallable[RegT, NodeT]]:
    """Check whether an object from a macro module is a callable macro expander.

    Args:
        fn: Candidate callable from macro module.

    Returns:
        True if ``fn`` is callable.
    """
    return callable(fn)

  def _resolve_abstract_id(self, op_type: str) -> str:
    """Resolve an operation type string to its canonical abstract operation ID.

    Args:
        op_type: Operation type or qualified API name.

    Returns:
        Resolved abstract operation ID, or ``op_type`` if no definition is found.
    """
    defn = self.semantics.get_definition(op_type)
    if not defn and ("." in op_type):
      suffix = op_type.split(".", 1)[-1]
      defn = self.semantics.get_definition(suffix)
    resolved = defn[0] if defn else op_type
    leaf = resolved.split(".")[-1]
    if leaf.startswith("Lazy") and len(leaf) > 4:
      return leaf[4:]
    return resolved

  def _get_input_map(self, graph: LogicalGraph) -> dict[str, list[str]]:
    """Build an input adjacency map from target node IDs to ordered source node IDs.

    Args:
        graph: The LogicalGraph to inspect.

    Returns:
        Dictionary mapping each target node ID to a list of incoming source node IDs.
    """
    input_map: dict[str, list[str]] = {}
    for edge in graph.edges:
      if edge.target not in input_map:
        input_map[edge.target] = []
      input_map[edge.target].append(edge.source)
    return input_map

  def _format_reg_for_comment(self, reg: IsaRegister) -> str:
    """Format a physical register for input/return semantic comments.

    Args:
        reg: Allocated register object.

    Returns:
        String representation of the register.
    """
    if isinstance(reg, _NamedRegisterProtocol):
      return str(reg.name)
    return str(reg)

  def _handle_custom_opcode(
    self,
    opcode: str,
    node_id: str,
    node_attrs: typing.Mapping[str, AttributeValue],
    input_regs: typing.Sequence[RegT] = (),
  ) -> list[NodeT] | None:
    """Handle target-specific macro directives or comment opcodes before ALU emission.

    Args:
        opcode: Resolved target opcode string.
        node_id: Logical node identifier.
        node_attrs: Logical node attributes dictionary.
        input_regs: Resolved incoming source register operands.

    Returns:
        List of emitted ISA AST nodes if handled, or ``None`` to proceed with standard ALU emission.
    """
    _ = input_regs
    return None

  @staticmethod
  def _is_4arg_expander(
    expander: MacroExpansionCallable[RegT, NodeT],
  ) -> TypeIs[MacroExpansion4Callable[RegT, NodeT]]:
    """Narrow ``expander`` to ``MacroExpansion4Callable`` (and its complement to 3-arg).

    Args:
        expander: Candidate macro expansion callable.

    Returns:
        ``True`` if ``expander`` accepts 4 positional parameters.
    """
    params = list(inspect.signature(expander).parameters.values())
    return len(params) >= 4 or any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)

  def _invoke_macro_expander(
    self,
    expander: MacroExpansionCallable[RegT, NodeT],
    node_id: str,
    node_attrs: typing.Mapping[str, AttributeValue],
    input_regs: typing.Sequence[RegT],
  ) -> list[NodeT]:
    """Invoke a 3-argument or 4-argument macro expander inside a temporary register recycling scope.

    Args:
        expander: Macro expansion callable accepting 3 or 4 positional parameters.
        node_id: Logical node identifier.
        node_attrs: Logical node attributes dictionary.
        input_regs: Resolved incoming source register operands.

    Returns:
        List of synthesized ISA AST nodes for the macro block.
    """
    with self.allocator.temp_scope():
      if self._is_4arg_expander(expander):
        return list(expander(self.allocator, node_id, node_attrs, input_regs))
      return list(expander(self.allocator, node_id, node_attrs))

  def _emit_unmapped_escape_hatch(
    self,
    output_nodes: list[NodeT],
    op_type: str,
    node_id: str,
    *,
    reason: str | None = None,
    hint: str | None = None,
  ) -> None:
    """Emit structured ``Unmapped Op`` and ``<SWITCHEROO_FAILED_TO_TRANS>`` comment lines.

    Args:
        output_nodes: Target list of synthesized ISA AST nodes.
        op_type: Source or abstract operation identifier.
        node_id: Logical graph node identifier.
        reason: Optional custom reason message.
        hint: Optional custom completion guidance hint.
    """
    self._append_node(output_nodes, self.COMMENT_CLS(text=f"Unmapped Op: {op_type} ({node_id})"))
    notice = EscapeHatchNotice(
      source_construct=f"{op_type} ({node_id})",
      target_dialect=self.TARGET_NAME or "isa",
      reason=reason or f"Operation '{op_type}' has no grounded hardware ISA lowering for '{self.TARGET_NAME}'.",
      hint=hint
      or f"Implement an explicit '{self.TARGET_NAME}' kernel loop or lower '{op_type}' into scalar/vector ALU ops.",
    )
    rendered = EscapeHatch.render_dialect_block(notice, LineCommentSyntax("//"))
    for raw_line in rendered.splitlines():
      stripped = raw_line[3:] if raw_line.startswith("// ") else raw_line.lstrip("/ ").strip()
      self._append_node(output_nodes, self.COMMENT_CLS(text=stripped))

  def _is_target_node(self, node: IsaNode) -> typing.TypeGuard[NodeT]:
    """Check whether an constructed ISA AST node matches the synthesizer's node type.

    Args:
        node: Constructed ISA node (comment, label, or instruction).

    Returns:
        True if ``node`` is an ``IsaNode``, narrowing it to ``NodeT``.
    """
    return isinstance(node, IsaNode)

  def _append_node(self, output_nodes: list[NodeT], node: IsaNode) -> None:
    """Append an ISA AST node to ``output_nodes`` with type narrowing.

    Args:
        output_nodes: Target list of synthesized ISA AST nodes.
        node: Constructed ISA node to append.

    Raises:
        BackendEmissionError: If ``node`` is not a valid ``IsaNode`` instance.
    """
    if not self._is_target_node(node):
      raise BackendEmissionError(f"Expected IsaNode for synthesis output, got {type(node).__name__}.")
    output_nodes.append(node)

  def _emit_node_trivia_comments(
    self,
    output_nodes: list[NodeT],
    node_attrs: typing.Mapping[str, AttributeValue],
  ) -> None:
    """Emit ``leading_trivia``, ``trailing_trivia``, and ``runtime_comment`` as ISA comment nodes.

    Args:
        output_nodes: Target list of synthesized ISA AST nodes.
        node_attrs: Attributes dictionary of the current ``LogicalNode``.
    """
    keys: tuple[str, ...] = (
      ("leading_trivia", "trailing_trivia", "runtime_comment")
      if (self.emit_trivia_comments or "runtime_comment" in node_attrs)
      else ("runtime_comment",)
    )
    for key in keys:
      raw = node_attrs.get(key)
      lines = (
        [s.strip() for s in raw.splitlines() if s.strip()]
        if isinstance(raw, str)
        else ([str(item).strip() for item in raw if str(item).strip()] if isinstance(raw, list) else [])
      )
      for line in lines:
        clean = line.lstrip("#;/ ").strip()
        self._append_node(output_nodes, self.COMMENT_CLS(text=clean))

  def from_graph(self, graph: LogicalGraph) -> list[NodeT]:
    """Lift ``graph`` into ``ProvenGraph[AcyclicSortedPhase]`` and synthesize ISA AST nodes.

    Args:
        graph: ``LogicalGraph`` intermediate representation to lower.

    Returns:
        Ordered list of synthesized ISA instructions, labels, and comments.
    """
    proven = coerce_to_acyclic_proven(graph)
    return self.from_proven_graph(proven)

  def from_proven_graph(self, proven: ProvenGraph[AcyclicSortedPhase]) -> list[NodeT]:
    """Synthesize a linear sequence of ISA AST nodes from a ``ProvenGraph[AcyclicSortedPhase]``.

    Args:
        proven: Phantom-typed acyclic graph proof witness.

    Returns:
        Ordered list of synthesized ISA instructions, labels, and comments.
    """
    graph = proven.graph
    self.allocator.reset()
    self.allocator.build_liveness(graph)
    output_nodes: list[NodeT] = []
    sorted_nodes = list(proven.ordered_nodes)
    input_map = self._get_input_map(graph)

    for node in sorted_nodes:
      op_type: str = node.op_type
      node_attrs = node.attributes

      self._emit_node_trivia_comments(output_nodes, node_attrs)

      if op_type == "Input":
        reg = self.allocator.get_abi_input_register(node.id)
        var_name = node_attrs.get("name", node.id)
        self._append_node(output_nodes, self.COMMENT_CLS(text=f"Input {var_name} -> {self._format_reg_for_comment(reg)}"))

      elif op_type == "Output":
        sources = input_map.get(node.id, [])
        if sources:
          src_reg = self.allocator.get_register(sources[0])
          self._append_node(output_nodes, self.COMMENT_CLS(text=f"Return: {self._format_reg_for_comment(src_reg)}"))
          self.allocator.record_usage(sources[0])

      else:
        abstract_id = self._resolve_abstract_id(op_type)
        src_ids = input_map.get(node.id, [])
        src_regs = [self.allocator.get_register(src_id) for src_id in src_ids]

        if abstract_id in self.macro_registry:
          expander = self.macro_registry[abstract_id]
          output_nodes.extend(self._invoke_macro_expander(expander, node.id, node_attrs, src_regs))
          for src_id in src_ids:
            self.allocator.record_usage(src_id)
          continue

        suffix_id = abstract_id.split(".")[-1]
        if suffix_id in self.macro_registry:
          expander = self.macro_registry[suffix_id]
          output_nodes.extend(self._invoke_macro_expander(expander, node.id, node_attrs, src_regs))
          for src_id in src_ids:
            self.allocator.record_usage(src_id)
          continue

        variant = self.semantics.resolve_variant(abstract_id, self.TARGET_NAME)
        raw_orphan_opcode = (
          op_type[len(self.ORPHAN_PREFIX) + 1 :]
          if self.ORPHAN_PREFIX and op_type.startswith(f"{self.ORPHAN_PREFIX}.")
          else None
        )
        if (not variant or not variant.get("api")) and not raw_orphan_opcode:
          self._emit_unmapped_escape_hatch(output_nodes, op_type, node.id)
          for src_id in src_ids:
            self.allocator.record_usage(src_id)
          continue

        opcode = str(variant["api"]) if (variant and variant.get("api")) else str(raw_orphan_opcode)
        custom_nodes = self._handle_custom_opcode(opcode, node.id, node_attrs, src_regs)
        if custom_nodes is not None:
          output_nodes.extend(custom_nodes)
          for src_id in src_ids:
            self.allocator.record_usage(src_id)
          continue

        dst_reg = self.allocator.get_register(node.id)
        operands: list[IsaNode] = [dst_reg, *src_regs]
        for src_id in src_ids:
          self.allocator.record_usage(src_id)

        self._append_node(output_nodes, self.INSTRUCTION_CLS(opcode=opcode, operands=operands))

    return output_nodes

  def to_python(self, isa_nodes: typing.Sequence[IsaNode]) -> cst.Module:
    """Convert a sequence of ISA AST nodes into a Python LibCST Module.

    Args:
        isa_nodes: Sequence of ISA AST nodes to lift into Python statements.

    Returns:
        Constructed LibCST Module representing the instruction stream.
    """
    body_stmts: list[cst.SimpleStatementLine] = []
    pending_leading_comments: list[cst.EmptyLine] = []
    for node in isa_nodes:
      stmt: cst.SimpleStatementLine | None = None
      if isinstance(node, self.INSTRUCTION_CLS):
        stmt = self._convert_instruction_to_py(node)
      elif isinstance(node, self.COMMENT_CLS):
        text = node.text.strip()
        if "BEGIN" in text or "END" in text:
          stmt = (
            cst.SimpleStatementLine(
              body=[cst.Pass()],
              trailing_whitespace=cst.TrailingWhitespace(comment=cst.Comment(value=f"# {text}")),
            )
            if self.EMIT_BEGIN_END_COMMENTS_IN_PY
            else None
          )
        else:
          clean_cmt = text.lstrip("#;/ ").strip()
          if clean_cmt and not clean_cmt.startswith(
            (
              "Input ",
              "Return:",
              "Unmapped Op:",
              "RDNA Code Generation",
              "NVIDIA_SASS Code Generation",
              "NVIDIA_SASS Kernel",
              "<SWITCHEROO_FAILED_TO_TRANS>",
              "</SWITCHEROO_FAILED_TO_TRANS>",
              "Untranslated construct:",
              "Target: ",
              "Reason: ",
              "Hint: ",
            )
          ):
            pending_leading_comments.append(
              cst.EmptyLine(comment=cst.Comment(value=f"# {clean_cmt}"), newline=cst.Newline())
            )
      elif isinstance(node, self.LABEL_CLS):
        label_name = node.name
        stmt = cst.SimpleStatementLine(
          body=[cst.Pass()],
          trailing_whitespace=cst.TrailingWhitespace(
            comment=cst.Comment(value=f"# {self.LABEL_COMMENT_PREFIX}: {label_name}")
          ),
        )

      if stmt is not None:
        if pending_leading_comments:
          stmt = stmt.with_changes(leading_lines=[*stmt.leading_lines, *pending_leading_comments])
          pending_leading_comments = []
        body_stmts.append(stmt)
    if pending_leading_comments and body_stmts:
      last = body_stmts[-1]
      body_stmts[-1] = last.with_changes(leading_lines=[*last.leading_lines, *pending_leading_comments])
    return cst.Module(body=body_stmts)

  @abstractmethod
  def _convert_instruction_to_py(self, inst: IsaInstruction) -> cst.SimpleStatementLine:
    """Convert a single ISA instruction node into a Python statement.

    Args:
        inst: The ISA instruction CST node to convert.

    Returns:
        LibCST SimpleStatementLine invoking `<target>.<opcode>(...)`.
    """

  def _convert_operand_to_py(self, op: IsaNode) -> cst.BaseExpression:
    """Convert an ISA operand node into a Python LibCST expression.

    Args:
        op: The ISA operand node to convert.

    Returns:
        Corresponding LibCST Integer, Float, Name, or SimpleString expression.
    """
    if isinstance(op, self.IMMEDIATE_CLS):
      if op.is_hex:
        return cst.Integer(hex(int(op.value)))
      if isinstance(op.value, float):
        return cst.Float(str(op.value))
      return cst.Integer(str(int(op.value)))

    raw = str(op)
    if "[" in raw:
      clean = raw.replace("[", "_").replace("]", "").replace(":", "_")
      return cst.Name(clean)

    if (raw.isalnum() or "_" in raw) and not raw.isdigit():
      return cst.Name(raw)
    return cst.SimpleString(f"'{raw}'")

  def _make_call(self, opcode: str, args: list[cst.Arg]) -> cst.Call:
    """Construct a `<TARGET_NAME>.<opcode>(*args)` LibCST Call node.

    Args:
        opcode: ISA instruction mnemonic.
        args: List of LibCST Arg nodes for the instruction operands.

    Returns:
        Constructed LibCST Call node.
    """
    return cst.Call(func=cst.Attribute(value=cst.Name(self.TARGET_NAME), attr=cst.Name(opcode)), args=args)
