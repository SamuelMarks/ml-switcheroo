"""Importer for Python Array API Standard Stubs.

This module parses .py stub files from the official Array API standard repo,
extracting function signatures, type hints, and docstrings to build the
Semantic Knowledge Base.

Feature 027 Update:
Now extracts type hints (e.g. ``x: Array``, ``axis: int``) to support Better Fuzzing.
"""

import ast
import json
import typing
from pathlib import Path

from pydantic import JsonValue

from ml_switcheroo.enums import RuntimeTensorOrValue
from ml_switcheroo.exceptions import SnapshotLoadError
from ml_switcheroo.semantics.paths import resolve_snapshots_dir
from ml_switcheroo.types import PartialProtocol
from ml_switcheroo.utils.console import log_info, log_warning

ArrayApiOpDef = dict[str, str | list[tuple[str, str]] | list[str] | dict[str, JsonValue]]


@typing.runtime_checkable
class _SliceSubscriptProtocol(typing.Protocol):
  """Protocol for AST ``Subscript`` nodes exposing ``slice``.

  Attributes:
      slice: Subscript slice AST expression.
  """

  slice: ast.AST


class ArrayApiSpecImporter:
  """Parse Python stub files (``*.py``) using the built-in ``ast`` module."""

  @staticmethod
  def _collect_snapshot_items(raw: dict[str, JsonValue]) -> list[dict[str, JsonValue]]:
    """Collect dictionary entries from ``categories`` and ``operations`` sections of a snapshot JSON.

    Args:
        raw: Top-level parsed snapshot JSON dictionary.

    Returns:
        Flattened list of operation entry dictionaries.
    """
    all_items: list[dict[str, JsonValue]] = []
    categories = raw.get("categories", {})
    if isinstance(categories, dict):
      for cat_items in categories.values():
        if isinstance(cat_items, list):
          all_items.extend([it for it in cat_items if isinstance(it, dict)])

    ops = raw.get("operations", {})
    if isinstance(ops, dict):
      all_items.extend([it for it in ops.values() if isinstance(it, dict)])
    return all_items

  @staticmethod
  def _extract_snapshot_params(
    name: str,
    raw_params: JsonValue,
  ) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    """Extract standard, positional-only, and keyword-only parameter specs for ``name``.

    Args:
        name: Operation identifier for error reporting.
        raw_params: Raw ``params`` JSON value from the snapshot entry.

    Returns:
        Tuple of ``(std_args, posonly_args, kwonly_args)``.

    Raises:
        SnapshotLoadError: If ``raw_params`` is not a list.
    """
    if not isinstance(raw_params, list):
      raise SnapshotLoadError(f"Expected list for 'params' on '{name}', got {type(raw_params).__name__}.")

    std_args: list[tuple[str, str]] = []
    posonly_args: list[str] = []
    kwonly_args: list[str] = []

    for p in raw_params:
      if not isinstance(p, dict):
        continue
      raw_p_name = p.get("name", "")
      p_name = str(raw_p_name) if isinstance(raw_p_name, str) else ""
      if not p_name:
        continue
      raw_p_kind = p.get("kind", "")
      p_kind = str(raw_p_kind) if isinstance(raw_p_kind, str) else ""
      raw_p_annot = p.get("annotation")
      p_annot = str(raw_p_annot) if isinstance(raw_p_annot, str) and raw_p_annot else "Any"

      split_names = [part.strip() for part in p_name.split(",") if part.strip()] if "," in p_name else [p_name]
      for single_name in split_names:
        if p_kind == "POSITIONAL_ONLY":
          posonly_args.append(single_name)
        elif p_kind == "KEYWORD_ONLY":
          kwonly_args.append(single_name)
        if p_kind not in ("VAR_POSITIONAL", "VAR_KEYWORD"):
          std_args.append((single_name, p_annot))

    return std_args, posonly_args, kwonly_args

  @staticmethod
  def _resolve_default_snapshot_path() -> Path:
    """Resolve the newest ``array_api_v*.json`` snapshot path from ``resolve_snapshots_dir()``.

    Returns:
        Path to the latest ``array_api_v*.json`` file, or ``array_api_v2025.12.json`` fallback path.
    """
    snaps_dir = resolve_snapshots_dir()
    candidates = sorted(snaps_dir.glob("array_api_v*.json")) if snaps_dir.is_dir() else []
    if candidates:
      return candidates[-1]
    return snaps_dir / "array_api_v2025.12.json"

  def parse_snapshot(self, snapshot_path: Path | None = None) -> dict[str, ArrayApiOpDef]:
    """Parse Array API specifications from a serialized snapshot JSON.

    Args:
        snapshot_path: Optional path to the snapshot JSON file. If omitted,
            resolves the latest ``array_api_v*.json`` (``array_api_v2025.12.json``) via ``resolve_snapshots_dir()``.

    Returns:
        Dict mapping function names to semantic definitions.

    Raises:
        FileNotFoundError: If the snapshot file does not exist.
        SnapshotLoadError: If the snapshot JSON is corrupt, not a dictionary, or has malformed params.
    """
    if snapshot_path is None:
      snapshot_path = self._resolve_default_snapshot_path()

    if not snapshot_path.exists():
      raise FileNotFoundError(f"Snapshot not found: {snapshot_path}")

    try:
      raw = json.loads(snapshot_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as e:
      raise SnapshotLoadError(f"Corrupt snapshot JSON at {snapshot_path}: {e}") from e

    if not isinstance(raw, dict):
      raise SnapshotLoadError("Corrupt snapshot: top-level JSON must be an object.")

    semantics: dict[str, ArrayApiOpDef] = {}
    for entry in self._collect_snapshot_items(raw):
      raw_api_path = entry.get("api_path", "")
      api_path = str(raw_api_path) if isinstance(raw_api_path, str) else ""
      raw_name = entry.get("name")
      name = api_path.split(".")[-1] if api_path else (str(raw_name) if isinstance(raw_name, str) and raw_name else "")
      if not name or name.startswith("_"):
        continue

      raw_doc = entry.get("docstring")
      summary = self._clean_docstring(str(raw_doc) if isinstance(raw_doc, str) else "")
      std_args, posonly_args, kwonly_args = self._extract_snapshot_params(name, entry.get("params", []))

      raw_ret = entry.get("returns_type")
      raw_kind = entry.get("kind")
      defn: ArrayApiOpDef = {
        "from": f"snapshots/{snapshot_path.name}",
        "description": summary,
        "std_args": std_args,
        "posonly_args": posonly_args,
        "kwonly_args": kwonly_args,
        "returns_type": str(raw_ret) if isinstance(raw_ret, str) else "Any",
        "kind": str(raw_kind) if isinstance(raw_kind, str) else "function",
      }
      self.validate_function_signature(name, defn)
      semantics[name] = defn

    return semantics

  def validate_function_signature(self, op_name: str, defn: typing.Mapping[str, RuntimeTensorOrValue]) -> bool:
    """Validate parameter names, standard args, and keyword-only constraints.

    Args:
        op_name: Name of the operator.
        defn: Dictionary containing operator definition and metadata.

    Returns:
        bool: True if signature conforms to Array API standards.

    Raises:
        ValueError: If op_name or parameters are malformed.
    """
    if not op_name or not isinstance(op_name, str):
      raise ValueError("Invalid operation name.")
    std_args = defn.get("std_args", [])
    if not isinstance(std_args, list):
      raise ValueError(f"std_args for {op_name} must be a list.")
    for item in std_args:
      if not isinstance(item, tuple) or len(item) != 2:
        raise ValueError(f"Malformed argument spec in {op_name}: {item}")
      param_name, _param_type = item
      clean_name = str(param_name).lstrip("*")
      if not clean_name.isidentifier():
        raise ValueError(f"Invalid parameter name '{param_name}' in {op_name}.")
    return True

  def sync_with_snapshot(self, snapshot_path: Path | None = None) -> dict[str, ArrayApiOpDef]:
    """Synchronize semantic definitions against the standard Array API snapshot.

    Args:
        snapshot_path: Optional path to the array API snapshot JSON file.

    Returns:
        Dict[str, ArrayApiOpDef]: Dictionary of validated semantic definitions.
    """
    return self.parse_snapshot(snapshot_path)

  def parse_snapshot_monadic(
    self,
    snapshot_path: Path | None = None,
  ) -> "CompileM[None, dict[str, ArrayApiOpDef], SwitcherooDomainError]":
    """Parse Array API specifications inside ``CompileM[None, dict[str, ArrayApiOpDef], SwitcherooDomainError]``.

    Args:
        snapshot_path: Optional path to the snapshot JSON file.

    Returns:
        ``CompileM`` yielding parsed Array API definitions or failing with ``SemanticLookupFault``.
    """
    from ml_switcheroo.core.monad import CompileM
    from ml_switcheroo.errors import SemanticLookupFault

    try:
      return CompileM.pure(self.parse_snapshot(snapshot_path))
    except (FileNotFoundError, SnapshotLoadError, ValueError) as exc:
      return CompileM.fail(
        SemanticLookupFault(
          op_or_api=str(snapshot_path or "array_api"),
          framework="array_api",
          detail=str(exc),
        )
      )

  def parse_folder(self, root_dir: Path) -> dict[str, ArrayApiOpDef]:
    """Parse Array API Python Stubs (``*.py``) in the target directory.

    Args:
        root_dir: Path to the folder containing .py stubs
                  (e.g. ``src/array_api_stubs/_2023_12``).

    Returns:
        Dict mapping function/constant names to their definitions.

    """
    py_files = list(root_dir.glob("*.py"))

    if not py_files:
      log_warning("No .py files found. Please point to the Python stubs directory (e.g. _2024_12).")
      return {}

    log_info(f"Parsing {len(py_files)} stub files...")
    return self._parse_stubs(py_files, root_dir)

  def _parse_stubs(self, files: list[Path], root: Path) -> dict[str, ArrayApiOpDef]:
    """Iterate over files and extracts AST nodes.

    Processes both function definitions and constant assignments (e.g. math constants).

    Args:
        files: List of file paths to parse.
        root: Root directory for relative path calculation.

    Returns:
        A dictionary of parsed semantic definitions.

    """
    semantics: dict[str, ArrayApiOpDef] = {}

    for fpath in files:
      # Skip internal files (like _types.py), but keep magic methods (__init__ usually re-exports, skip it too)
      if fpath.name.startswith("_") and fpath.name != "__init__.py":
        continue

      # Relative Path: e.g. "_2024_12/elementwise_functions.py"
      # We try to keep the parent folder name for context
      try:
        rel_path = str(fpath.relative_to(root.parent))
      except ValueError:
        rel_path = fpath.name

      try:
        tree = ast.parse(fpath.read_text(encoding="utf-8"))
      except (OSError, UnicodeError, SyntaxError, ValueError, RuntimeError) as e:
        log_warning(f"Failed to parse {fpath.name}: {e}")
        continue

      for i, node in enumerate(tree.body):
        # --- CASE 1: FUNCTIONS ---
        if isinstance(node, ast.FunctionDef):
          op_name = node.name
          if op_name.startswith("_") and not op_name.startswith("__"):
            continue  # Skip private helpers

          doc = ast.get_docstring(node)
          summary = self._clean_docstring(doc)

          # Extract typed arguments (name, type_str)
          args = self._extract_args(node.args)

          semantics[op_name] = {
            "from": rel_path,
            "description": summary,
            "std_args": args,
          }

        # --- CASE 2: CONSTANTS (e.g., e = 2.718) ---
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
          name = self._get_assignment_name(node)
          if not name or name.startswith("_"):
            continue

          # Look ahead for Docstring (Expr -> Constant string)
          summary = f"Constant: {name}"
          if i + 1 < len(tree.body):
            next_node = tree.body[i + 1]
            if (
              isinstance(next_node, ast.Expr)
              and isinstance(next_node.value, ast.Constant)
              and isinstance(next_node.value.value, str)
            ):
              summary = self._clean_docstring(next_node.value.value)

          semantics[name] = {
            "from": rel_path,
            "description": summary,
            "std_args": [],  # Constants have no args
            "variants": {},
          }

    return semantics

  def _extract_args(self, args: ast.arguments) -> list[tuple[str, str]]:
    """Combine Positional-Only, Standard, and Keyword-Only args alongside their type hints.

    Args:
        args: The arguments node from a function definition.

    Returns:
        List of tuples: ``[("x", "Array"), ("axis", "int | None"), ...]``

    """
    out = []

    # Helper to process a specific arg group
    def process_group(group: list[ast.arg]) -> None:
      """Parse type annotations for a list of arguments and appends them to out.

      Args:
          group: A list of AST argument nodes to process.

      Returns:
          None.
      """
      for a in group:
        parsed_type = self._parse_annotation(a.annotation)
        out.append((a.arg, parsed_type))

    # 1. Positional Only ( Python / syntax )
    process_group(args.posonlyargs)
    # 2. Standard
    process_group(args.args)
    # 3. Keyword Only ( * syntax )
    process_group(args.kwonlyargs)

    return out

  def _parse_annotation(self, annotation: ast.AST | None) -> str:
    """Recursively resolves AST type annotations to a readable string representation.

    e.g. ``Name('int')`` -> 'int'
         ``BinOp(Subscript('Optional'), 'int')`` -> 'Optional[int]'  (simplified).

    Args:
        annotation: The AST node representing the type annotation.

    Returns:
        A string representation of the type.

    """
    if annotation is None:
      return "Any"

    if isinstance(annotation, ast.Name):
      return annotation.id

    if isinstance(annotation, ast.Constant):
      return str(annotation.value)

    if isinstance(annotation, ast.Subscript):
      # e.g. Optional[int] or Tuple[int, int]
      val = self._parse_annotation(annotation.value)
      sub_cand: ast.Subscript | PartialProtocol = annotation
      slice_node = sub_cand.slice if isinstance(sub_cand, _SliceSubscriptProtocol) else None
      if slice_node is not None:
        if isinstance(slice_node, ast.Tuple):
          dims = [self._parse_annotation(e) for e in slice_node.elts]
          inner = ", ".join(dims)
        else:
          inner = self._parse_annotation(slice_node)
        return f"{val}[{inner}]"
      return val

    if isinstance(annotation, ast.BinOp):
      # e.g. int | float (Python 3.10+ Union style)
      if isinstance(annotation.op, ast.BitOr):
        left = self._parse_annotation(annotation.left)
        right = self._parse_annotation(annotation.right)
        return f"{left} | {right}"

    elif isinstance(annotation, ast.Attribute):
      # e.g. types.NoneType
      return f"{self._parse_annotation(annotation.value)}.{annotation.attr}"

    return "Any"  # Fallback for complex structures

  def _get_assignment_name(self, node: ast.AST) -> str | None:
    """Extract variable name from Assign (x=1) or AnnAssign (x:int=1).

    Args:
        node: The assignment node.

    Returns:
        The variable name or None.

    """
    if isinstance(node, ast.Assign):
      if node.targets and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id
    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
      return node.target.id
    return None

  def _clean_docstring(self, doc: str | None) -> str:
    """Clean up a docstring to return just the first paragraph summary.

    Args:
        doc: The full docstring.

    Returns:
        A single-line summary string.

    """
    if not doc:
      return ""
    # Take just the first paragraph (up to empty line)
    summary = doc.strip().split("\n\n")[0]
    # Flatten newlines within that paragraph
    return summary.replace("\n", " ").strip()

  def generate_conformance_report(self, semantics: typing.Mapping[str, typing.Mapping[str, RuntimeTensorOrValue]]) -> str:
    """Generate a Markdown conformance report for ingested Array API operations.

    Args:
        semantics: Dictionary of operation definitions mapped to their metadata.

    Returns:
        Formatted Markdown report summarizing Array API conformance.
    """
    total = len(semantics)
    with_args = sum(1 for d in semantics.values() if isinstance(sa := d.get("std_args"), (list, tuple)) and len(sa) > 0)
    with_docs = sum(1 for d in semantics.values() if isinstance(desc := d.get("description"), str) and bool(desc))

    lines = [
      "# Python Array API Standard Conformance Report",
      "",
      f"- **Total Operations Standardized**: {total}",
      f"- **Operations with Typed Signatures**: {with_args}",
      f"- **Operations with Validated Docstrings**: {with_docs}",
      "",
      "| Operation | Arguments | Returns | Source |",
      "| :--- | :--- | :--- | :--- |",
    ]

    for name in sorted(semantics.keys()):
      defn = semantics[name]
      raw_args = defn.get("std_args", [])
      args_list = raw_args if isinstance(raw_args, list) else []
      args_str = ", ".join(f"{a[0]}: {a[1]}" for a in args_list if isinstance(a, (tuple, list)) and len(a) >= 2)
      ret = defn.get("returns_type", "Any")
      src = defn.get("from", "stubs")
      lines.append(f"| `{name}` | `{args_str or 'None'}` | `{ret}` | {src} |")

    lines.append("")
    return "\n".join(lines)


if typing.TYPE_CHECKING:
  from ml_switcheroo.core.monad import CompileM
  from ml_switcheroo.errors import SwitcherooDomainError


ArrayApiReader = ArrayApiSpecImporter
