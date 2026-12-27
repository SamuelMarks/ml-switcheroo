"""Harvest CLI Handler.

Inspects manual test files written by developers via Python AST analysis to
discover verified cross-framework API equivalence pairs (e.g. ``torch.sin(x)``
compared against ``jnp.sin(x)`` via ``assert_allclose`` or ``assert``) and emit
Operation Definition Language (ODL) YAML overlays.
"""

from __future__ import annotations

import ast
import dataclasses
import typing
from argparse import Namespace
from pathlib import Path

from ml_switcheroo.core.monad import CompileM, interpret_cli_compile_m
from ml_switcheroo.errors import CliConfigurationFault, SwitcherooDomainError

_DEFAULT_PREFIX_MAP: typing.Final[dict[str, tuple[str, str]]] = {
  "torch": ("torch", "torch"),
  "F": ("torch", "torch.nn.functional"),
  "nn": ("torch", "torch.nn"),
  "jnp": ("jax", "jax.numpy"),
  "jax": ("jax", "jax"),
  "nnx": ("flax_nnx", "flax.nnx"),
  "np": ("numpy", "numpy"),
  "numpy": ("numpy", "numpy"),
  "tf": ("tensorflow", "tf"),
  "tensorflow": ("tensorflow", "tensorflow"),
  "keras": ("keras", "keras"),
  "ops": ("keras", "keras.ops"),
  "mx": ("mlx", "mlx.core"),
  "mlx": ("mlx", "mlx"),
}

_PACKAGE_TO_FRAMEWORK: typing.Final[dict[str, str]] = {
  "torch": "torch",
  "jax": "jax",
  "flax": "flax_nnx",
  "numpy": "numpy",
  "tensorflow": "tensorflow",
  "keras": "keras",
  "mlx": "mlx",
  "paxml": "paxml",
  "praxis": "paxml",
}

_COMPARISON_FUNC_LEAVES: typing.Final[frozenset[str]] = frozenset(
  {
    "assert_allclose",
    "assert_almost_equal",
    "assert_array_almost_equal",
    "assert_array_equal",
    "assert_close",
    "allclose",
    "isclose",
  }
)


@typing.runtime_checkable
class _HarvestOptionalFlagsProtocol(typing.Protocol):
  """Protocol for ``Namespace`` instances carrying ``dry_run`` and ``out`` harvest flags.

  Attributes:
      dry_run: Whether to preview harvested ODL YAML without writing to disk.
      out: Optional destination YAML overlay path.
  """

  dry_run: bool
  out: Path | str | None


@dataclasses.dataclass(frozen=True, slots=True)
class HarvestedMapping:
  """Immutable harvested cross-framework ODL operation mapping.

  Attributes:
      operation: Canonical PascalCase or snake_case operation identifier.
      std_args: Ordered tuple of parameter names observed in call sites.
      variants: Sorted tuple of ``(framework_key, qualified_api_path)`` pairs.
  """

  operation: str
  std_args: tuple[str, ...]
  variants: tuple[tuple[str, str], ...]


def _flatten_ast_attr(node: ast.AST) -> str | None:
  """Flatten an ``ast.Name`` or ``ast.Attribute`` chain into a dotted identifier string.

  Args:
      node: Candidate Python AST node.

  Returns:
      Dotted identifier path or ``None`` if ``node`` is not a static attribute chain.
  """
  if isinstance(node, ast.Name):
    return node.id
  if isinstance(node, ast.Attribute):
    prefix = _flatten_ast_attr(node.value)
    if prefix is not None:
      return f"{prefix}.{node.attr}"
  return None


def _collect_import_prefixes(tree: ast.Module) -> dict[str, tuple[str, str]]:
  """Build a local alias-to-``(framework, canonical_module_prefix)`` table from ``tree`` imports.

  Args:
      tree: Parsed Python ``ast.Module``.

  Returns:
      Mapping from local alias identifier to ``(framework_key, dotted_api_prefix)``.
  """
  prefixes = dict(_DEFAULT_PREFIX_MAP)
  for node in ast.walk(tree):
    if isinstance(node, ast.Import):
      for alias in node.names:
        root = alias.name.split(".")[0]
        fw = _PACKAGE_TO_FRAMEWORK.get(root)
        if fw is not None:
          local = alias.asname or alias.name
          canon = "tf" if alias.name == "tensorflow" and alias.asname == "tf" else alias.name
          prefixes[local] = (fw, canon)
    elif isinstance(node, ast.ImportFrom) and node.module:
      root = node.module.split(".")[0]
      fw = _PACKAGE_TO_FRAMEWORK.get(root)
      if fw is not None:
        for alias in node.names:
          full_mod = f"{node.module}.{alias.name}"
          local = alias.asname or alias.name
          resolved_fw = "flax_nnx" if full_mod.startswith("flax.nnx") else fw
          prefixes[local] = (resolved_fw, full_mod)
  return prefixes


def _resolve_framework_call(
  call: ast.Call,
  prefixes: typing.Mapping[str, tuple[str, str]],
) -> tuple[str, str, tuple[str, ...]] | None:
  """Resolve an ``ast.Call`` into ``(framework, canonical_api_path, arg_names)`` if recognized.

  Args:
      call: Candidate ``ast.Call`` node.
      prefixes: Active import alias mapping.

  Returns:
      Tuple of ``(framework_key, qualified_api, arg_names)`` or ``None``.
  """
  dotted = _flatten_ast_attr(call.func)
  if dotted is None or "." not in dotted:
    return None
  parts = dotted.split(".")
  matched: tuple[str, str, str] | None = None
  for split_idx in range(len(parts) - 1, 0, -1):
    head = ".".join(parts[:split_idx])
    tail = ".".join(parts[split_idx:])
    if head in prefixes:
      fw, canon_prefix = prefixes[head]
      matched = (fw, f"{canon_prefix}.{tail}", parts[-1])
      break
  if matched is None:
    return None
  fw_key, full_api, leaf = matched
  if leaf in _COMPARISON_FUNC_LEAVES or leaf in ("array", "asarray", "tensor", "convert_to_tensor", "from_numpy"):
    return None
  arg_names: list[str] = [arg.id if isinstance(arg, ast.Name) else f"arg_{idx}" for idx, arg in enumerate(call.args)]
  arg_names.extend(kw.arg for kw in call.keywords if kw.arg is not None)
  return fw_key, full_api, tuple(arg_names) if arg_names else ("x",)


def _unwrap_conversion_call(
  expr: ast.AST,
  local_calls: typing.Mapping[str, ast.Call],
) -> ast.Call | None:
  """Unwrap variable references or ``np.asarray(...)`` / ``.numpy()`` wrappers to the underlying ``ast.Call``.

  Args:
      expr: Comparison operand AST node.
      local_calls: Mapping from local variable names to assigned ``ast.Call`` expressions.

  Returns:
      Underlying framework ``ast.Call`` if found, otherwise ``None``.
  """
  if isinstance(expr, ast.Name):
    return local_calls.get(expr.id)
  if isinstance(expr, ast.Call):
    if isinstance(expr.func, ast.Attribute) and expr.func.attr in ("numpy", "detach", "cpu"):
      return _unwrap_conversion_call(expr.func.value, local_calls)
    dotted = _flatten_ast_attr(expr.func) or ""
    leaf = dotted.split(".")[-1]
    if leaf in ("asarray", "array", "asanyarray") and expr.args:
      inner = _unwrap_conversion_call(expr.args[0], local_calls)
      if inner is not None:
        return inner
    return expr
  return None


def _extract_comparison_pairs_from_func(
  fn_node: ast.FunctionDef,
  prefixes: typing.Mapping[str, tuple[str, str]],
) -> list[tuple[tuple[str, str, tuple[str, ...]], tuple[str, str, tuple[str, ...]]]]:
  """Extract verified cross-framework call pairs from a single test function AST.

  Args:
      fn_node: Parsed ``ast.FunctionDef`` node.
      prefixes: File-level import prefix mapping.

  Returns:
      List of paired ``((fw_a, api_a, args_a), (fw_b, api_b, args_b))`` tuples.
  """
  local_calls: dict[str, ast.Call] = {}
  pairs: list[tuple[tuple[str, str, tuple[str, ...]], tuple[str, str, tuple[str, ...]]]] = []

  for stmt in ast.walk(fn_node):
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
      unwrapped = _unwrap_conversion_call(stmt.value, local_calls)
      if unwrapped is not None:
        local_calls[stmt.targets[0].id] = unwrapped

  for node in ast.walk(fn_node):
    lhs_expr: ast.AST | None = None
    rhs_expr: ast.AST | None = None
    if isinstance(node, ast.Call):
      dotted = _flatten_ast_attr(node.func) or ""
      if dotted.split(".")[-1] in _COMPARISON_FUNC_LEAVES and len(node.args) >= 2:
        lhs_expr, rhs_expr = node.args[0], node.args[1]
    elif isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare) and len(node.test.comparators) == 1:
      lhs_expr, rhs_expr = node.test.left, node.test.comparators[0]

    if lhs_expr is not None and rhs_expr is not None:
      lhs_call = _unwrap_conversion_call(lhs_expr, local_calls)
      rhs_call = _unwrap_conversion_call(rhs_expr, local_calls)
      if lhs_call is not None and rhs_call is not None:
        res_a = _resolve_framework_call(lhs_call, prefixes)
        res_b = _resolve_framework_call(rhs_call, prefixes)
        if res_a is not None and res_b is not None and res_a[0] != res_b[0]:
          pairs.append((res_a, res_b))
  return pairs


def harvest_mappings_from_paths(target_path: Path) -> list[HarvestedMapping]:
  """Scan a Python test file or directory and harvest cross-framework ODL mappings.

  Args:
      target_path: File or directory containing manual Python test files.

  Returns:
      Sorted list of deduplicated ``HarvestedMapping`` records.
  """
  py_files = [target_path] if target_path.is_file() else sorted(target_path.rglob("*.py"))
  grouped_variants: dict[str, dict[str, str]] = {}
  grouped_args: dict[str, tuple[str, ...]] = {}

  for py_file in py_files:
    try:
      source = py_file.read_text(encoding="utf-8")
      tree = ast.parse(source, filename=str(py_file))
    except (OSError, UnicodeError, SyntaxError):
      continue
    prefixes = _collect_import_prefixes(tree)
    for node in tree.body:
      if isinstance(node, ast.FunctionDef):
        for (fw_a, api_a, args_a), (fw_b, api_b, _args_b) in _extract_comparison_pairs_from_func(node, prefixes):
          leaf_name = api_a.split(".")[-1]
          op_name = "".join(part.capitalize() for part in leaf_name.split("_") if part) or leaf_name
          bucket = grouped_variants.setdefault(op_name, {})
          bucket[fw_a] = api_a
          bucket[fw_b] = api_b
          grouped_args.setdefault(op_name, args_a)

  return [
    HarvestedMapping(
      operation=op_name,
      std_args=grouped_args.get(op_name, ("x",)),
      variants=tuple(sorted(variants.items())),
    )
    for op_name, variants in sorted(grouped_variants.items())
  ]


def render_harvested_odl_yaml(mappings: typing.Sequence[HarvestedMapping]) -> str:
  """Serialize harvested mappings into a deterministic ODL YAML overlay string.

  Args:
      mappings: Sequence of ``HarvestedMapping`` instances.

  Returns:
      Formatted ODL YAML document string.
  """
  if not mappings:
    return "{}\n"
  lines: list[str] = []
  for item in mappings:
    lines.append(f"{item.operation}:")
    lines.append(f'  description: "Harvested from manual developer tests ({item.operation})."')
    args_flow = ", ".join(f'"{a}"' for a in item.std_args)
    lines.append(f"  std_args: [{args_flow}]")
    lines.append("  variants:")
    for fw, api in item.variants:
      lines.append(f"    {fw}:")
      lines.append(f'      api: "{api}"')
  return "\n".join(lines) + "\n"


def harvest_monadic(
  test_path: str,
  *,
  out_path: Path | None = None,
  dry_run: bool = False,
) -> CompileM[None, int, SwitcherooDomainError]:
  """Execute manual test AST harvesting inside ``CompileM[None, int, SwitcherooDomainError]``.

  Args:
      test_path: Path string to manual developer test file or directory.
      out_path: Optional YAML output path for persisted harvested ODL definitions.
      dry_run: When ``True``, prints harvested ODL YAML without writing files.

  Returns:
      ``CompileM`` yielding exit code ``0`` or failing with ``CliConfigurationFault``.
  """
  root = Path(test_path)
  if not root.exists():
    return CompileM.fail(
      CliConfigurationFault(
        field_name="path",
        detail=f"Harvest path does not exist: {test_path}",
      )
    )

  print(f"Harvesting mappings from manual tests at: {test_path}")
  mappings = harvest_mappings_from_paths(root)
  yaml_overlay = render_harvested_odl_yaml(mappings)

  if dry_run:
    print(f"[dry-run] Discovered {len(mappings)} mapping(s):")
    print(yaml_overlay.rstrip("\n"))
    print("Harvest complete. Dry-run finished without modifying ODL definitions.")
    return CompileM.pure(0)

  if out_path is not None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml_overlay, encoding="utf-8")

  print(f"Harvest complete. Discovered {len(mappings)} mapping(s). ODL definitions updated.")
  return CompileM.pure(0)


def handle_harvest(args: Namespace) -> int:
  """Handle the ``harvest`` CLI command.

  Args:
      args: Parsed CLI ``Namespace`` with ``path`` and optional ``out`` / ``dry_run`` fields.

  Returns:
      Exit code ``0`` on success, ``1`` on failure.
  """
  dry_run = False
  out_path: Path | None = None
  if isinstance(args, _HarvestOptionalFlagsProtocol):
    dry_run = bool(args.dry_run)
    if isinstance(args.out, Path):
      out_path = args.out
    elif isinstance(args.out, str) and args.out:
      out_path = Path(args.out)
  return interpret_cli_compile_m(harvest_monadic(str(args.path), out_path=out_path, dry_run=dry_run))
