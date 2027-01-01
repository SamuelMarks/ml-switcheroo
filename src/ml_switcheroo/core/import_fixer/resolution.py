"""Import Resolution Logic.

This module centralizes the decision-making process for imports. It allows the current
codebase to be analyzed *before* transformation commits to determine imports.
"""

import typing

import libcst as cst
import pydantic
from typing_extensions import override

from ml_switcheroo.core.scanners import SimpleNameScanner, get_full_name
from ml_switcheroo.semantics.manager import SemanticsManager


class ImportReq(pydantic.BaseModel):
  """Represent a normalized import requirement.

  Can represent `import module as alias` or `from module import sub as alias`.

  Attributes:
      module: The module (`str`).
      subcomponent: The subcomponent (`str | None`).
      alias: The alias (`str | None`).
  """

  model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

  module: str
  subcomponent: str | None = None
  alias: str | None = None

  def __init__(
    self,
    module: str,
    subcomponent: str | None = None,
    alias: str | None = None,
  ) -> None:
    """Initialize ImportReq.

    Args:
        module: Root module name.
        subcomponent: Optional submodule or imported symbol name.
        alias: Optional local alias name.
    """
    super().__init__(module=module, subcomponent=subcomponent, alias=alias)

  @property
  def signature(self) -> str:
    """Unique signature for deduplication.

    Returns:
        str: Unique import signature string.
    """
    base = self.module
    if self.subcomponent:
      base += f".{self.subcomponent}"

    if self.alias:
      # Check for redundancy
      target = self.subcomponent if self.subcomponent else self.module.split(".")[-1]
      if self.alias != target:
        return f"{base} : {self.alias}"
    return base


class ResolutionPlan(pydantic.BaseModel):
  """Execute strategy for the ImportFixer to execute.

  Attributes:
      required_imports: The required imports (`list[ImportReq]`).
      mappings: The mappings (`dict[str, ImportReq]`).
      path_to_alias: The path to alias (`dict[str, str]`).
      target_framework: Target framework identifier (`str | None`).
  """

  model_config = pydantic.ConfigDict(extra="forbid")

  required_imports: list[ImportReq] = pydantic.Field(default_factory=list)
  mappings: dict[str, ImportReq] = pydantic.Field(default_factory=dict)
  path_to_alias: dict[str, str] = pydantic.Field(default_factory=dict)
  target_framework: str | None = None

  def __init__(
    self,
    required_imports: list[ImportReq] | None = None,
    mappings: dict[str, ImportReq] | None = None,
    path_to_alias: dict[str, str] | None = None,
    target_framework: str | None = None,
  ) -> None:
    """Initialize ResolutionPlan.

    Args:
        required_imports: List of required import specifications.
        mappings: Mapping of source import paths to target ImportReq objects.
        path_to_alias: Mapping of module paths to local alias names.
        target_framework: Optional target framework identifier.
    """
    super().__init__(
      required_imports=required_imports if required_imports is not None else [],
      mappings=mappings if mappings is not None else {},
      path_to_alias=path_to_alias if path_to_alias is not None else {},
      target_framework=target_framework,
    )


class _QualNameScanner(cst.CSTVisitor):
  """Visitor that scans a CST module body for references to a qualified attribute or identifier path."""

  def __init__(
    self,
    target_path: str,
    shadowed_subpaths: typing.AbstractSet[str] = frozenset(),
  ) -> None:
    """Initialize the scanner with the target path to search for.

    Args:
        target_path: The target attribute path to scan for.
        shadowed_subpaths: Longer aliased subpaths (e.g. ``{'torch.nn.functional'}`` when checking ``'torch.nn'``)
            that collapse to a more specific alias and therefore do not count as usages of ``target_path``.
    """
    self.target_path = target_path
    self._shadowed_prefixes: tuple[str, ...] = tuple(f"{p}." for p in shadowed_subpaths if p)
    self.found = False
    self._in_import = False
    self._ignored_name_ids: set[int] = set()
    self._shadowed_attr_ids: set[int] = set()

  @override
  def visit_Import(self, node: cst.Import) -> None:
    """Enter an ``import ...`` declaration scope.

    Args:
        node: The CST Import node.
    """
    self._in_import = True

  @override
  def leave_Import(self, node: cst.Import) -> None:
    """Exit an ``import ...`` declaration scope.

    Args:
        node: The CST Import node.
    """
    self._in_import = False

  @override
  def visit_ImportFrom(self, node: cst.ImportFrom) -> None:
    """Enter a ``from ... import ...`` declaration scope.

    Args:
        node: The CST ImportFrom node.
    """
    self._in_import = True

  @override
  def leave_ImportFrom(self, node: cst.ImportFrom) -> None:
    """Exit a ``from ... import ...`` declaration scope.

    Args:
        node: The CST ImportFrom node.
    """
    self._in_import = False

  @override
  def visit_Arg(self, node: cst.Arg) -> None:
    """Ignore keyword argument labels when matching single-segment names.

    Args:
        node: The CST Arg node.
    """
    if node.keyword is not None:
      self._ignored_name_ids.add(id(node.keyword))

  @override
  def visit_Attribute(self, node: cst.Attribute) -> None:
    """Inspect a CST Attribute node outside import statements to check if its full name matches ``target_path``.

    Args:
        node (cst.Attribute): The CST Attribute node.
    """
    self._ignored_name_ids.add(id(node.attr))
    if self.found or self._in_import or id(node) in self._shadowed_attr_ids:
      return
    try:
      name = get_full_name(node)
      if self._shadowed_prefixes and name.startswith(self._shadowed_prefixes):
        curr: cst.BaseExpression = node
        while isinstance(curr, cst.Attribute):
          self._shadowed_attr_ids.add(id(curr))
          curr = curr.value
        if isinstance(curr, cst.Name):
          self._ignored_name_ids.add(id(curr))
        return
      if name == self.target_path or name.startswith(f"{self.target_path}."):
        self.found = True
    except (AttributeError, TypeError, ValueError):
      pass

  @override
  def visit_Name(self, node: cst.Name) -> None:
    """Inspect a CST Name node outside import statements to check if its identifier matches ``target_path``.

    Args:
        node (cst.Name): The CST Name node.
    """
    if self.found or self._in_import or id(node) in self._ignored_name_ids:
      return
    if node.value == self.target_path:
      self.found = True


def _extract_attribute_root_name(node: cst.Attribute) -> cst.Name | None:
  """Return the leftmost ``cst.Name`` of a pure ``Attribute`` chain, or ``None`` if rooted in a non-name expression.

  Args:
      node: Attribute CST node to unwrap.

  Returns:
      Root ``cst.Name`` node if ``node`` is a pure dotted name chain, otherwise ``None``.
  """
  curr: cst.BaseExpression = node.value
  while isinstance(curr, cst.Attribute):
    curr = curr.value
  return curr if isinstance(curr, cst.Name) else None


class _UnaliasedRootScanner(cst.CSTVisitor):
  """Check whether ``target_root`` is referenced outside ``Attribute`` chains that collapse via ``aliased_paths``."""

  def __init__(self, target_root: str, aliased_paths: typing.AbstractSet[str]) -> None:
    """Initialize the scanner.

    Args:
        target_root: Root package identifier (e.g. ``'jax'``, ``'numpy'``, ``'mlx'``).
        aliased_paths: Dotted module paths that ``AttributeAliasSimplifier`` collapses to local aliases.
    """
    self.target_root = target_root
    self._aliased_Prefixes: tuple[str, ...] = tuple(f"{p}." for p in aliased_paths if p)
    self.found = False
    self._in_import = False
    self._ignored_name_ids: set[int] = set()
    self._collapsed_root_ids: set[int] = set()

  @override
  def visit_Import(self, node: cst.Import) -> None:
    """Enter ``import ...`` declaration scope.

    Args:
        node: CST Import node.
    """
    self._in_import = True

  @override
  def leave_Import(self, node: cst.Import) -> None:
    """Exit ``import ...`` declaration scope.

    Args:
        node: CST Import node.
    """
    self._in_import = False

  @override
  def visit_ImportFrom(self, node: cst.ImportFrom) -> None:
    """Enter ``from ... import ...`` declaration scope.

    Args:
        node: CST ImportFrom node.
    """
    self._in_import = True

  @override
  def leave_ImportFrom(self, node: cst.ImportFrom) -> None:
    """Exit ``from ... import ...`` declaration scope.

    Args:
        node: CST ImportFrom node.
    """
    self._in_import = False

  @override
  def visit_Arg(self, node: cst.Arg) -> None:
    """Ignore keyword argument labels.

    Args:
        node: CST Arg node.
    """
    if node.keyword is not None:
      self._ignored_name_ids.add(id(node.keyword))

  @override
  def visit_Attribute(self, node: cst.Attribute) -> None:
    """Mark root ``cst.Name`` nodes belonging to ``Attribute`` chains that collapse to an alias.

    Args:
        node: CST Attribute node.
    """
    self._ignored_name_ids.add(id(node.attr))
    if self.found or self._in_import or not self._aliased_Prefixes:
      return
    full = get_full_name(node)
    if full and full.startswith(self._aliased_Prefixes):
      root_node = _extract_attribute_root_name(node)
      if root_node is not None:
        self._collapsed_root_ids.add(id(root_node))

  @override
  def visit_Name(self, node: cst.Name) -> None:
    """Record uncollapsed root identifier usage matching ``target_root``.

    Args:
        node: CST Name node.
    """
    if (
      not self._in_import
      and not self.found
      and id(node) not in self._ignored_name_ids
      and id(node) not in self._collapsed_root_ids
      and node.value == self.target_root
    ):
      self.found = True


class ImportResolver:
  """Analyzes a transformed CST module to build an import ``ResolutionPlan``."""

  def __init__(self, semantics: SemanticsManager) -> None:
    """Initialize the resolver with the semantic knowledge base.

    Args:
        semantics (SemanticsManager): The semantics manager to use for resolution.
    """
    self.semantics = semantics

  def resolve(self, tree: cst.Module, target_framework: str) -> ResolutionPlan:
    """Scan ``tree`` and compute required imports and alias mappings for ``target_framework``.

    Args:
        tree (cst.Module): The CST module to scan.
        target_framework (str): The target framework name.

    Returns:
        ResolutionPlan: The planned resolution for imports.
    """
    alias_and_sub_reqs: list[ImportReq] = []
    path_to_alias: dict[str, str] = {}
    mappings: dict[str, ImportReq] = {}

    aliases = self.semantics.get_framework_aliases()
    raw_map = self.semantics.get_import_map(target_framework)

    # Pre-populate path_to_alias so longer aliased subpaths (e.g. 'torch.nn.functional' -> 'F')
    # do not falsely trigger shorter prefix imports (e.g. 'torch.nn' -> 'nn').
    if target_framework in aliases:
      mod_path, alias_name = aliases[target_framework]
      path_to_alias[mod_path] = alias_name
    for tgt_root, tgt_sub, tgt_alias in raw_map.values():
      if tgt_alias:
        full_tgt = f"{tgt_root}.{tgt_sub}" if tgt_sub else tgt_root
        path_to_alias[full_tgt] = tgt_alias

    all_aliased_paths = frozenset(path_to_alias.keys())

    # 1. Framework Alias Check
    if target_framework in aliases:
      mod_path, alias_name = aliases[target_framework]
      shadowed_mod = frozenset(p for p in all_aliased_paths if p.startswith(f"{mod_path}."))
      alias_used = (
        self._is_unaliased_root_used(tree, alias_name, shadowed_mod)
        if alias_name == mod_path
        else self._is_used(tree, alias_name)
      )
      if alias_used or self._is_path_used(tree, mod_path, shadowed_mod):
        alias_and_sub_reqs.append(ImportReq(module=mod_path, alias=alias_name))

    # 2. Import Map (Submodules)
    for src_path, (tgt_root, tgt_sub, tgt_alias) in raw_map.items():
      req = ImportReq(module=tgt_root, subcomponent=tgt_sub, alias=tgt_alias)
      mappings[src_path] = req
      full_target_path = f"{tgt_root}.{tgt_sub}" if tgt_sub else tgt_root
      shadowed_sub = frozenset(p for p in all_aliased_paths if p.startswith(f"{full_target_path}."))

      if tgt_alias:
        alias_used = (
          self._is_unaliased_root_used(tree, tgt_alias, shadowed_sub)
          if tgt_alias == full_target_path
          else self._is_used(tree, tgt_alias)
        )
        is_target_used = alias_used or self._is_path_used(tree, full_target_path, shadowed_sub)
      elif tgt_sub:
        is_target_used = self._is_used(tree, tgt_sub) or self._is_path_used(tree, full_target_path, shadowed_sub)
      else:
        is_target_used = self._is_path_used(tree, full_target_path, shadowed_sub)

      if is_target_used:
        alias_and_sub_reqs.append(req)

    # 3. Framework Base & Ancestor Root Check (only when referenced outside collapsible alias prefixes)
    candidate_roots: list[str] = [target_framework]
    curr_fw: str | None = target_framework
    for _ in range(5):
      parent_fw = self.semantics._resolve_inheritance(curr_fw) if curr_fw else None
      if not parent_fw or parent_fw in candidate_roots:
        break
      candidate_roots.append(parent_fw)
      curr_fw = parent_fw

    required: list[ImportReq] = [
      ImportReq(module=root_fw)
      for root_fw in candidate_roots
      if self._is_unaliased_root_used(tree, root_fw, all_aliased_paths)
    ]
    required.extend(alias_and_sub_reqs)

    return ResolutionPlan(
      required_imports=_deduplicate(required),
      mappings=mappings,
      path_to_alias=path_to_alias,
      target_framework=target_framework,
    )

  def _is_unaliased_root_used(
    self,
    tree: cst.Module,
    target_root: str,
    aliased_paths: typing.AbstractSet[str],
  ) -> bool:
    """Return whether ``target_root`` is referenced outside ``Attribute`` prefixes in ``aliased_paths``.

    Args:
        tree: CST module to inspect.
        target_root: Root package identifier.
        aliased_paths: Dotted module paths mapped to local aliases.

    Returns:
        ``True`` if ``target_root`` remains referenced after alias collapsing.
    """
    scanner = _UnaliasedRootScanner(target_root, aliased_paths)
    tree.visit(scanner)
    return scanner.found

  def _is_used(self, tree: cst.Module, name: str) -> bool:
    """Check whether a simple identifier ``name`` is referenced anywhere in ``tree``.

    Args:
        tree (cst.Module): The CST module to scan.
        name (str): The name to search for.

    Returns:
        bool: True if the name is used in the module.
    """
    scanner = SimpleNameScanner(name)
    tree.visit(scanner)
    return scanner.found

  def _is_path_used(
    self,
    tree: cst.Module,
    path: str,
    shadowed_subpaths: typing.AbstractSet[str] = frozenset(),
  ) -> bool:
    """Check whether a qualified module or attribute ``path`` is referenced in ``tree``.

    Args:
        tree (cst.Module): The CST module to scan.
        path (str): The path to search for.
        shadowed_subpaths: Optional set of longer aliased subpaths overriding ``path``.

    Returns:
        bool: True if the path is used in the module.
    """
    scanner = _QualNameScanner(path, shadowed_subpaths)
    tree.visit(scanner)
    return scanner.found


def _deduplicate(reqs: list[ImportReq]) -> list[ImportReq]:
  """Deduplicate a list of ``ImportReq`` objects while preserving order.

  Args:
      reqs (List[ImportReq]): The list of import requirements to deduplicate.

  Returns:
      List[ImportReq]: The deduplicated list of import requirements.
  """
  seen = set()
  out = []
  for r in reqs:
    sig = r.signature
    if sig not in seen:
      out.append(r)
      seen.add(sig)
  return out
