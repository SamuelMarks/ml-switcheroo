"""Consensus Engine for Automated Discovery.

Implements the "Cyborg Workflow" consensus algorithm described in the research paper.
It scans API surfaces, normalizes names, and clusters them using Levenshtein distance
to propose candidate standards for the ODL.
"""

import importlib
import inspect
import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING

from ml_ecosystem_snapshots.grounding.engine import compute_levenshtein
from ml_switcheroo_ir import Err, Ok, Result

from ml_switcheroo.enums import InspectedSymbol
from ml_switcheroo.exceptions import SwitcherooError

if TYPE_CHECKING:
  from ml_switcheroo.core.monad import CompileM
  from ml_switcheroo.errors import SwitcherooDomainError


class DiscoveryError(SwitcherooError):
  """Domain error returned when live framework module discovery or import fails."""


logger = logging.getLogger(__name__)


class ConsensusEngine:
  """Execute Consensus Engine for automated API mapping discovery.

  Attributes:
      frameworks: List of framework modules to scan.
      vocabulary: Map of normalized token to original qualified paths.
  """

  def __init__(self, frameworks: list[str]) -> None:
    """Initialize the engine with a list of framework names to scan.

    Args:
        frameworks: List of framework modules (e.g., ['torch', 'jax.numpy']).
    """
    self.frameworks = frameworks
    # Map of normalized token to original qualified paths
    self.vocabulary: dict[str, list[str]] = {}

  def try_ingest_framework(self, fw: str) -> Result[DiscoveryError, Mapping[str, tuple[str, ...]]]:
    """Import `fw`, scan its API surface, and return an immutable vocabulary snapshot or `Err(DiscoveryError)`.

    Args:
        fw: Framework module path to import and scan.

    Returns:
        `Ok(mapping_of_normalized_token_to_paths)` on success, or `Err(DiscoveryError)`.
    """
    try:
      mod = importlib.import_module(fw)
      self._scan_module(mod, fw)
      snapshot: dict[str, tuple[str, ...]] = {k: tuple(v) for k, v in self.vocabulary.items()}
      return Ok(snapshot)
    except ImportError as exc:
      logger.warning(f"Could not import framework '{fw}' for ingestion.")
      return Err(DiscoveryError(f"Could not import framework '{fw}' for ingestion: {exc}"))

  def _ingest_framework(self, fw: str) -> None:
    """Import a single framework module and scan its public API surface.

    Args:
        fw: Framework module path to import and scan.
    """
    self.try_ingest_framework(fw)

  def ingest(self) -> None:
    """Step 1: Scans the API surface of all installed frameworks (Spokes).

    Iterates through the registered frameworks, imports them dynamically,
    and initiates recursive scanning of their public API surfaces.

    Returns:
        None.
    """
    for fw in self.frameworks:
      self._ingest_framework(fw)

  def _scan_module(self, mod: InspectedSymbol, prefix: str, depth: int = 0) -> None:
    """Recursively scans a module's members to populate the vocabulary.

    Inspects all members of the given module. If a member is a function or a class,
    its normalized name is added to the vocabulary mapping with its fully qualified name.
    If a member is a submodule, it recursively scans it up to a limit of depth 2.

    Args:
        mod: The module object to inspect.
        prefix: The fully qualified name prefix for the current module level.
        depth: The current recursion depth (default 0, limited to 2).

    Returns:
        None.
    """
    if depth > 2:  # Limit recursion
      return

    try:
      for name, obj in inspect.getmembers(mod):
        if name.startswith("_"):
          continue

        # Add function/class to vocabulary
        if inspect.isfunction(obj) or inspect.isclass(obj):
          fq_name = f"{prefix}.{name}"
          norm_name = self.normalize(name)
          if norm_name not in self.vocabulary:
            self.vocabulary[norm_name] = []
          self.vocabulary[norm_name].append(fq_name)

        # Recursively scan submodules
        if inspect.ismodule(obj) and obj.__name__.startswith(prefix.split(".")[0]):
          self._scan_module(obj, f"{prefix}.{name}", depth + 1)
    except (ImportError, AttributeError, TypeError, ValueError, OSError, RuntimeError, SwitcherooError) as e:
      logger.debug(f"Error scanning {prefix}: {e}")

  def normalize(self, name: str) -> str:
    """Step 2: Strips framework-specific prefixes/suffixes.

    Normalizes API name by converting it to lowercase, removing common suffixes
    (such as `_loss`, `loss`, `_fn`, `function`) and prefixes (such as `torch_`,
    `tf_`, `jax_`), and removing underscores.

    Args:
        name: Raw API name.

    Returns:
        Normalized token string with common prefixes, suffixes, and underscores removed.
    """
    # Strip common suffixes/prefixes
    name = name.lower()
    suffixes_to_strip = ["_loss", "loss", "_fn", "function"]
    prefixes_to_strip = ["torch_", "tf_", "jax_"]

    for suffix in suffixes_to_strip:
      if name.endswith(suffix):
        name = name[: -len(suffix)]
    for prefix in prefixes_to_strip:
      if name.startswith(prefix):
        name = name[len(prefix) :]

    return name.replace("_", "")

  def compute_similarity(self, s1: str, s2: str) -> float:
    """Compute normalized similarity ratio between two strings using Levenshtein distance.

    Args:
        s1: First string to compare.
        s2: Second string to compare.

    Returns:
        Float similarity score between 0.0 and 1.0.
    """
    max_len = max(len(s1), len(s2))
    if max_len == 0:
      return 1.0
    dist = compute_levenshtein(s1, s2)
    return float(1.0 - (dist / max_len))

  def find_levenshtein_matches(self, token: str, candidates: list[str], threshold: float = 0.8) -> list[str]:
    """Find candidate tokens exceeding the Levenshtein similarity threshold.

    Args:
        token: Target string token.
        candidates: List of candidate tokens to compare against.
        threshold: Minimum similarity threshold (default 0.8).

    Returns:
        List of matching candidate strings sorted by similarity descending.
    """
    scored = []
    for cand in candidates:
      score = self.compute_similarity(token, cand)
      if score >= threshold:
        scored.append((score, cand))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [c for _, c in scored]

  def cluster(self, threshold: float = 0.8) -> dict[str, list[str]]:
    """Step 3: Computes Levenshtein Distance between normalized tokens.

    Tokens that cluster within the similarity threshold are proposed as a Candidate Standard.

    Args:
        threshold: The similarity threshold (default 0.8).

    Returns:
        A dictionary mapping Candidate Standard names to lists of framework paths.
    """
    clusters: dict[str, list[str]] = {}
    processed_tokens: set[str] = set()
    tokens = list(self.vocabulary.keys())

    for token in tokens:
      if token in processed_tokens:
        continue

      matches = self.find_levenshtein_matches(token, tokens, threshold=threshold)

      if not matches:
        continue

      # Propose the shortest token in the cluster as the Standard Name
      standard_name = min(matches, key=len).capitalize()
      clusters.setdefault(standard_name, [])

      for match in matches:
        clusters[standard_name].extend(self.vocabulary[match])
        processed_tokens.add(match)

    return clusters

  def ingest_framework_monadic(
    self,
    fw: str,
  ) -> "CompileM[None, Mapping[str, tuple[str, ...]], SwitcherooDomainError]":
    """Import and scan ``fw`` inside ``CompileM[None, Mapping[str, tuple[str, ...]], SwitcherooDomainError]``.

    Args:
        fw: Framework module path to import and scan.

    Returns:
        ``CompileM`` yielding immutable vocabulary mapping or ``SemanticLookupFault``.
    """
    from ml_switcheroo.core.monad import CompileM
    from ml_switcheroo.errors import SemanticLookupFault

    res = self.try_ingest_framework(fw)
    if isinstance(res, Err):
      return CompileM.fail(SemanticLookupFault(op_or_api=fw, framework=fw, detail=str(res.error)))
    return CompileM.pure(res.value)

  def discover_clusters_monadic(
    self,
    threshold: float = 0.8,
  ) -> "CompileM[None, dict[str, list[str]], SwitcherooDomainError]":
    """Ingest configured frameworks and cluster candidate standards inside ``CompileM``.

    Args:
        threshold: Minimum similarity threshold in ``[0.0, 1.0]``.

    Returns:
        ``CompileM[None, dict[str, list[str]], SwitcherooDomainError]`` emitting warning diagnostics on missing modules.
    """
    from ml_switcheroo.core.diagnostics import Diagnostic, DiagnosticSeverity
    from ml_switcheroo.core.monad import CompileM, DiagnosticLog

    warns: list[Diagnostic] = []
    for fw in self.frameworks:
      res = self.try_ingest_framework(fw)
      if isinstance(res, Err):
        warns.append(Diagnostic(code="DISCOVERY_SKIP", severity=DiagnosticSeverity.WARNING, message=str(res.error)))
      else:
        for norm, paths in res.value.items():
          self.vocabulary.setdefault(norm, []).extend(paths)
    return CompileM.lift_result(Ok(self.cluster(threshold=threshold)), log=DiagnosticLog(diagnostics=tuple(warns)))
