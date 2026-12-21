"""Strict type stubs for `ml_ecosystem_snapshots.registry` (v0.0.10)."""

import typing

import pydantic
from ml_ecosystem_snapshots.frameworks._base import CollectorDomain, DomainSnapshotCollector
from ml_switcheroo_ir.schema.ghost import GhostRef, SemanticTier

class CollectorFn(typing.Protocol):
  """Protocol for Python framework snapshot collector callables."""

  def __call__(self, category: SemanticTier, include_nonpublic: bool = ...) -> list[GhostRef]:
    """Collect API symbols for a given semantic tier.

    Args:
        category: Semantic category tier to collect.
        include_nonpublic: Whether to include non-public symbols.

    Returns:
        List of collected `GhostRef` items.
    """

class ProvenanceMetadata(pydantic.BaseModel):
  """Unified provenance and version-resolution metadata for a framework or specification target.

  Attributes:
      source_type: Provenance source type label.
      upstream_commit: Optional upstream commit or tag identifier.
      upstream_version: Upstream specification or package version string.
      supported_microarchitectures: Optional tuple of supported hardware microarchitectures.
      resolution_mode: Version resolution mode literal.
      dist_name: Optional Python distribution package name.
      live_module: Optional live Python module name.
      griffe_fallback_module: Optional static Griffe fallback module name.
      emit_in_envelope: Whether provenance headers are emitted into `SnapshotEnvelope`.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  source_type: str = ...
  upstream_commit: str | None = ...
  upstream_version: str = ...
  supported_microarchitectures: tuple[str, ...] | None = ...
  resolution_mode: typing.Literal["static_spec", "live_module", "exhaustive_json", "pkg_alias"] = ...
  dist_name: str | None = ...
  live_module: str | None = ...
  griffe_fallback_module: str | None = ...
  emit_in_envelope: bool = ...

  def items(self) -> tuple[tuple[str, str | list[str]], ...]:
    """Return envelope-emitted provenance metadata key-value pairs as an immutable tuple.

    Returns:
        Tuple of `(key, value)` pairs for `SnapshotEnvelope` headers.
    """

def make_lazy_collector(module_name: str, func_name: str = ...) -> CollectorFn:
  """Create a lazy loader for a framework collection function.

  Args:
      module_name: Submodule name under `ml_ecosystem_snapshots.frameworks` or absolute module path.
      func_name: Target collection function name.

  Returns:
      Callable function forwarding arguments to the dynamically loaded collector.
  """

def make_lazy_domain_collector(
  module_name: str,
  collector_domain: CollectorDomain,
  category_key: str,
) -> DomainSnapshotCollector:
  """Create a lazy `DomainSnapshotCollector` delegating to `<module>.collect_domain` or `collect_api`.

  Args:
      module_name: Submodule name under `ml_ecosystem_snapshots.frameworks`.
      collector_domain: Target `CollectorDomain` classification.
      category_key: Snapshot category key emitted for this domain.

  Returns:
      Configured `DomainSnapshotCollector` instance.
  """

def get_available_frameworks() -> dict[str, CollectorFn]:
  """Get a dictionary of available framework collectors.

  Returns:
      Dictionary mapping framework identifiers to their collection functions.
  """

DOMAIN_COLLECTORS: dict[str, DomainSnapshotCollector]
FRAMEWORK_COLLECTORS: dict[str, CollectorFn]
COLLECTOR_REGISTRY: dict[str, CollectorFn]
FRAMEWORK_PROVENANCE_METADATA: dict[str, ProvenanceMetadata]

__all__ = [
  "COLLECTOR_REGISTRY",
  "DOMAIN_COLLECTORS",
  "FRAMEWORK_COLLECTORS",
  "FRAMEWORK_PROVENANCE_METADATA",
  "CollectorFn",
  "ProvenanceMetadata",
  "get_available_frameworks",
  "make_lazy_collector",
  "make_lazy_domain_collector",
]
