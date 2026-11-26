"""Canonical Domain Exception Hierarchy for ML Switcheroo."""


class MLSwitcherooError(Exception):
  """Base exception for all ML Switcheroo domain errors."""


SwitcherooError = MLSwitcherooError


class ConfigurationError(MLSwitcherooError):
  """Raised when RuntimeConfig or engine options specify invalid or unsupported settings."""


class UnsupportedCapabilityError(ConfigurationError):
  """Raised when a dialect does not implement a required typeclass capability (e.g., Checkpointable)."""


class CSTValidationError(MLSwitcherooError, TypeError, ValueError):
  """Raised when a Concrete Syntax Tree (CST) node or structure is invalid."""


class TranslationError(MLSwitcherooError):
  """Raised when AST/CST code translation or transpilation fails."""


class TranspilationError(TranslationError):
  """Alias for TranslationError raised during code transpilation."""


class SnapshotLoadError(MLSwitcherooError, ValueError):
  """Raised when loading or validating a framework API snapshot fails."""


class SnapshotGroundingError(SnapshotLoadError):
  """Raised when an operator mapping or variant fails snapshot grounding validation."""


class SemanticsResolutionError(MLSwitcherooError, ValueError):
  """Raised when resolving an abstract operation or framework variant fails."""


class SemanticLoadError(SemanticsResolutionError):
  """Raised when ODL specifications, overlays, or framework configurations fail to load or validate."""


class MacroExpansionError(TranslationError, ValueError):
  """Raised when expanding a declarative macro template fails."""


class PreambleInjectionError(TranslationError, ValueError):
  """Raised when parsing or injecting preamble statements into a CST fails."""


class PluginLoadError(MLSwitcherooError):
  """Raised when dynamically loading or registering a plugin hook fails."""


class PluginExecutionError(TranslationError, RuntimeError):
  """Raised when a plugin hook encounters an unrecoverable transformation error."""


HookExecutionError = PluginExecutionError


class GraphExtractionError(MLSwitcherooError, ValueError):
  """Raised when extracting a LogicalGraph IR from source AST fails."""


class TopologicalSortError(GraphExtractionError, ValueError):
  """Raised when a LogicalGraph contains a cycle or invalid topological ordering."""


class DialectLoweringError(TranslationError, ValueError):
  """Raised when lowering between IR dialects (e.g., MLIR, StableHLO, ISA) fails."""


class FrontendError(TranslationError, ValueError):
  """Raised or returned when a compiler frontend fails to parse, lift, or schema-validate source code."""


class BackendEmissionError(DialectLoweringError):
  """Raised when a compiler backend fails to lower or emit target code."""


class CompilerPassError(MLSwitcherooError, RuntimeError):
  """Raised or returned when a phase-indexed compiler pass or graph evaluator fails."""


class CompilerCodecError(MLSwitcherooError, ValueError):
  """Raised or returned when a bidirectional compiler IR or tensor archive codec fails to decode."""


class SyntaxParseError(MLSwitcherooError, ValueError):
  """Raised when parsing source text into a domain CST fails."""


class IngestionParseError(SyntaxParseError):
  """Raised when source code or intermediate representation fails to parse during ingestion."""


class VerificationExecutionError(MLSwitcherooError, ValueError):
  """Raised when equivalence verification or fuzzing fails during target execution."""


__all__ = [
  "BackendEmissionError",
  "CSTValidationError",
  "CompilerCodecError",
  "CompilerPassError",
  "ConfigurationError",
  "DialectLoweringError",
  "FrontendError",
  "GraphExtractionError",
  "HookExecutionError",
  "IngestionParseError",
  "MLSwitcherooError",
  "MacroExpansionError",
  "PluginExecutionError",
  "PluginLoadError",
  "PreambleInjectionError",
  "SemanticLoadError",
  "SemanticsResolutionError",
  "SnapshotGroundingError",
  "SnapshotLoadError",
  "SwitcherooError",
  "SyntaxParseError",
  "TopologicalSortError",
  "TranslationError",
  "TranspilationError",
  "UnsupportedCapabilityError",
  "VerificationExecutionError",
]
