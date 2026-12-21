"""Strict type stubs for `ml_ecosystem_snapshots.utils` (v0.0.10)."""

import enum
import types
import typing

import griffe
import pydantic
import typing_extensions
from ml_ecosystem_snapshots.models import JsonValue, ScalarValue

@typing.runtime_checkable
class InspectableCallableProtocol(typing.Protocol):
  """Structural protocol for callable Python runtime targets."""

  def __call__(self, *args: JsonValue, **kwargs: JsonValue) -> JsonValue:
    """Invoke the callable target.

    Args:
        *args: Variadic positional arguments.
        **kwargs: Variadic keyword arguments.

    Returns:
        Result of invocation.
    """

@typing.runtime_checkable
class WrappedTargetProtocol(typing.Protocol):
  """Structural protocol for Python runtime instances with custom string representation."""

  @typing_extensions.override
  def __repr__(self) -> str:
    """Return string representation of the runtime target.

    Returns:
        String representation.
    """

LivePythonTarget: typing_extensions.TypeAlias = (
  types.BuiltinFunctionType
  | types.MethodType
  | types.ModuleType
  | types.EllipsisType
  | type
  | property
  | enum.Enum
  | InspectableCallableProtocol
  | WrappedTargetProtocol
  | tuple[LivePythonTarget, ...]
  | list[LivePythonTarget]
  | set[ScalarValue]
  | frozenset[ScalarValue]
  | dict[str, LivePythonTarget]
  | ScalarValue
)

class DocstringStyle(str, enum.Enum):
  """Canonical docstring convention enumeration.

  Attributes:
      REST: reStructuredText / Sphinx docstring convention.
      GOOGLE: Google-style docstring convention.
      NUMPY: NumPy-style docstring convention.
  """

  REST = "rest"
  GOOGLE = "google"
  NUMPY = "numpy"

class DocstringParamMeta(pydantic.BaseModel):
  """Immutable extracted parameter metadata from a parsed docstring.

  Attributes:
      doc: Extracted parameter description text.
      typ: Optional parameter type string.
      default: Optional parameter default value string.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  doc: str = ...
  typ: str | None = ...
  default: str | None = ...

class DocstringReturnMeta(pydantic.BaseModel):
  """Immutable extracted return metadata from a parsed docstring.

  Attributes:
      doc: Extracted return value description text.
      typ: Optional return type string.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  doc: str = ...
  typ: str | None = ...

class DocstringMetadata(pydantic.BaseModel):
  """Immutable structured metadata extracted from a docstring via Griffe.

  Attributes:
      params: Tuple of `(param_name, DocstringParamMeta)` pairs.
      returns: Optional `DocstringReturnMeta` summary.
      raises: Tuple of raised exception type names.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  params: tuple[tuple[str, DocstringParamMeta], ...] = ...
  returns: DocstringReturnMeta | None = ...
  raises: tuple[str, ...] = ...

  def param_map(self) -> dict[str, DocstringParamMeta]:
    """Return a fresh dictionary copy mapping parameter names to `DocstringParamMeta`.

    Returns:
        Dictionary mapping parameter names to `DocstringParamMeta`.
    """

  def get_param(self, name: str) -> DocstringParamMeta | None:
    """Look up parameter metadata by name.

    Args:
        name: Unqualified parameter name.

    Returns:
        Matching `DocstringParamMeta` if present, else `None`.
    """

  def param_dict(self) -> dict[str, DocstringParamMeta]:
    """Project `params` pairs into a fresh dictionary.

    Returns:
        Dictionary mapping parameter names to `DocstringParamMeta`.
    """

def get_all_members(
  module: types.ModuleType | types.SimpleNamespace | type,
) -> list[tuple[str, LivePythonTarget]]:
  """Safely extract all accessible members from a module or class.

  Args:
      module: Module or class target to inspect.

  Returns:
      List of `(name, member_target)` tuples.
  """

def get_framework_docstring_parser(framework_name: str, docstring: str | None = ...) -> str:
  """Determine the most appropriate docstring parser for a framework.

  Args:
      framework_name: Name of the framework or top-level module.
      docstring: Optional docstring text to inspect for format heuristics.

  Returns:
      Docstring parser style identifier (`'rest'`, `'numpy'`, or `'google'`).
  """

def resolve_griffe_parser(parser_name: str | DocstringStyle) -> griffe.Parser | None:
  """Resolve a parser identifier or `DocstringStyle` into a valid Griffe `Parser` instance.

  Args:
      parser_name: Parser name (`'rest'`, `'sphinx'`, `'google'`, `'numpy'`) or `DocstringStyle`.

  Returns:
      Griffe `Parser` instance or `None`.
  """

def parse_docstring_with_griffe(docstring: str, parser_name: str | None = ...) -> list[griffe.DocstringSection]:
  """Parse a docstring using Griffe with dynamic fallback across conventions.

  Args:
      docstring: Docstring text to parse.
      parser_name: Optional starting parser (`'rest'`, `'google'`, `'numpy'`).

  Returns:
      List of parsed Griffe `DocstringSection` objects.
  """

def strip_sphinx_roles(text: str | None) -> str | None:
  """Strip Sphinx cross-referencing roles from text.

  Args:
      text: Input text containing potential Sphinx roles.

  Returns:
      Cleaned text with Sphinx roles stripped, or `None` if input is `None`.
  """

def extract_griffe_docstring_metadata(docstring: str, parser_name: str | None = ...) -> DocstringMetadata:
  """Extract structured parameters, return types, and exceptions from a docstring.

  Args:
      docstring: Docstring text to parse.
      parser_name: Optional parser name to prioritize.

  Returns:
      Frozen `DocstringMetadata` instance containing `params`, `returns`, and `raises`.
  """

def split_tablegen_list(raw_list_str: str) -> tuple[str, ...]:
  """Split a comma-separated TableGen list while respecting nested brackets, angles, parens, and quotes.

  Args:
      raw_list_str: Content inside outer brackets `[ ... ]`.

  Returns:
      Immutable tuple of trimmed TableGen element strings.
  """

def extract_tablegen_traits(text: str) -> tuple[str, ...]:
  """Extract and parse TableGen traits from a definition or arguments string.

  Args:
      text: TableGen source text containing trait definitions.

  Returns:
      Immutable tuple of parsed trait names with nested parameters preserved.
  """

__all__ = [
  "DocstringMetadata",
  "DocstringParamMeta",
  "DocstringReturnMeta",
  "DocstringStyle",
  "extract_griffe_docstring_metadata",
  "extract_tablegen_traits",
  "get_all_members",
  "get_framework_docstring_parser",
  "parse_docstring_with_griffe",
  "resolve_griffe_parser",
  "split_tablegen_list",
  "strip_sphinx_roles",
]
