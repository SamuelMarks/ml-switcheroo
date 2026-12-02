"""Meta Command Handlers.

This module provides handlers for introspection and schema export tools,
enabling external agents (like LLMs or IDEs) to understand the
internal data structures of ml-switcheroo.
"""

import json

from ml_switcheroo.core.dsl import OperationDef
from ml_switcheroo.core.monad import CompileM, interpret_cli_compile_m
from ml_switcheroo.errors import SwitcherooDomainError


def schema_monadic() -> CompileM[None, str, SwitcherooDomainError]:
  """Serialize the ``OperationDef`` JSON Schema inside ``CompileM[None, str, SwitcherooDomainError]``.

  Returns:
      ``CompileM`` yielding formatted JSON schema string.
  """
  return CompileM.pure(json.dumps(OperationDef.model_json_schema(), indent=2))


def handle_schema() -> int:
  """Export the Operation Definition Language (ODL) JSON Schema.

  Prints the JSON schema derived from the Pydantic model `OperationDef`
  to standard output. This schema defines the structure required for
  valid YAML inputs to the `define` command.

  Returns:
      int: Exit code (0 for success).

  """

  def _emit(rendered: str) -> int:
    """Print ``rendered`` JSON schema and return ``0``.

    Args:
        rendered: JSON schema string.

    Returns:
        Exit code ``0``.
    """
    print(rendered)
    return 0

  return interpret_cli_compile_m(schema_monadic().map(_emit))
