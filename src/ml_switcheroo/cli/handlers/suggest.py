"""Suggest Command Handlers.

This module implements the `suggest` command, which generates a context-rich
prompt for Large Language Models (LLMs). The prompt includes:
1.  Introspection data for the requested API (signatures, docstrings).
2.  The ODL JSON Schema structure.
3.  A Few-Shot example of a correct ODL definition.

This output is designed to be piped directly to an LLM to generate valid
Operation Definition Language (YAML) for missing operations.
"""

import contextlib
import importlib
import inspect
import json
import logging
import typing
from pathlib import Path

from ml_switcheroo.core.dsl import OperationDef
from ml_switcheroo.core.monad import CompileM, interpret_cli_compile_m
from ml_switcheroo.discovery.inspector import InspectionObject
from ml_switcheroo.errors import SemanticLookupFault, SwitcherooDomainError
from ml_switcheroo.utils.console import log_error


def suggest_monadic(
  api_path: str,
  out_dir: Path | None = None,
  batch_size: int = 50,
) -> CompileM[None, int, SwitcherooDomainError]:
  """Generate LLM ODL suggestion prompts inside ``CompileM[None, int, SwitcherooDomainError]``.

  Args:
      api_path: Dotted API path or ``module.*`` wildcard.
      out_dir: Optional output directory for batched Markdown files.
      batch_size: Number of operations per prompt batch.

  Returns:
      ``CompileM`` yielding exit code ``0`` or failing with ``SemanticLookupFault``.
  """
  targets: list[tuple[str, dict[str, str]]] = []

  if api_path.endswith(".*"):
    module_name = api_path[:-2]
    try:
      module = importlib.import_module(module_name)
      for name, obj in inspect.getmembers(module):
        if name.startswith("_"):
          continue
        full_path = f"{module_name}.{name}"
        try:
          if inspect.ismodule(obj):
            continue
          info = _extract_metadata(obj)
          targets.append((full_path, info))
        except (ValueError, TypeError, AttributeError, OSError, RuntimeError) as exc:
          logging.getLogger(__name__).debug("Skipping unreadable member %s: %s", full_path, exc)
          continue
    except ImportError as e:
      return CompileM.fail(
        SemanticLookupFault(
          op_or_api=api_path,
          framework=module_name,
          detail=f"Could not import module '{module_name}': {e}",
        )
      )
  else:
    try:
      live_info: dict[str, str] = _inspect_live_object(str(api_path)) or {}
      targets.append((str(api_path), live_info))
    except (ImportError, AttributeError) as e:
      return CompileM.fail(
        SemanticLookupFault(
          op_or_api=str(api_path),
          framework=None,
          detail=f"Could not inspect '{api_path}': {e}. Is the library installed?",
        )
      )

  if not targets:
    return CompileM.fail(
      SemanticLookupFault(
        op_or_api=api_path,
        framework=None,
        detail=f"No valid API targets found for '{api_path}'.",
      )
    )

  targets.sort(key=lambda x: x[0])
  schema = json.dumps(OperationDef.model_json_schema(), indent=2)
  base_name = api_path.replace(".*", "").replace(".", "_")
  source_framework = targets[0][0].split(".")[0]
  header_text = _build_header(schema)
  footer_text = _build_footer(source_framework)
  chunks = [targets[i : i + batch_size] for i in range(0, len(targets), batch_size)]

  if out_dir:
    if not out_dir.exists():
      out_dir.mkdir(parents=True, exist_ok=True)
    for i, chunk in enumerate(chunks):
      content = [header_text]
      for path, info in chunk:
        content.append(_build_target_block(path, info))
      content.append(footer_text)
      filename = out_dir / f"suggest_{base_name}_{i + 1:03d}.md"
      with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(content))
      print(f"Generated {filename}")
  else:
    print(header_text)
    for chunk in chunks:
      for path, info in chunk:
        print(_build_target_block(path, info))
    print(footer_text)

  return CompileM.pure(0)


def handle_suggest(api_path: str, out_dir: Path | None = None, batch_size: int = 50) -> int:
  """Generate an LLM prompt for defining new operations.

  Supports both single API paths (e.g. ``torch.nn.Linear``) and
  module wildcards (e.g. ``jax.numpy.*``).

  Args:
      api_path: The path to inspect. Can be a dotted path to an object
          or a module path ending in ``.*``.
      out_dir: Optional directory to save batched .md files.
      batch_size: Number of operations per batch/file.

  Returns:
      int: Exit code (0 for success, 1 for failure).

  """
  return interpret_cli_compile_m(
    suggest_monadic(api_path, out_dir=out_dir, batch_size=batch_size),
    error_logger=log_error,
  )


def _extract_metadata(
  obj: InspectionObject,
) -> dict[str, str]:
  """Extract signature and docstring from a live object.

  Args:
      obj: The Python object to inspect.

  Returns:
      Dict: Metadata containing 'signature', 'docstring', and 'kind'.

  """
  doc = inspect.getdoc(obj) or "No documentation available."
  kind = "class" if isinstance(obj, type) else "function"
  sig = "Unknown Signature"

  if not inspect.ismodule(obj) and callable(obj):
    # Fallback for C-extensions
    with contextlib.suppress(ValueError, TypeError):
      sig = str(inspect.signature(obj))

  return {
    "signature": sig,
    "docstring": doc,
    "kind": kind,
  }


def _inspect_live_object(api_path: str) -> dict[str, str] | None:
  """Locate and inspects a python object by path.

  Args:
      api_path: Dotted string path (e.g. 'torch.nn.Linear').

  Returns:
      Dict containing 'signature', 'docstring', and 'kind'.

  Raises:
      ImportError: If module cannot be loaded or path format is invalid.
      AttributeError: If the requested symbol is not found on the module.

  """
  if "." not in api_path:
    raise ImportError(f"Invalid path format: {api_path}")

  module_name, obj_name = api_path.rsplit(".", 1)
  module = importlib.import_module(module_name)
  matches = [member for name, member in inspect.getmembers(module) if name == obj_name]
  if not matches:
    raise AttributeError(f"Module '{module_name}' has no attribute '{obj_name}'")

  return _extract_metadata(matches[0])


def _build_header(schema_json: str) -> str:
  """Return the static prompt header with Context and Examples.

  Args:
      schema_json (str): The JSON schema string for OperationDef.

  Returns:
      str: The formatted prompt header.
  """
  return f"""You are an expert AI assistant for the 'ml-switcheroo' transpiler project.
Your task is to generate valid YAML definitions—for: PyTorch, MLX, Keras, TensorFlow (if different from Keras),
Flax NNX (if different from JAX), and Pax (if different from JAX)—using the Operation Definition Language (ODL).

--- OUTPUT FORMAT (JSON SCHEMA) ---
The YAML must conform rigidly to this Pydantic schema:
```json
{schema_json}
```

--- ONE-SHOT EXAMPLE ---
Here is a valid example mapping `torch.abs` to all supported frameworks:
```yml
operation: "Abs"
description: "Calculates the absolute value element-wise."
std_args:
  - name: "x"
    type: "Tensor"
variants:
  torch:
    api: "torch.abs"
  jax:
    api: "jax.numpy.abs"
  flax_nnx:
    api: "jax.numpy.abs" # Flax NNX uses JAX for math
  paxml:
    api: "jax.numpy.abs" # Pax uses JAX for math
  keras:
    api: "keras.ops.abs" # Keras 3 backend-agnostic ops
  tensorflow:
    api: "tf.abs"
  NumPy:
    api: "NumPy.abs"
  mlx:
    api: "mlx.core.abs"
```
"""


def _build_target_block(api_path: str, info: typing.Mapping[str, str]) -> str:
  """Return the descriptive block for a single operation.

  Args:
      api_path (str): The full dotted path to the API object.
      info (Mapping[str, str]): Dictionary containing metadata ('signature', 'docstring', 'kind').

  Returns:
      str: The formatted target operation block.
  """
  op_name = api_path.split(".")[-1]
  newline = "\n"

  return f"""
--- TARGET OPERATION ---
Name: {api_path}
Type: {info["kind"]}
Signature: {op_name}{info["signature"]}

Docstring:

{(newline + ">").join(info["docstring"].split(newline))}
"""


def _build_footer(source_framework: str) -> str:
  """Return the final instructions.

  Args:
      source_framework (str): The name of the source framework (e.g. 'torch', 'jax').

  Returns:
      str: The formatted instructions footer.
  """
  return f"""
--- INSTRUCTIONS ---
1. Analyze the Target Operations listed above.
2. Define the `variants` block mapping the source framework ('{source_framework}') and target frameworks: PyTorch, JAX / Flax NNX, Apple MLX, Keras 3, and TensorFlow.
3. Return ONLY the valid YAML block(s), conforming strictly to the OperationDef JSON Schema, separated by '---' if multiple.
"""
