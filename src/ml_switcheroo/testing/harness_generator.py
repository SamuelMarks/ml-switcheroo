"""Integration Test Harness Generator.

Generates standalone verification scripts.
Bundles fuzzer logic (including Hypothesis strategies).
"""

import contextlib
import inspect
import json
import textwrap
import typing
from pathlib import Path

import libcst as cst
import pydantic
from typing_extensions import override

# Imports needed for bundling the fuzzer logic
import ml_switcheroo.testing.fuzzer.generators
import ml_switcheroo.testing.fuzzer.heuristics
import ml_switcheroo.testing.fuzzer.parser
import ml_switcheroo.testing.fuzzer.strategies
import ml_switcheroo.testing.fuzzer.type_parser
import ml_switcheroo.testing.fuzzer.utils
from ml_switcheroo.enums import LiveRuntimeValue, OdlSpecValue
from ml_switcheroo.frameworks.base import (
  FrameworkAdapter,
  InheritanceBearing,
  LiveTensorConvertible,
  RegisteredAdapterObject,
  get_adapter,
  get_default_adapter_registry,
  resolve_dialect_capabilities,
)
from ml_switcheroo.testing.fuzzer.core import InputFuzzer
from ml_switcheroo.testing.harness_generator_template import get_harness_skeleton
from ml_switcheroo.testing.signature_extractor import SignatureExtractor
from ml_switcheroo.utils.code_extractor import CodeExtractor


@typing.runtime_checkable
class _HarnessInitBearing(typing.Protocol):
  """Atomic protocol for adapters or test doubles exposing harness setup hooks."""

  @property
  def harness_imports(self) -> list[str]:
    """Return list of harness import statements.

    Returns:
        List of import strings.
    """
    ...

  def get_harness_init_code(self) -> str:
    """Return harness initialization code string.

    Returns:
        Initialization snippet string.
    """
    ...


@typing.runtime_checkable
class _MagicArgsBearing(typing.Protocol):
  """Atomic protocol for adapters or test doubles exposing `declared_magic_args`."""

  @property
  def declared_magic_args(self) -> list[str]:
    """Return list of magic argument names.

    Returns:
        List of magic parameter names.
    """
    ...


@typing.runtime_checkable
class _ToNumpyCodeBearing(typing.Protocol):
  """Atomic protocol for adapters or test doubles exposing `get_to_numpy_code`."""

  def get_to_numpy_code(self) -> str:
    """Return code converting runtime output `obj` to NumPy.

    Returns:
        Conversion Python snippet.
    """
    ...


@typing.runtime_checkable
class _ConvertClassBearing(typing.Protocol):
  """Atomic protocol for adapter classes exposing an unbound `convert` method."""

  def convert(self, data: LiveRuntimeValue) -> LiveRuntimeValue:
    """Convert input runtime data.

    Args:
        data: Input runtime value.

    Returns:
        Converted runtime value.
    """
    ...


class HarnessConfig(pydantic.BaseModel):
  """Typed configuration bundle for ``HarnessInjector``.

  Attributes:
      fuzzer_block: Standalone code block containing fuzzer logic.
      imports_block: Import statements required for the target framework.
      init_helpers_block: Initialization helper code block.
      injection_block: Block containing parameter injection logic.
      to_numpy_block: Logic for converting framework outputs to NumPy arrays.
      source_path: File path of the source framework code.
      target_path: File path of the target framework code.
      source_framework: Name of the source framework (e.g., ``'torch'``).
      target_framework: Name of the target framework (e.g., ``'jax'``).
      hints_json: JSON string mapping ops to standard parameter types.
  """

  model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

  fuzzer_block: str = ""
  imports_block: str = ""
  init_helpers_block: str = ""
  injection_block: str = ""
  to_numpy_block: str = ""
  source_path: str = ""
  target_path: str = ""
  source_framework: str = ""
  target_framework: str = ""
  hints_json: str = "{}"


class HarnessInjector(cst.CSTTransformer):
  """Inject dynamic blocks into the harness skeleton."""

  def __init__(self, config: HarnessConfig) -> None:
    """Initialize the injector with a ``HarnessConfig`` parameter bundle.

    Args:
        config: Typed ``HarnessConfig`` containing code blocks and framework metadata.
    """
    self.config = config
    self.fuzzer_block = config.fuzzer_block
    self.imports_block = config.imports_block
    self.init_helpers_block = config.init_helpers_block
    self.injection_block = config.injection_block
    self.to_numpy_block = config.to_numpy_block
    self.source_path = config.source_path
    self.target_path = config.target_path
    self.source_framework = config.source_framework
    self.target_framework = config.target_framework
    self.hints_json = config.hints_json

  @override
  def leave_Module(self, original_node: cst.Module, updated_node: cst.Module) -> cst.Module:
    """Inject imports, fuzzer, and helpers at the module level.

    Args:
        original_node: The original LibCST Module node.
        updated_node: The updated LibCST Module node after visiting children.

    Returns:
        The modified LibCST Module with injected blocks.
    """
    # Find the index of the first function definition (def to_numpy) to insert before it
    insert_idx = 0
    for i, stmt in enumerate(updated_node.body):
      if isinstance(stmt, cst.FunctionDef) and stmt.name.value == "to_numpy":
        insert_idx = i
        break

    nodes: list[cst.SimpleStatementLine | cst.BaseCompoundStatement] = []
    if self.imports_block.strip():
      nodes.extend(cst.parse_module(self.imports_block).body)
    if self.init_helpers_block.strip():
      nodes.extend(cst.parse_module(self.init_helpers_block).body)
    if self.fuzzer_block.strip():
      nodes.extend(cst.parse_module(self.fuzzer_block).body)

    new_body = list(updated_node.body[:insert_idx]) + nodes + list(updated_node.body[insert_idx:])
    return updated_node.with_changes(body=new_body)

  @override
  def leave_FunctionDef(
    self, original_node: cst.FunctionDef, updated_node: cst.FunctionDef
  ) -> cst.BaseStatement | cst.FlattenSentinel[cst.BaseStatement] | cst.RemovalSentinel:
    """Inject to_numpy logic into the to_numpy function definition.

    Args:
        original_node: The original LibCST FunctionDef node.
        updated_node: The updated LibCST FunctionDef node.

    Returns:
        The modified function node with injected normalization logic,
        or the updated node if no logic is injected.
    """
    if original_node.name.value == "to_numpy":
      if not self.to_numpy_block.strip():
        return updated_node
      parsed_logic = cst.parse_module(self.to_numpy_block).body
      # Find the try-except block
      insert_idx = 1
      new_body = (
        list(updated_node.body.body[:insert_idx]) + list(parsed_logic) + list(updated_node.body.body[insert_idx:])
      )
      return updated_node.with_changes(body=updated_node.body.with_changes(body=new_body))
    return updated_node

  @override
  def leave_If(
    self, original_node: cst.If, updated_node: cst.If
  ) -> cst.BaseStatement | cst.FlattenSentinel[cst.BaseStatement] | cst.RemovalSentinel:
    """Inject the param injection logic replacing the target `if tp not in tgt_inputs: pass`.

    Args:
        original_node: The original LibCST If node.
        updated_node: The updated LibCST If node.

    Returns:
        The modified If node containing the injected parameter logic,
        or the updated node unchanged.
    """
    if isinstance(original_node.test, cst.Comparison) and len(original_node.test.comparisons) == 1:
      comp = original_node.test.comparisons[0]
      if (
        isinstance(comp.operator, cst.NotIn)
        and isinstance(comp.comparator, cst.Name)
        and comp.comparator.value == "tgt_inputs"
      ) and self.injection_block.strip() != "pass":
        parsed = cst.parse_module(self.injection_block).body
        return updated_node.with_changes(body=updated_node.body.with_changes(body=parsed))
    return updated_node

  @override
  def leave_Call(self, original_node: cst.Call, updated_node: cst.Call) -> cst.BaseExpression:
    """Modify the run_verification arguments to use dynamic paths and frameworks.

    Args:
        original_node: The original LibCST Call node.
        updated_node: The updated LibCST Call node.

    Returns:
        The modified Call node with updated keyword arguments,
        or the updated node unchanged.
    """
    if isinstance(original_node.func, cst.Name) and original_node.func.value == "run_verification":
      args = [
        cst.Arg(value=cst.SimpleString(f'r"{self.source_path}"'), keyword=cst.Name("source_path")),
        cst.Arg(value=cst.SimpleString(f'r"{self.target_path}"'), keyword=cst.Name("target_path")),
        cst.Arg(value=cst.SimpleString(f'"{self.source_framework}"'), keyword=cst.Name("source_framework")),
        cst.Arg(value=cst.SimpleString(f'"{self.target_framework}"'), keyword=cst.Name("target_framework")),
        cst.Arg(value=cst.SimpleString(f"r'{self.hints_json}'"), keyword=cst.Name("hints_json_str")),
      ]
      return updated_node.with_changes(args=args)
    return updated_node


class HarnessGenerator:
  """Generate standalone verification scripts tailored to the target framework."""

  def __init__(self) -> None:
    """Initialize the generator instance and its code extractor utility."""
    self.extractor = CodeExtractor()

  def generate(
    self,
    source_file: Path,
    target_file: Path,
    output_harness: Path,
    source_framework: str = "torch",
    target_framework: str = "jax",
    semantics: typing.Mapping[str, typing.Mapping[str, OdlSpecValue]] | None = None,
  ) -> None:
    """Create the verification harness file and writes it to disk.

    Args:
        source_file: Path to the source framework script.
        target_file: Path to the target framework script.
        output_harness: Target Path where the harness script will be saved.
        source_framework: Name of the source framework. Defaults to "torch".
        target_framework: Name of the target framework. Defaults to "jax".
        semantics: Optional dictionary of semantic operator details for parameter types.
    """
    fuzzer_code = self._bundle_fuzzer_dependencies()

    hints_map = {}
    if semantics:
      for op_name, details in semantics.items():
        func_hints = {}
        raw_std_args = details.get("std_args", [])
        std_args_list = raw_std_args if isinstance(raw_std_args, list) else []
        for arg in std_args_list:
          if isinstance(arg, (list, tuple)) and len(arg) == 2:
            func_hints[str(arg[0])] = str(arg[1])
          elif isinstance(arg, dict):
            # Support rich ODL parameter definitions
            name = arg.get("name")
            typ = arg.get("type")
            if isinstance(name, str) and name and isinstance(typ, str) and typ:
              func_hints[name] = typ
        if func_hints:
          hints_map[op_name] = func_hints

    hints_json = json.dumps(hints_map).replace("'", '"')
    adapter_shim = self._generate_adapter_shim()

    fuzzer_block = f"{adapter_shim}\n\n{fuzzer_code}\n\nclass StandaloneFuzzer(InputFuzzer):\n    pass\n"

    imports_block, init_helpers_block, injection_logic_block = self._build_dynamic_init(target_framework)
    to_numpy_block = self._build_result_normalization(source_framework, target_framework)

    skeleton = get_harness_skeleton()
    module = cst.parse_module(skeleton)
    injector = HarnessInjector(
      HarnessConfig(
        fuzzer_block=fuzzer_block,
        imports_block=imports_block,
        init_helpers_block=init_helpers_block,
        injection_block=injection_logic_block,
        to_numpy_block=to_numpy_block,
        source_path=source_file.resolve().as_posix(),
        target_path=target_file.resolve().as_posix(),
        source_framework=source_framework,
        target_framework=target_framework,
        hints_json=hints_json,
      )
    )

    modified_module = module.visit(injector)
    script_content = modified_module.code

    output_harness.parent.mkdir(parents=True, exist_ok=True)
    with open(output_harness, "wt", encoding="utf-8") as f:
      f.write(script_content)

  def _bundle_fuzzer_dependencies(self) -> str:
    """Extract all helper functions required by InputFuzzer.

    Injects Hypothesis and typing imports globally for the bundle.

    Returns:
        A single combined string containing imports, classes, and helper
        functions needed to run the InputFuzzer standalone.
    """
    deps = []

    # Global imports required by the extracted code
    # We must ensure all imports used by strategies.py and core.py types/logic are present
    deps.append("import hypothesis.strategies as st")
    deps.append("import hypothesis.extra.numpy as npst")
    deps.append("import libcst as cst")
    deps.append("import pydantic")
    deps.append("from pydantic import JsonValue")
    deps.append("import re")
    deps.append("import numpy as np")
    deps.append("import dataclasses")
    deps.append("import numpy.typing as npt")
    deps.append("import typing")
    deps.append("from typing_extensions import assert_never")
    deps.append("from ml_switcheroo_ir import RecursiveFold")
    deps.append("NumpyScalar = np.number | np.bool_")
    deps.append("LiveRuntimeValue = object")
    deps.append("RuntimeTensorOrValue = object")
    deps.append("FuzzValue = object")
    deps.append("FuzzConstraints = dict[str, object]")
    deps.append(self.extractor.extract_class(RegisteredAdapterObject))
    deps.append(self.extractor.extract_class(LiveTensorConvertible))

    type_classes = (
      ml_switcheroo.testing.fuzzer.type_parser.ParsedType,
      ml_switcheroo.testing.fuzzer.type_parser.AnyType,
      ml_switcheroo.testing.fuzzer.type_parser.NoneType,
      ml_switcheroo.testing.fuzzer.type_parser.PrimitiveType,
      ml_switcheroo.testing.fuzzer.type_parser.UnionType,
      ml_switcheroo.testing.fuzzer.type_parser.OptionalType,
      ml_switcheroo.testing.fuzzer.type_parser.TupleType,
      ml_switcheroo.testing.fuzzer.type_parser.ListType,
      ml_switcheroo.testing.fuzzer.type_parser.DictType,
      ml_switcheroo.testing.fuzzer.type_parser.TensorType,
      ml_switcheroo.testing.fuzzer.type_parser.CallableType,
    )
    deps.extend(self.extractor.extract_class(type_cls) for type_cls in type_classes)
    deps.append(
      "ParsedTypeExpr = AnyType | NoneType | PrimitiveType | UnionType | OptionalType"
      " | TupleType | ListType | DictType | TensorType | CallableType"
    )
    deps.append("_FoldOutT = typing.TypeVar('_FoldOutT')")
    deps.append(self.extractor.extract_class(ml_switcheroo.testing.fuzzer.type_parser.ParsedTypeAlgebra))

    from types import ModuleType

    def extract_module_functions(module: ModuleType) -> None:
      """Extract and de-indents all top-level functions from the given module.

      Args:
          module: The Python module object to extract functions from.
      """
      funcs = inspect.getmembers(module, inspect.isfunction)
      for _name, func in funcs:
        if func.__module__ == module.__name__:
          try:
            source = inspect.getsource(func)
            deps.append(textwrap.dedent(source))
          except OSError:
            pass

    # Order matters slightly for resolution order of helpers
    extract_module_functions(ml_switcheroo.testing.fuzzer.utils)
    extract_module_functions(ml_switcheroo.testing.fuzzer.strategies)
    extract_module_functions(ml_switcheroo.testing.fuzzer.generators)
    extract_module_functions(ml_switcheroo.testing.fuzzer.heuristics)

    deps.append(self.extractor.extract_class(ml_switcheroo.testing.fuzzer.type_parser.TypeAnnotationParser))
    extract_module_functions(ml_switcheroo.testing.fuzzer.type_parser)
    extract_module_functions(ml_switcheroo.testing.fuzzer.parser)

    fuzzer_class = self.extractor.extract_class(InputFuzzer)

    return "\n\n".join([*deps, fuzzer_class])

  def _build_dynamic_init(self, target_framework: str) -> tuple[str, str, str]:
    """Build initialization helpers and parameter injection logic for the target framework.

    Args:
        target_framework: Name of the target framework.

    Returns:
        A tuple containing:
            - The imports block string.
            - The helper initialization functions block string.
            - The injection logic block string.
    """
    adapter: FrameworkAdapter | RegisteredAdapterObject | None = get_adapter(target_framework)
    if adapter is None:
      return "", "", "pass"

    caps = resolve_dialect_capabilities(adapter)
    harness_init: _HarnessInitBearing | None = (
      caps.harness if caps.harness is not None else (adapter if isinstance(adapter, _HarnessInitBearing) else None)
    )
    if harness_init is None:
      return "", "", "pass"

    imports = harness_init.harness_imports
    imports_str = "\n".join(imports)
    init_code = harness_init.get_harness_init_code()
    helper_name = SignatureExtractor.extract_first_function_name(init_code)
    magic_args = (
      caps.python_imports.declared_magic_args
      if caps.python_imports is not None
      else (adapter.declared_magic_args if isinstance(adapter, _MagicArgsBearing) else [])
    )

    injection_lines = []
    if magic_args and helper_name:
      quoted_args = [f'"{a}"' for a in magic_args]
      list_str = "[" + ", ".join(quoted_args) + "]"
      injection_lines.append("val = None")
      injection_lines.append(f"if tp in {list_str}:")
      injection_lines.append(f"    val = {helper_name}(seed=42)")
      injection_lines.append("if val is not None:")
      injection_lines.append("    tgt_inputs[tp] = val")
    else:
      injection_lines.append("pass")

    final_logic = injection_lines[0]
    for line in injection_lines[1:]:
      final_logic += "\n" + line

    return imports_str, init_code, final_logic

  def _build_result_normalization(self, source_framework: str, target_framework: str) -> str:
    """Aggregate NumPy normalization helper codes for the involved frameworks.

    Args:
        source_framework: Name of the source framework.
        target_framework: Name of the target framework.

    Returns:
        A combined string of normalization functions for converting outputs to NumPy.
    """
    blocks = []
    unique_fws = set([source_framework, target_framework])
    for fw in list(unique_fws):
      fw_adapter: FrameworkAdapter | RegisteredAdapterObject | None = get_adapter(fw)
      parent_fw = fw_adapter.inherits_from if isinstance(fw_adapter, InheritanceBearing) else None
      if isinstance(parent_fw, str):
        unique_fws.add(parent_fw)

    for fw in unique_fws:
      adapter: FrameworkAdapter | RegisteredAdapterObject | None = get_adapter(fw)
      code = None
      if adapter is not None:
        caps = resolve_dialect_capabilities(adapter)
        numpy_witness: _ToNumpyCodeBearing | None = (
          caps.harness if caps.harness is not None else (adapter if isinstance(adapter, _ToNumpyCodeBearing) else None)
        )
        if numpy_witness is not None:
          with contextlib.suppress(TypeError, ValueError, RuntimeError):
            code = numpy_witness.get_to_numpy_code()
      if code:
        blocks.append(f"# Framework: {fw}\n{code}")

    return "\n".join(blocks)

  def _generate_adapter_shim(self) -> str:
    """Generate a standalone mock/shim of get_adapter for the generated harness.

    Returns:
        A string containing a Python function definition that returns a
        generic adapter compatible with registered frameworks.
    """
    shim_lines = [
      "# Shim for missing get_adapter\nimport typing",
      "def get_adapter(framework: str) -> object:",
      "    class GenericAdapter:",
      "        def convert(self, data: object) -> object:",
      "            import logging",
      "            try:",
      "                import numpy as np",
      "                if not isinstance(data, (np.ndarray, np.generic)) and not isinstance(data, (list, tuple)):",
      "                    return data",
      "            except ImportError:",
      "                pass",
      "",
    ]
    adapter_map = get_default_adapter_registry().adapters
    frameworks = sorted(adapter_map.keys())
    first = True
    for fw_name in frameworks:
      adapter_cls: type[FrameworkAdapter] | RegisteredAdapterObject = adapter_map[fw_name]
      if not isinstance(adapter_cls, _ConvertClassBearing):
        continue
      convert_fn = adapter_cls.convert

      try:
        indented_body = self.extractor.extract_function_body(convert_fn, indent=16)
      except (OSError, ValueError, TypeError, cst.ParserSyntaxError):
        continue

      condition_kw = "if" if first else "elif"
      shim_lines.append(f"            {condition_kw} framework == '{fw_name}':")
      shim_lines.append(indented_body)
      first = False

    shim_lines.append("")
    shim_lines.append("            return data")
    shim_lines.append("")
    shim_lines.append("    return GenericAdapter()")
    return "\n".join(shim_lines)
