"""Convert Command Handler.

This module implements the logic for the `ml_switcheroo convert` command.
It orchestrates:
1. Configuration loading (including external plugin discovery).
2. Semantics initialization.
3. AST transformation via the Engine.
4. Verification harness generation (optional).
5. Output writing and trace logging.
"""

import json
import subprocess
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict
from rich.table import Table

from ml_switcheroo.config import RuntimeConfig, RuntimeConfigOverrides
from ml_switcheroo.core.engine import ASTEngine
from ml_switcheroo.core.engine import ConversionResult as ConversionResult
from ml_switcheroo.core.hooks import load_plugins
from ml_switcheroo.core.monad import CompileM, interpret_cli_compile_m
from ml_switcheroo.errors import CliConfigurationFault, SwitcherooDomainError
from ml_switcheroo.exceptions import MLSwitcherooError
from ml_switcheroo.semantics.manager import SemanticsManager
from ml_switcheroo.testing.harness_generator import HarnessGenerator
from ml_switcheroo.utils.console import console, log_error, log_info, log_success, log_warning


class CliConvertOptions(BaseModel):
  """Typed CLI options bundle for ``handle_convert``.

  Attributes:
      input_path: Path to the source file or directory to convert.
      output_path: Optional destination file or directory path.
      source: Optional source framework override (e.g. ``'torch'``).
      target: Optional target framework override (e.g. ``'jax'``).
      source_flavour: Optional source child flavour override (e.g. ``'flax_nnx'``).
      target_flavour: Optional target child flavour override (e.g. ``'flax_nnx'``).
      verify: Whether to generate and execute a verification harness test immediately.
      strict: Optional strict mode override on the Engine.
      intermediate: Optional intermediate representation format (e.g. ``'mlir'``).
      plugin_settings: Optional dictionary of plugin configuration flags.
      json_trace_path: Optional path to write execution trace JSON.
      enable_sharding: Whether to enable sharding extraction.
      mode: Optional conversion mode (``'preserve_trivia'`` or ``'optimized'``).
      opt_level: Optional optimization level (``'O0'``, ``'O1'``, ``'O2'``, ``'O3'``).
      execution_backend: Optional execution backend (e.g. ``'webgpu'``, ``'wasm_simd'``, ``'cuda'``).
      enable_on_device_execution: Optional flag to execute forward and backward passes on-device.
  """

  model_config = ConfigDict(extra="forbid")

  input_path: Path
  output_path: Path | None = None
  source: str | None = None
  target: str | None = None
  source_flavour: str | None = None
  target_flavour: str | None = None
  verify: bool = False
  strict: bool | None = None
  intermediate: str | bool | None = None
  plugin_settings: dict[str, str | int | float | bool] | None = None
  json_trace_path: Path | None = None
  enable_sharding: bool = False
  mode: str | None = None
  opt_level: str | None = None
  execution_backend: str | None = None
  enable_on_device_execution: bool | None = None


def convert_monadic(options: CliConvertOptions) -> CompileM[None, int, SwitcherooDomainError]:
  """Execute ``convert`` CLI workflow inside ``CompileM[None, int, SwitcherooDomainError]``.

  Args:
      options: Typed ``CliConvertOptions`` bundle describing input/output paths and compiler flags.

  Returns:
      ``CompileM`` yielding exit code ``0`` / ``1`` or failing with ``CliConfigurationFault``.
  """
  input_path = options.input_path
  output_path = options.output_path
  source = options.source
  verify = options.verify
  json_trace_path = options.json_trace_path

  if not input_path.exists():
    return CompileM.fail(CliConfigurationFault(field_name="input_path", detail=f"Input not found: {input_path}"))

  # 1. Infer source from extension if omitted
  if not source and input_path.is_file():
    ext = input_path.suffix.lower()
    ext_map = {".html": "html", ".tex": "latex_dsl", ".mlir": "mlir", ".nvidia_sass": "nvidia_sass", ".s": "rdna"}
    if ext in ext_map:
      source = ext_map[ext]
      log_info(f"Inferred source framework '{source}' from file extension.")

  # 2. Load Configuration (TOML + CLI overrides)
  config = RuntimeConfig.load(
    RuntimeConfigOverrides(
      source=source,
      target=options.target,
      source_flavour=options.source_flavour,
      target_flavour=options.target_flavour,
      strict_mode=options.strict,
      intermediate=options.intermediate if isinstance(options.intermediate, str) else None,
      enable_sharding=options.enable_sharding,
      plugin_settings=options.plugin_settings,
      search_path=input_path if input_path.is_dir() else input_path.parent,
      mode=options.mode,
      opt_level=options.opt_level,
      execution_backend=options.execution_backend,
      enable_on_device_execution=options.enable_on_device_execution,
    )
  )

  # 2. Wire External Plugins
  # If the user defined 'plugin_paths' in pyproject.toml, load them now so hooks are active.
  if config.plugin_paths:
    loaded_count = load_plugins(extra_dirs=config.plugin_paths)
    if loaded_count > 0:
      log_info(f"Loaded {loaded_count} external plugins from configuration.")

  semantics = SemanticsManager()
  batch_results: dict[str, ConversionResult] = {}

  # 3. Process Input (File vs Directory)
  if input_path.is_file():
    result = _convert_single_file(input_path, output_path, semantics, verify, config, json_trace_path)
    batch_results[input_path.name] = result
    if not result.success:
      return CompileM.pure(1)

  elif input_path.is_dir():
    if not output_path:
      return CompileM.fail(
        CliConfigurationFault(
          field_name="output_path", detail="Directory conversion requires --out destination directory."
        )
      )

    py_files = list(input_path.rglob("*.py"))
    if not py_files:
      log_warning(f"No .py files found in {input_path}")
      return CompileM.pure(0)

    log_info(f"Processing {len(py_files)} files from {input_path}...")

    for src_file in py_files:
      rel_path = src_file.relative_to(input_path)
      dest_file = output_path / rel_path

      batch_trace = None
      if json_trace_path:
        batch_trace = (output_path / rel_path).with_suffix(".trace.json")

      result = _convert_single_file(src_file, dest_file, semantics, verify, config, batch_trace)
      batch_results[str(rel_path)] = result

  _print_batch_summary(batch_results)
  return CompileM.pure(0)


def handle_convert(options: CliConvertOptions) -> int:
  """Handle the ``convert`` CLI command execution.

  Orchestrates the loading of configuration, initialization of the semantic
  knowledge base, and the execution of the transpilation engine on files or directories.

  Args:
      options: Typed ``CliConvertOptions`` bundle describing input/output paths and compiler flags.

  Returns:
      int: Exit code (0 for success, 1 for failure).
  """
  return interpret_cli_compile_m(convert_monadic(options), error_logger=log_error)


def _convert_single_file(
  input_path: Path,
  output_path: Path | None,
  semantics: SemanticsManager,
  verify: bool,
  config: RuntimeConfig,
  json_trace_path: Path | None = None,
) -> ConversionResult:
  """Support to execute transpilation logic on a single file.

  Args:
      input_path: Source file path.
      output_path: Destination file path.
      semantics: Loaded Semantics Manager.
      verify: Whether to run verification.
      config: Runtime configuration object.
      json_trace_path: Path to save trace event logs.

  Returns:
      ConversionResult: Result object containing status and code.

  """
  try:
    with open(input_path, "rt", encoding="utf-8") as f:
      code = f.read()
    engine = ASTEngine(semantics, config=config)
    result = engine.run(code)

    if json_trace_path and result.trace_events:
      try:
        json_trace_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_trace_path, "wt", encoding="utf-8") as f:
          json.dump(result.trace_events, f, indent=2)
        log_info(f"Trace saved to [path]{json_trace_path}[/path]")
      except (OSError, TypeError, ValueError, RuntimeError) as e:
        log_error(f"Failed to write trace: {e}")

    if not result.success:
      return result

    effective_out = output_path
    if verify and not effective_out:
      # If verify requested but no output, default to a temp-like name next to source
      effective_out = input_path.with_name(f"{input_path.stem}_converted.py")

    if output_path:
      output_path.parent.mkdir(parents=True, exist_ok=True)
      with open(output_path, "wt", encoding="utf-8") as f:
        f.write(result.code)
      log_success(f"Transpiled: [path]{input_path}[/path] -> [path]{output_path}[/path]")
    else:
      # Print to stdout if no output
      print(result.code)

    if verify and effective_out:
      log_info(f"Verifying {effective_out.name}...")
      harness_gen = HarnessGenerator()
      harness_path = effective_out.parent / f"verify_{effective_out.stem}.py"
      harness_gen.generate(
        source_file=input_path,
        target_file=effective_out,
        output_harness=harness_path,
        source_framework=config.source_framework,
        target_framework=config.target_framework,
      )
      proc = subprocess.run([sys.executable, str(harness_path)], capture_output=True, text=True)
      if proc.returncode == 0:
        print("   ✨ Verification Passed")
      else:
        print(f"   ❌ Verification Failed (See {harness_path})")
        # Attach verification error to result so batch summary sees it
        result.errors.append("Verification Harness Failed")

    return result
  except (OSError, UnicodeError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, MLSwitcherooError) as e:
    log_error(f"Failed to convert {input_path}: {e}")
    return ConversionResult(success=False, errors=[str(e)])


def _print_batch_summary(results: dict[str, ConversionResult]) -> None:
  """Render a summary table of conversion results to the console.

  Args:
      results: Dictionary mapping filenames to conversion results.

  """
  total = len(results)
  successes = sum(1 for r in results.values() if r.success and not r.has_errors)
  failures = sum(1 for r in results.values() if not r.success or r.has_errors)

  if failures == 0:
    log_success(f"Batch Complete: {successes}/{total} files converted perfectly.")
    return

  table = Table(title="Transpilation Report")
  table.add_column("File", style="cyan")
  table.add_column("Status", justify="center")
  table.add_column("Issues", style="red")

  for filename, res in results.items():
    if res.success and not res.has_errors:
      continue
    status = "❌ Failed" if not res.success else "⚠️ Warnings"
    issues = "; ".join(res.errors) if res.errors else "Unknown Error"
    table.add_row(filename, status, issues)

  console.print(table)
  console.print(f"\n[bold]Summary:[/bold] {successes} Passed, {failures} with Issues.")
