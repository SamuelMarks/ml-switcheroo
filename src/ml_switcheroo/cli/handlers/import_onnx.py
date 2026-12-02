"""Import ONNX Command Handler.

This module implements the `import-onnx` CLI command, which parses official
ONNX Markdown specifications and exports validated ODL YAML files for the
Knowledge Base.
"""

from pathlib import Path

from ml_switcheroo.core.monad import CompileM, interpret_cli_compile_m
from ml_switcheroo.errors import OnnxIngestionFault, SwitcherooDomainError
from ml_switcheroo.importers.onnx_reader import OnnxSpecImporter
from ml_switcheroo.utils.console import log_error, log_info, log_success


def import_onnx_monadic(
  spec_path: Path,
  out_dir: Path | None = None,
  domain: str = "ai.onnx",
  opset_version: int = 21,
) -> CompileM[None, int, SwitcherooDomainError]:
  """Execute ONNX specification import inside ``CompileM[None, int, SwitcherooDomainError]``.

  Args:
      spec_path: Path to the ONNX Markdown specification file.
      out_dir: Optional output directory to write discrete YAML files.
      domain: ONNX operator domain (e.g. ``'ai.onnx'``).
      opset_version: ONNX opset version.

  Returns:
      ``CompileM[None, int, SwitcherooDomainError]`` yielding exit code ``0`` or ``OnnxIngestionFault``.
  """
  if not spec_path.exists():
    return CompileM.fail(
      OnnxIngestionFault(node_name=None, op_type=None, detail=f"Specification file not found: {spec_path}")
    )

  importer = OnnxSpecImporter()
  parsed_ops = importer.parse_file(spec_path)
  if not parsed_ops:
    return CompileM.fail(
      OnnxIngestionFault(node_name=None, op_type=None, detail=f"No valid operators extracted from {spec_path}")
    )

  odl_entries = importer.convert_to_odl(parsed_ops, domain=domain, opset_version=opset_version)
  if out_dir:
    count = importer.export_odl_yamls(odl_entries, out_dir)
    log_success(f"Successfully converted and exported {count} ONNX operators to {out_dir}")
  else:
    log_info(f"Successfully parsed {len(odl_entries)} ONNX operators from {spec_path.name}")
  return CompileM.pure(0)


def handle_import_onnx(
  spec_path: Path,
  out_dir: Path | None = None,
  domain: str = "ai.onnx",
  opset_version: int = 21,
) -> int:
  """Handle the 'import-onnx' command.

  Parses an ONNX specification Markdown file and converts extracted operators
  into Operation Definition Language (ODL) YAML files.

  Args:
      spec_path: Path to the ONNX Markdown specification file (e.g. Operators.md).
      out_dir: Optional output directory to write discrete YAML files.
      domain: ONNX operator domain (e.g. 'ai.onnx', 'ai.onnx.ml').
      opset_version: ONNX opset version (e.g. 21).

  Returns:
      int: 0 on success, 1 on failure.
  """
  return interpret_cli_compile_m(
    import_onnx_monadic(spec_path, out_dir=out_dir, domain=domain, opset_version=opset_version),
    error_logger=log_error,
  )
