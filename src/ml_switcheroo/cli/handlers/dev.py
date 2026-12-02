"""CLI handlers for dev module.

Provides handlers for development utilities: Matrix rendering, Doc generation,
and Test generation.
"""

from pathlib import Path

from ml_switcheroo.cli.matrix import CompatibilityMatrix
from ml_switcheroo.core.monad import CompileM, interpret_cli_compile_m
from ml_switcheroo.errors import SwitcherooDomainError
from ml_switcheroo.generated_tests.generator import TestCaseGenerator
from ml_switcheroo.semantics.manager import SemanticsManager
from ml_switcheroo.utils.console import log_info, log_success
from ml_switcheroo.utils.doc_gen import MigrationGuideGenerator


def matrix_monadic() -> CompileM[None, int, SwitcherooDomainError]:
  """Render the compatibility matrix inside ``CompileM[None, int, SwitcherooDomainError]``.

  Returns:
      ``CompileM`` yielding exit code ``0``.
  """
  semantics = SemanticsManager()
  matrix = CompatibilityMatrix(semantics)
  matrix.render()
  return CompileM.pure(0)


def handle_matrix() -> int:
  """Handle 'matrix' command.

  Prints the compatibility table to stdout.

  Returns:
      int: 0 on success.

  """
  return interpret_cli_compile_m(matrix_monadic())


def docs_monadic(source: str, target: str, out_path: Path) -> CompileM[None, int, SwitcherooDomainError]:
  """Generate a migration guide Markdown file inside ``CompileM[None, int, SwitcherooDomainError]``.

  Args:
      source: Source framework key.
      target: Target framework key.
      out_path: Output file path.

  Returns:
      ``CompileM`` yielding exit code ``0``.
  """
  semantics = SemanticsManager()
  log_info(f"Generating comparison: {source} -> {target} at {out_path}...")
  generator = MigrationGuideGenerator(semantics)
  markdown = generator.generate(source, target)
  with open(out_path, "w", encoding="utf-8") as f:
    f.write(markdown)
  log_success(f"Documentation saved to [path]{out_path}[/path]")
  return CompileM.pure(0)


def handle_docs(source: str, target: str, out_path: Path) -> int:
  """Handle 'gen-docs' command.

  Generates a migration guide Markdown file.

  Args:
      source: Source framework key.
      target: Target framework key.
      out_path: Output file path.

  Returns:
      int: 0 on success.

  """
  return interpret_cli_compile_m(docs_monadic(source, target, out_path))


def gen_tests_monadic(out: Path) -> CompileM[None, int, SwitcherooDomainError]:
  """Generate physical test files for known APIs inside ``CompileM[None, int, SwitcherooDomainError]``.

  Args:
      out: Output file path.

  Returns:
      ``CompileM`` yielding exit code ``0``.
  """
  mgr = SemanticsManager()
  semantics = mgr.get_known_apis()
  out.parent.mkdir(parents=True, exist_ok=True)
  gen = TestCaseGenerator(semantics_mgr=mgr)
  gen.generate(semantics, out)
  return CompileM.pure(0)


def handle_gen_tests(out: Path) -> int:
  """Handle 'gen-tests' command.

  Generates physical test files for known APIs.

  Args:
      out: Output file path.

  Returns:
      int: 0 on success.

  """
  return interpret_cli_compile_m(gen_tests_monadic(out))
