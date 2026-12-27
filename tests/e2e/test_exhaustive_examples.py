"""Test suite verifying transpilation of all examples into all target frameworks."""

from pathlib import Path

import pytest

from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.engine import ASTEngine, ConversionResult
from ml_switcheroo.semantics.manager import SemanticsManager

EXAMPLES_DIR: Path = Path(__file__).parent.parent / "examples"


def _get_example_files() -> list[tuple[str, str]]:
  """Discovers all example files and extracts their source framework.

  Returns:
    List[Tuple[str, str]]: A list of tuples containing the filename and the source framework name.
  """
  result: list[tuple[str, str]] = []
  if not EXAMPLES_DIR.exists():
    return result

  for path in EXAMPLES_DIR.glob("ex*.py"):
    basename = path.name
    parts = basename.split(".")
    if len(parts) >= 3:
      source = parts[-2]
      result.append((basename, source))
  return result


EXAMPLE_FILES: list[tuple[str, str]] = _get_example_files()

TARGETS: list[str] = [
  "torch",
  "jax",
  "mlx",
  "keras",
  "flax_nnx",
  "tensorflow",
  "numpy",
  "paxml",
  "stablehlo",
  "mlir",
  "nvidia_sass",
  "rdna",
  "html",
  "latex_dsl",
  "tikz",
]


@pytest.fixture(scope="module")
def semantics() -> SemanticsManager:
  """Provides a SemanticsManager instance for the tests.

  Returns:
    SemanticsManager: A pre-configured semantics manager.
  """
  return SemanticsManager()


@pytest.mark.parametrize(("filename", "source"), EXAMPLE_FILES)
@pytest.mark.parametrize("target", TARGETS)
def test_exhaustive_example_translation(semantics: SemanticsManager, filename: str, source: str, target: str) -> None:
  """Verifies the transpilation of an example file into a target framework.

  Args:
    semantics (SemanticsManager): The shared semantics manager.
    filename (str): The name of the example file.
    source (str): The source framework extracted from the filename.
    target (str): The target framework to transpile into.
  """
  path: Path = EXAMPLES_DIR / filename
  code: str = path.read_text(encoding="utf-8")
  config = RuntimeConfig(source_framework=source, target_framework=target, strict_mode=False)
  engine = ASTEngine(semantics=semantics, config=config)
  result: ConversionResult = engine.run(code)
  assert result.success is True, f"Failed converting {filename} to {target}: {result.errors}"
  assert all("Escape Hatches Detected" in err for err in result.errors), f"Unexpected errors: {result.errors}"
  assert len(result.code.strip()) >= 1
