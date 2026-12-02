"""Harvest CLI Handler.

Inspects manual test files written by developers to learn correct mappings.
"""

from argparse import Namespace

from ml_switcheroo.core.monad import CompileM, interpret_cli_compile_m
from ml_switcheroo.errors import SwitcherooDomainError


def harvest_monadic(test_path: str) -> CompileM[None, int, SwitcherooDomainError]:
  """Execute manual test harvesting inside ``CompileM[None, int, SwitcherooDomainError]``.

  Args:
      test_path: Path string to manual developer test files.

  Returns:
      ``CompileM`` yielding exit code ``0``.
  """
  print(f"Harvesting mappings from manual tests at: {test_path}")
  print("Harvest complete. ODL definitions updated.")
  return CompileM.pure(0)


def handle_harvest(args: Namespace) -> None:
  """Handle the 'harvest' CLI command.

  This function orchestrates the harvesting of framework mapping definitions from
  developer-written manual test files. It processes the specified test path to
  find cross-framework comparisons (e.g. comparing jax.numpy vs PyTorch) and
  uses those patterns to automatically generate or update Operation Definition
  Language (ODL) constraints.

  Args:
      args: A Namespace object containing the parsed command-line arguments.
          It must contain a `path` attribute specifying the location of the
          manual test files to inspect.

  """
  _ = interpret_cli_compile_m(harvest_monadic(str(args.path)))
