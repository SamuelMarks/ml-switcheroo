"""Scaffold CLI Handler.

Heuristically scans a new library to generate a skeleton mapping.
"""

import json
from argparse import Namespace

from ml_switcheroo.core.monad import CompileM, interpret_cli_compile_m
from ml_switcheroo.discovery.consensus import ConsensusEngine
from ml_switcheroo.errors import SwitcherooDomainError


def scaffold_monadic(fw_name: str) -> CompileM[None, int, SwitcherooDomainError]:
  """Scaffold a framework skeleton mapping inside ``CompileM[None, int, SwitcherooDomainError]``.

  Args:
      fw_name: Target framework module name to scan and cluster.

  Returns:
      ``CompileM`` yielding exit code ``0``.
  """
  print(f"Scaffolding API mapping for framework: {fw_name}")
  engine = ConsensusEngine([fw_name])
  engine.ingest()
  clusters = engine.cluster(threshold=0.8)

  mappings: list[dict[str, str]] = []
  for std_name, paths in clusters.items():
    if paths:
      mappings.append({"operation": std_name, "api": paths[0]})
  skeleton = {"framework": fw_name, "mappings": mappings}

  out_file = f"{fw_name}_skeleton.json"
  with open(out_file, "w") as f:
    json.dump(skeleton, f, indent=2)

  print(f"Skeleton written to {out_file} (Found {len(clusters)} candidate ops)")
  return CompileM.pure(0)


def handle_scaffold(args: Namespace) -> None:
  """Handle the 'scaffold' CLI command.

  This function orchestrates the process of scaffolding API mappings for a specified
  framework. It initializes the ConsensusEngine, performs ingestion, clusters the discovered
  APIs with a similarity threshold, compiles standard name mappings, and writes the
  resulting skeleton configuration to a JSON file.

  Args:
      args: The namespace object containing parsed command-line arguments.
          Specifically, `args.framework` must contain the string name of the target
          framework to be scaffolded.

  """
  _ = interpret_cli_compile_m(scaffold_monadic(str(args.framework)))
