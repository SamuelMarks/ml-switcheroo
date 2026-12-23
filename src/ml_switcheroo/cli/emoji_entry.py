#!python
"""PEP 427 Wheel Script Entrypoint for the ``🔄🦘`` CLI Executable.

Installed via ``[tool.hatch.build.targets.wheel.shared-scripts]`` into
``.data/scripts/🔄🦘`` so ``uv >= 0.14.0`` and ``pip`` expose the ``🔄🦘``
command without violating PyPA ``[console_scripts]`` entry-point naming rules.
"""

from __future__ import annotations

import sys

from ml_switcheroo.cli.__main__ import main


def run_emoji_entrypoint(argv: list[str] | None = None) -> int:
  """Invoke the primary ``ml_switcheroo`` CLI ``main`` entrypoint.

  Args:
      argv: Optional command-line argument list forwarded to ``main``.

  Returns:
      Process exit status integer returned by ``main``.
  """
  return main(argv)


if __name__ == "__main__":
  sys.exit(run_emoji_entrypoint())
