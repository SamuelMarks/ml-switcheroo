"""Shell Completion Script Generator for ml-switcheroo CLI.

This module provides generators for Bash, Zsh, and Fish shell completion
scripts supporting all CLI subcommands, flags, and framework choices.
"""

import sys
import typing

if typing.TYPE_CHECKING:
  from ml_switcheroo.core.monad import CompileM
  from ml_switcheroo.errors import SwitcherooDomainError

_COMMANDS: list[str] = [
  "convert",
  "convert-weights",
  "define",
  "import-onnx",
  "gen-weight-script",
  "matrix",
  "schema",
  "suggest",
  "scaffold",
  "harvest",
  "verified-pipeline",
  "ci",
  "gen-docs",
  "gen-tests",
  "completion",
]

_FRAMEWORKS: list[str] = [
  "torch",
  "jax",
  "flax_nnx",
  "mlx",
  "keras",
  "tensorflow",
  "numpy",
  "nvidia_sass",
  "rdna",
  "mlir",
  "stablehlo",
  "ir",
  "ml_switcheroo_ir",
]


def generate_bash_completion() -> str:
  """Generate Bash completion script for ml-switcheroo.

  Returns:
      A string containing Bash completion shell script.
  """
  cmds = " ".join(_COMMANDS)
  fws = " ".join(_FRAMEWORKS)
  template = [
    "# bash completion for ml_switcheroo",
    "_ml_switcheroo_completion() {",
    "    local cur prev opts commands frameworks",
    "    COMPREPLY=()",
    '    cur="${COMP_WORDS[COMP_CWORD]}"',
    '    prev="${COMP_WORDS[COMP_CWORD-1]}"',
    f'    commands="{cmds}"',
    f'    frameworks="{fws}"',
    "",
    '    case "$prev" in',
    "        --source|--target|--source-flavour|--target-flavour|-s|-t)",
    '            COMPREPLY=( $(compgen -W "$frameworks" -- "$cur") )',
    "            return 0",
    "            ;;",
    "        --intermediate)",
    '            COMPREPLY=( $(compgen -W "ir ml_switcheroo_ir mlir python stablehlo" -- "$cur") )',
    "            return 0",
    "            ;;",
    "        completion)",
    '            COMPREPLY=( $(compgen -W "bash zsh fish" -- "$cur") )',
    "            return 0",
    "            ;;",
    "    esac",
    "",
    '    if [[ "$COMP_CWORD" -eq 1 ]] ; then',
    '        COMPREPLY=( $(compgen -W "$commands --help --version" -- "$cur") )',
    "        return 0",
    "    fi",
    "}",
    "",
    "complete -F _ml_switcheroo_completion ml_switcheroo",
    'complete -F _ml_switcheroo_completion "🔄🦘"',
    "",
  ]
  return chr(10).join(template)


def generate_zsh_completion() -> str:
  """Generate Zsh completion script for ml-switcheroo.

  Returns:
      A string containing Zsh completion shell script.
  """
  cmds = " ".join(f"'{c}:{c} command'" for c in _COMMANDS)
  fws = " ".join(f"'{f}:{f} framework'" for f in _FRAMEWORKS)
  template = [
    "#compdef ml_switcheroo 🔄🦘",
    "",
    "_ml_switcheroo() {",
    "    local -a commands frameworks",
    f"    commands=({cmds})",
    f"    frameworks=({fws})",
    "",
    "    _arguments -C ",
    "        '1: :->command' ",
    "        '*: :->args'",
    "",
    "    case $state in",
    "        command)",
    "            _describe -t commands 'ml_switcheroo command' commands",
    "            ;;",
    "        args)",
    "            case $words[2] in",
    "                convert)",
    "                    _arguments ",
    "                        '--source[Source framework]:framework:($frameworks)' ",
    "                        '--target[Target framework]:framework:($frameworks)' ",
    "                        '--source-flavour[Source flavour]:framework:($frameworks)' ",
    "                        '--target-flavour[Target flavour]:framework:($frameworks)' ",
    "                        '--intermediate[Intermediate dialect]:dialect:(ir ml_switcheroo_ir mlir python stablehlo)'",
    "                    ;;",
    "                gen-weight-script)",
    "                    _arguments ",
    "                        '--source[Source framework]:framework:($frameworks)' ",
    "                        '--target[Target framework]:framework:($frameworks)' ",
    "                        '--out[Output script path]:file:_files'",
    "                    ;;",
    "                completion)",
    "                    _values 'shell' bash zsh fish",
    "                    ;;",
    "            esac",
    "            ;;",
    "    esac",
    "}",
    "",
    '_ml_switcheroo "$@"',
    "",
  ]
  return chr(10).join(template)


def generate_fish_completion() -> str:
  """Generate Fish completion script for ml-switcheroo.

  Returns:
      A string containing Fish completion shell script.
  """
  lines = [
    "# Fish completion for ml_switcheroo",
    "complete -c ml_switcheroo -f",
    "complete -c '🔄🦘' -f",
  ]
  for cmd in _COMMANDS:
    lines.append(f"complete -c ml_switcheroo -n '__fish_use_subcommand' -a '{cmd}' -d '{cmd} subcommand'")
    lines.append(f"complete -c '🔄🦘' -n '__fish_use_subcommand' -a '{cmd}' -d '{cmd} subcommand'")

  for fw in _FRAMEWORKS:
    lines.append(f"complete -c ml_switcheroo -l source -a '{fw}' -d '{fw} framework'")
    lines.append(f"complete -c ml_switcheroo -l target -a '{fw}' -d '{fw} framework'")

  lines.append(
    "complete -c ml_switcheroo -n '__fish_seen_subcommand_from gen-weight-script' -l out -r -d 'Output script path'"
  )
  lines.append("complete -c ml_switcheroo -n '__fish_seen_subcommand_from completion' -a 'bash zsh fish'")
  lines.append("")
  return chr(10).join(lines)


def completion_monadic(shell: str) -> "CompileM[None, str, SwitcherooDomainError]":
  """Resolve shell completion script inside ``CompileM[None, str, SwitcherooDomainError]``.

  Args:
      shell: Target shell identifier (``'bash'``, ``'zsh'``, or ``'fish'``).

  Returns:
      ``CompileM`` yielding completion script string or failing with ``CliConfigurationFault``.
  """
  from ml_switcheroo.core.monad import CompileM
  from ml_switcheroo.errors import CliConfigurationFault

  clean_shell = shell.lower().strip()
  if clean_shell == "bash":
    return CompileM.pure(generate_bash_completion())
  if clean_shell == "zsh":
    return CompileM.pure(generate_zsh_completion())
  if clean_shell == "fish":
    return CompileM.pure(generate_fish_completion())
  return CompileM.fail(
    CliConfigurationFault(
      field_name="shell",
      detail=f"Unsupported shell '{shell}'. Supported shells: bash, zsh, fish",
    )
  )


def handle_completion(shell: str) -> int:
  """Handle the 'completion' CLI command.

  Args:
      shell: Target shell ('bash', 'zsh', 'fish').

  Returns:
      int: 0 on success, 1 on invalid shell choice.
  """
  from ml_switcheroo.core.monad import interpret_cli_compile_m

  def _write_stdout(script: str) -> int:
    """Write ``script`` to ``sys.stdout`` and return exit code ``0``.

    Args:
        script: Rendered shell completion script.

    Returns:
        Exit code ``0``.
    """
    sys.stdout.write(script)
    return 0

  return interpret_cli_compile_m(
    completion_monadic(shell).map(_write_stdout),
    error_logger=lambda msg: _write_stderr_line(msg),
  )


def _write_stderr_line(msg: str) -> None:
  """Write ``msg`` with trailing newline to ``sys.stderr``.

  Args:
      msg: Formatted error line.
  """
  sys.stderr.write(msg + chr(10))
