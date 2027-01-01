"""Sphinx configuration for ml-switcheroo documentation."""

import importlib
import inspect
import os
import sys
import types
import typing
import warnings
from datetime import datetime

InspectableTarget: typing.TypeAlias = (
  types.ModuleType
  | type
  | types.MethodType
  | types.FunctionType
  | types.BuiltinFunctionType
  | types.MethodDescriptorType
  | types.CodeType
  | types.FrameType
  | types.TracebackType
)


@typing.runtime_checkable
class _WrappedProtocol(typing.Protocol):
  """Protocol for decorated objects exposing `__wrapped__`."""

  __wrapped__: InspectableTarget


def _is_inspectable(
  obj: InspectableTarget | property | str | int | float | bool | None,
) -> typing.TypeGuard[InspectableTarget]:
  """Check if `obj` can be passed to `inspect.getsourcefile` and `inspect.getsourcelines`.

  Args:
      obj: Candidate object.

  Returns:
      True if non-None and not a scalar primitive or property descriptor.
  """
  return obj is not None and not isinstance(obj, (str, int, float, bool, property))


# -- Warning Suppression -----------------------------------------------------
# Silence common upstream warnings in dependencies during doc generation
# Suppress Keras TF2ONNX np.object warning
warnings.filterwarnings("ignore", category=FutureWarning, module="keras.src.export.tf2onnx_lib")

# -- Path setup --------------------------------------------------------------
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.dirname(__file__)), "src")))


def _load_package_version() -> str:
  """Load `ml_switcheroo.__version__` after configuring `sys.path`.

  Returns:
      Package version string.
  """
  from ml_switcheroo import __version__

  return __version__


_pkg_version = _load_package_version()

# -- Project information -----------------------------------------------------
project = "ml-switcheroo"
author = "Samuel Marks"
copyright = f"{datetime.now().year}, {author}"
version = _pkg_version
release = version

# -- General configuration ---------------------------------------------------
extensions = [
  "sphinx.ext.autodoc",
  "sphinx.ext.napoleon",
  "sphinx.ext.linkcode",
  "sphinxcontrib.autodoc_pydantic",
  "myst_parser",
  "sphinx_immaterial",
  "ml_switcheroo.sphinx_ext",
]

# -- Warning Suppression -----------------------------------------------------
# Silence autoapi import resolution warnings (static analysis noise)
suppress_warnings = ["autoapi.python_import_resolution"]
if os.environ.get("BUILD_ALL_DOCS") == "1":
  extensions.append("autoapi.extension")
else:
  suppress_warnings.extend(["toc.not_readable", "search.index"])

# -- AutoAPI Configuration ---------------------------------------------------
autoapi_dirs = ["../src/ml_switcheroo"]
autoapi_type = "python"
autoapi_root = "api"
autoapi_options = [
  "members",
  "undoc-members",
  "show-inheritance",
  "show-module-summary",
  "special-members",
]
# Strict ignore patterns
autoapi_ignore = ["*migrations*", "*/tests/*", "*test_*.py", "*/sphinx_ext/*"]

# -- MyST Parser Configuration -----------------------------------------------
myst_enable_extensions = [
  "amsmath",
  "colon_fence",
  "deflist",
  "dollarmath",
  "fieldlist",
  "html_admonition",
  "html_image",
  "linkify",
  "replacements",
  "smartquotes",
  "tasklist",
]
myst_heading_anchors = 3

# VITAL: This tells MyST to convert ```mermaid blocks into the \
# '.. mermaid::' directive provided by ml_switcheroo.sphinx_ext
myst_fence_as_directive = ["mermaid"]

# -- Theme Configuration (sphinx-immaterial) ---------------------------------
html_theme = "sphinx_immaterial"
html_title = "ml-switcheroo"
html_short_title = "switcheroo"

html_theme_options = {
  "repo_url": "https://github.com/SamuelMarks/ml-switcheroo",
  "repo_name": "ml-switcheroo",
  "font": {
    "text": "Roboto",
    "code": "JetBrains Mono",
  },
  "icon": {
    "repo": "fontawesome/brands/github",
  },
  "features": [
    "content.code.copy",
    "navigation.sections",
    "navigation.top",
    "search.share",
    "search.highlight",
    "toc.follow",
  ],
  "globaltoc_collapse": True,
  "palette": [
    {
      "media": "(prefers-color-scheme: light)",
      "scheme": "default",
      "primary": "blue",
      "accent": "light-blue",
      "toggle": {
        "icon": "material/brightness-7",
        "name": "Switch to dark mode",
      },
    },
    {
      "media": "(prefers-color-scheme: dark)",
      "scheme": "slate",
      "primary": "blue",
      "accent": "light-blue",
      "toggle": {
        "icon": "material/brightness-4",
        "name": "Switch to light mode",
      },
    },
  ],
}

html_static_path = ["_static"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
if os.environ.get("BUILD_ALL_DOCS") != "1":
  exclude_patterns.extend(
    [
      "ARCHITECTURE.md",
      "EXTENDING.md",
      "EXTENDING_WITH_DSL.md",
      "IDEAS.md",
      "INTERNALS.md",
      "MAINTENANCE.md",
      "README.md",
      "STATIC_ANALYSIS_LIMITS.md",
    ]
  )


def _resolve_target_module(module_name: str) -> types.ModuleType | None:
  """Retrieve or dynamically import ``module_name`` for source introspection.

  Args:
      module_name: Dotted Python module path.

  Returns:
      Loaded ``ModuleType`` instance, or ``None`` if unavailable.
  """
  if module_name in sys.modules:
    return sys.modules[module_name]
  try:
    return importlib.import_module(module_name)
  except (ImportError, SyntaxError, ValueError, TypeError, OSError, RuntimeError):
    return None


# -- Linkcode Resolution Logic -----------------------------------------------
def linkcode_resolve(domain: str, info: dict[str, str]) -> str | None:
  """Determine a GitHub URL for the given Python object.

  Required by sphinx.ext.linkcode to generate [source] links.

  Args:
      domain: The Sphinx domain (e.g., 'py').
      info: Dictionary with 'module' and 'fullname' keys.

  Returns:
      The URL as a string, or None if it cannot be resolved.
  """
  if domain != "py" or not info["module"]:
    return None

  mod = _resolve_target_module(info["module"])
  if not mod:
    return None

  # Traverse attributes to find the object
  obj: InspectableTarget | property | str | int | float | bool | None = mod

  for part in info["fullname"].split("."):
    members = dict(inspect.getmembers(obj))
    if part not in members:
      return None
    obj = members[part]

  # Unwrap decorators if needed
  while isinstance(obj, _WrappedProtocol):
    obj = obj.__wrapped__

  # Introspect source file and lines
  if not _is_inspectable(obj):
    return None
  try:
    fn = inspect.getsourcefile(obj)
    source, lineno = inspect.getsourcelines(obj)
  except (TypeError, OSError):
    return None

  if not fn:
    return None

  # Get relative path to repo root
  root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

  try:
    rel_path = os.path.relpath(fn, start=root_path)
  except ValueError:
    return None

  # Ignore if file is outside repo (e.g. system installs or site-packages)
  if rel_path.startswith(".."):
    return None

  end_lineno = lineno + len(source) - 1

  # Construct GitHub URL (assuming master branch)
  return f"https://github.com/SamuelMarks/ml-switcheroo/blob/master/{rel_path}#L{lineno}-L{end_lineno}"


napoleon_use_ivar = False
napoleon_use_rtype = False
napoleon_custom_sections: list[tuple[str, str]] = [("Attributes", "params_style")]
suppress_warnings.append("config.cache")
