"""Test suite for the Import Errors module."""

import contextlib
import importlib
import warnings
from unittest.mock import patch

with warnings.catch_warnings():
  warnings.simplefilter("ignore", DeprecationWarning)
  for _mod_name in ("flax", "jax", "tensorflow", "torch"):
    with contextlib.suppress(ImportError):
      importlib.import_module(_mod_name)


def test_import_errors_frameworks() -> None:
  """Verify `importlib.reload` handles import errors frameworks as expected."""
  with patch.dict(
    "sys.modules",
    {
      "jax": None,
      "jax.numpy": None,
      "flax": None,
      "flax.nnx": None,
      "mlx": None,
      "mlx.core": None,
      "mlx.nn": None,
      "paxml": None,
      "praxis": None,
      "tensorflow": None,
      "torch": None,
      "torch.nn": None,
      "optax": None,
      "torch.utils.data": None,
    },
  ):
    import ml_switcheroo.frameworks.flax_nnx

    importlib.reload(ml_switcheroo.frameworks.flax_nnx)
    import ml_switcheroo.frameworks.jax

    importlib.reload(ml_switcheroo.frameworks.jax)
    import ml_switcheroo.frameworks.mlx

    importlib.reload(ml_switcheroo.frameworks.mlx)
    import ml_switcheroo.frameworks.paxml

    importlib.reload(ml_switcheroo.frameworks.paxml)
    import ml_switcheroo.frameworks.tensorflow

    importlib.reload(ml_switcheroo.frameworks.tensorflow)
    import ml_switcheroo.frameworks.torch

    importlib.reload(ml_switcheroo.frameworks.torch)

    import ml_switcheroo.frameworks.jax

    a1: ml_switcheroo.frameworks.jax.JaxCoreAdapter = ml_switcheroo.frameworks.jax.JaxCoreAdapter()
    res = a1.convert([1, 2, 3])
  assert res == [1, 2, 3]


def test_direct_snapshot_helpers_in_file_loader_and_consensus() -> None:
  """Verify direct `ml_ecosystem_snapshots` helpers in `file_loader` and `consensus`."""
  from ml_ecosystem_snapshots.grounding.engine import compute_levenshtein
  from ml_ecosystem_snapshots.utils import (
    parse_docstring_with_griffe,
    resolve_griffe_parser,
    strip_sphinx_roles,
  )

  assert strip_sphinx_roles(None) is None
  assert strip_sphinx_roles(":class:`~torch.Tensor`") == "torch.Tensor"
  assert resolve_griffe_parser("google") is not None
  assert isinstance(parse_docstring_with_griffe("Summary.\n\nArgs:\n    x: Value."), list)

  assert compute_levenshtein("a", "ab") == 1
  assert compute_levenshtein("abc", "") == 3
  assert compute_levenshtein("abc", "abd") == 1
