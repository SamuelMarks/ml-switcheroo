"""Test suite for the Registry module."""

import json
import typing
from unittest.mock import MagicMock, patch

from ml_switcheroo.sphinx_ext.registry import scan_registry


def test_scan_registry_else_fallback() -> None:
  """Tests the else fallback when no other candidates are in the priority list."""

  def _impl(mock_get_adapter: MagicMock, mock_priority: MagicMock, mock_avail: MagicMock) -> None:
    """Tests the else fallback when no other candidates are in the priority list.

    Args:
        mock_get_adapter (MagicMock): Mock argument.
        mock_priority (MagicMock): Mock argument.
        mock_avail (MagicMock): Mock argument.
    """
    mock_avail.return_value = ["torch", "custom1", "custom2"]
    mock_priority.return_value = ["torch", "custom1"]

    def get_adapter_side_effect(name: str) -> MagicMock:
      """Effect.

      Args:
          name (str): The name argument.

      Returns:
          MagicMock: A mock adapter.
      """
      adapter: MagicMock = MagicMock()
      adapter.inherits_from = None
      adapter.display_name = name.title()
      adapter.supported_tiers = None
      adapter.get_tiered_examples.return_value = {"example1": f"{name}_code"}
      return adapter

    mock_get_adapter.side_effect = get_adapter_side_effect
    _hierarchy, examples_json, _tier_metadata_json = scan_registry()
    examples = json.loads(examples_json)
    # torch will fall back to custom1 (first candidate)
    assert examples["torch_example1"]["tgtFw"] == "custom1"

  (patch("ml_switcheroo.sphinx_ext.registry.available_frameworks"))(
    (patch("ml_switcheroo.sphinx_ext.registry.get_framework_priority_order"))(
      (patch("ml_switcheroo.sphinx_ext.registry.get_adapter"))(_impl)
    )
  )()


def test_scan_registry() -> None:
  """Scans registry."""

  def _impl(mock_get_adapter: MagicMock, mock_priority: MagicMock, mock_avail: MagicMock) -> None:
    """Scans registry.

    Args:
        mock_get_adapter (MagicMock): Mock argument.
        mock_priority (MagicMock): Mock argument.
        mock_avail (MagicMock): Mock argument.
    """
    mock_avail.return_value = ["torch", "jax", "flax_nnx", "unknown"]
    mock_priority.return_value = ["torch", "jax"]

    def get_adapter_side_effect(name: str) -> MagicMock | None:
      """Effect.

      Args:
          name (str): The name argument.

      Returns:
          Optional[MagicMock]: A mock adapter.
      """
      if name == "torch":
        adapter: MagicMock = MagicMock()
        adapter.inherits_from = None
        adapter.display_name = "PyTorch"
        adapter.supported_tiers = None
        adapter.get_tiered_examples.return_value = {"tier1_math": "torch_math"}
        return adapter
      if name == "jax":
        adapter = MagicMock()
        adapter.inherits_from = None
        adapter.display_name = "JAX"
        tier: MagicMock = MagicMock()
        tier.value = "array"
        adapter.supported_tiers = [tier]
        adapter.get_tiered_examples.return_value = {"tier2_neural": "jax_nn"}
        return adapter
      if name == "flax_nnx":
        adapter = MagicMock()
        adapter.inherits_from = "jax"
        adapter.display_name = "Flax"
        adapter.supported_tiers = None
        adapter.get_tiered_examples.return_value = {"tier1_math": "flax_math"}
        return adapter
      return None

    mock_get_adapter.side_effect = get_adapter_side_effect
    hierarchy, examples_json, tier_metadata_json = scan_registry()
    assert "torch" in hierarchy
    assert "jax" in hierarchy
    assert len(hierarchy["jax"]) == 1
    assert hierarchy["jax"][0]["key"] == "flax_nnx"
    examples = json.loads(examples_json)
    assert "torch_tier1_math" in examples
    assert "jax_tier2_neural" in examples
    assert "flax_nnx_tier1_math" in examples
    assert examples["torch_tier1_math"]["tgtFw"] == "jax"
    tier_metadata = json.loads(tier_metadata_json)
    assert "torch" in tier_metadata
    assert "array" in tier_metadata["jax"]

  (patch("ml_switcheroo.sphinx_ext.registry.available_frameworks"))(
    (patch("ml_switcheroo.sphinx_ext.registry.get_framework_priority_order"))(
      (patch("ml_switcheroo.sphinx_ext.registry.get_adapter"))(_impl)
    )
  )()


def test_scan_registry_extra() -> None:
  """Scans registry extra."""

  def _impl(mock_get_adapter: MagicMock, mock_priority: MagicMock, mock_avail: MagicMock) -> None:
    """Scans registry extra.

    Args:
        mock_get_adapter (MagicMock): Mock argument.
        mock_priority (MagicMock): Mock argument.
        mock_avail (MagicMock): Mock argument.
    """
    mock_avail.return_value = ["unknown"]
    mock_priority.return_value = ["jax"]

    def get_adapter_side_effect(name: str) -> MagicMock | None:
      """Effect.

      Args:
          name (str): The name argument.

      Returns:
          Optional[MagicMock]: A mock adapter.
      """
      if name == "unknown":
        adapter: MagicMock = MagicMock()
        adapter.inherits_from = None
        adapter.display_name = "Unknown"
        adapter.supported_tiers = None
        adapter.get_tiered_examples.return_value = {"tier1_math": "unknown_math", "tier2_neural": "unknown_nn"}
        return adapter
      return None

    mock_get_adapter.side_effect = get_adapter_side_effect
    _hierarchy, examples_json, _tier_metadata_json = scan_registry()
    examples = json.loads(examples_json)
    assert examples["unknown_tier1_math"]["tgtFw"] == "jax"

  (patch("ml_switcheroo.sphinx_ext.registry.available_frameworks"))(
    (patch("ml_switcheroo.sphinx_ext.registry.get_framework_priority_order"))(
      (patch("ml_switcheroo.sphinx_ext.registry.get_adapter"))(_impl)
    )
  )()


def test_scan_registry_no_candidates() -> None:
  """Scans registry no candidates."""

  def _impl(mock_get_adapter: MagicMock, mock_priority: MagicMock, mock_avail: MagicMock) -> None:
    """Scans registry no candidates.

    Args:
        mock_get_adapter (MagicMock): Mock argument.
        mock_priority (MagicMock): Mock argument.
        mock_avail (MagicMock): Mock argument.
    """
    mock_avail.return_value = ["torch"]
    mock_priority.return_value = ["torch"]

    def get_adapter_side_effect(name: str) -> MagicMock | None:
      """Effect.

      Args:
          name (str): The name argument.

      Returns:
          Optional[MagicMock]: A mock adapter.
      """
      if name == "torch":
        adapter: MagicMock = MagicMock()
        adapter.inherits_from = None
        adapter.display_name = "PyTorch"
        adapter.supported_tiers = None
        adapter.get_tiered_examples.return_value = {"tier3_extras": "torch_extras"}
        return adapter
      return None

    mock_get_adapter.side_effect = get_adapter_side_effect
    _hierarchy, examples_json, _tier_metadata_json = scan_registry()
    examples = json.loads(examples_json)
    assert "torch_tier3_extras" in examples
    assert examples["torch_tier3_extras"]["requiredTier"] == "extras"

  (patch("ml_switcheroo.sphinx_ext.registry.available_frameworks"))(
    (patch("ml_switcheroo.sphinx_ext.registry.get_framework_priority_order"))(
      (patch("ml_switcheroo.sphinx_ext.registry.get_adapter"))(_impl)
    )
  )()


def test_scan_registry_else_branch() -> None:
  """Hits the else branch when candidates are not in priorities."""

  def _impl(mock_get_adapter: MagicMock, mock_priority: MagicMock, mock_avail: MagicMock) -> None:
    """Hits the else branch when candidates are not in priorities.

    Args:
        mock_get_adapter (MagicMock): Mock argument.
        mock_priority (MagicMock): Mock argument.
        mock_avail (MagicMock): Mock argument.
    """
    mock_avail.return_value = ["torch", "unknown_fw"]
    mock_priority.return_value = ["torch", "other_fw"]

    def get_adapter_side_effect(name: str) -> MagicMock:
      """Get adapter side effect.

      Args:
          name (str): The name argument.

      Returns:
          MagicMock: A mock adapter.
      """
      adapter: MagicMock = MagicMock()
      adapter.inherits_from = None
      adapter.display_name = name
      adapter.supported_tiers = None
      if name == "torch":
        adapter.get_tiered_examples.return_value = {"tier3_extras": "torch_extras"}
      else:
        adapter.get_tiered_examples.return_value = {"tier3_extras": "unknown_extras"}
      return adapter

    mock_get_adapter.side_effect = get_adapter_side_effect
    _res = scan_registry()
    assert isinstance(_res, tuple)
    assert len(_res) == 3

  (patch("ml_switcheroo.sphinx_ext.registry.available_frameworks"))(
    (patch("ml_switcheroo.sphinx_ext.registry.get_framework_priority_order"))(
      (patch("ml_switcheroo.sphinx_ext.registry.get_adapter"))(_impl)
    )
  )()


def test_scan_registry_rotated_exhaust() -> None:
  """Test rotated loop in scan_registry when candidates are not in rotated slice."""

  def _impl(mock_get_adapter: MagicMock, mock_priority: MagicMock, mock_avail: MagicMock) -> None:
    """Test rotated loop in scan_registry when candidates are not in rotated slice.

    Args:
        mock_get_adapter (MagicMock): Mock adapter getter.
        mock_priority (MagicMock): Mock priority list.
        mock_avail (MagicMock): Mock available frameworks.
    """

    class MockPriorities:
      """Custom priority sequence to test rotated candidate matching."""

      def __iter__(self) -> typing.Iterator[str]:
        """Yield priority items.

        Returns:
            Iterator over priority strings.
        """
        return iter(["torch", "jax"])

      def __contains__(self, item: str) -> bool:
        """Check membership in priorities.

        Args:
            item: Framework name.

        Returns:
            True if item is present.
        """
        return item in ("torch", "jax")

      def index(self, item: str) -> int:
        """Return index of item.

        Args:
            item: Framework name.

        Returns:
            Index integer.
        """
        return ["torch", "jax"].index(item)

      def __getitem__(self, item: "slice[int | None, int | None, int | None]") -> list[str]:
        """Retrieve slice or item.

        Args:
            item: Slice key.

        Returns:
            Unmatched framework list for slices.
        """
        return ["unmatched_fw"]

    mock_avail.return_value = ["torch"]
    mock_priority.return_value = MockPriorities()

    adapter: MagicMock = MagicMock()
    adapter.inherits_from = None
    adapter.display_name = "Torch"
    adapter.supported_tiers = None
    adapter.get_tiered_examples.return_value = {"tier1_math": "torch_math"}
    mock_get_adapter.return_value = adapter

    _hierarchy, examples_json, _tier_metadata_json = scan_registry()
    examples = json.loads(examples_json)
    assert examples["torch_tier1_math"]["tgtFw"] == "target_placeholder"

  (patch("ml_switcheroo.sphinx_ext.registry.available_frameworks"))(
    (patch("ml_switcheroo.sphinx_ext.registry.get_framework_priority_order"))(
      (patch("ml_switcheroo.sphinx_ext.registry.get_adapter"))(_impl)
    )
  )()
