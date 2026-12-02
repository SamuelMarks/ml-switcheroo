"""Test suite for `NvidiaSassAdapter` (`ml_switcheroo.frameworks.nvidia_sass`)."""

import typing

from ml_switcheroo_ir import Err
from ml_switcheroo_ir.schema.ghost import SemanticTier
from typing_extensions import override

from ml_switcheroo.frameworks.base import (
  DialectCapabilities,
  InitMode,
  get_checkpointable,
  get_harness_executable,
  require_checkpointable,
)
from ml_switcheroo.frameworks.nvidia_sass import NvidiaSassAdapter
from ml_switcheroo.semantics.schema import PluginTraits


def test_nvidia_sass_adapter_init_and_capabilities() -> None:
  """Verify `NvidiaSassAdapter` metadata, GHOST mode, and empty runtime `DialectCapabilities`."""
  adapter = NvidiaSassAdapter()
  assert adapter.display_name == "NVIDIA SASS"
  assert adapter.ui_priority == 150
  assert adapter.inherits_from is None
  assert adapter._mode == InitMode.GHOST
  assert adapter.capabilities == DialectCapabilities()
  assert get_checkpointable("nvidia_sass") is None
  assert get_harness_executable("nvidia_sass") is None
  assert isinstance(require_checkpointable("nvidia_sass"), Err)


def test_nvidia_sass_properties() -> None:
  """Verify `NvidiaSassAdapter` tiers, traits, definitions, doc URL, and tiered examples."""
  adapter = NvidiaSassAdapter()
  assert SemanticTier.ARRAY_API in adapter.supported_tiers
  assert adapter.structural_traits.module_base is None
  assert isinstance(adapter.plugin_traits, PluginTraits)
  assert isinstance(adapter.definitions, dict)
  assert adapter.specifications == {}
  assert adapter.get_doc_url("api") is None

  examples = adapter.get_tiered_examples()
  assert "tier1_math" in examples
  assert "FADD" in examples["tier1_math"]


def test_nvidia_sass_parse_nvidia_sass_to_graph() -> None:
  """Verify `NvidiaSassAdapter.parse_nvidia_sass_to_graph` across empty, loop, and non-loop kernels."""
  adapter = NvidiaSassAdapter()

  empty_graph = adapter.parse_nvidia_sass_to_graph("// just a comment")
  assert len(empty_graph.nodes) == 0

  code = """
    // comment
    entry:
    MOV R0, R0

    L_LOOP:
    ISETP.LT.AND P1, PT, R0, 0x10, PT
    BRA L_BODY

    L_BODY:
    FFMA R1, R2, R3, R4
    BRA L_LOOP
    """

  graph1 = adapter.parse_nvidia_sass_to_graph(code)
  assert graph1.name == "Model"
  nodes1 = list(graph1.nodes.values())
  assert len(nodes1) == 2
  assert {n.op_type for n in nodes1} == {"LoopControl", "Conv2d"}

  code_no_loop = """
    FFMA R1, R2, R3, R4
    """
  graph2 = adapter.parse_nvidia_sass_to_graph(code_no_loop)
  nodes2 = list(graph2.nodes.values())
  assert len(nodes2) == 1
  assert nodes2[0].op_type == "Linear"


def test_nvidia_sass_parse_bra_single_part() -> None:
  """Test branch line parsing when `BRA ` split returns a single item."""

  class MockLine(str):
    """Mock line string that returns length 1 on `BRA ` split."""

    @override
    def strip(self, chars: str | None = None) -> "MockLine":
      """Return `self` unchanged on `strip`.

      Args:
          chars: Characters to strip.

      Returns:
          Unchanged `MockLine`.
      """
      return self

    @override
    def split(self, sep: str | None = None, maxsplit: typing.SupportsIndex = -1) -> list[str]:
      """Split with special case for `BRA ` delimiter.

      Args:
          sep: Separator string.
          maxsplit: Max splits.

      Returns:
          Split parts list.
      """
      if sep == "BRA ":
        return ["BRA "]
      return super().split(sep, maxsplit)

  class MockSass(str):
    """Mock SASS input string."""

    @override
    def splitlines(self, keepends: bool = False) -> list[str]:
      """Split into lines returning `MockLine`.

      Args:
          keepends: Keep line breaks.

      Returns:
          Single-element list containing `MockLine`.
      """
      return [MockLine("BRA ")]

  adapter = NvidiaSassAdapter()
  graph = adapter.parse_nvidia_sass_to_graph(MockSass())
  assert len(graph.nodes) == 0
