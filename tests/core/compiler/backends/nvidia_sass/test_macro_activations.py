"""Test suite for macro activations."""

from ml_switcheroo_ir import AttributeValue

from ml_switcheroo.core.compiler.backends.nvidia_sass.macros import expand_gelu, expand_sigmoid, expand_tanh
from ml_switcheroo.core.compiler.frontends.nvidia_sass.analysis import NvidiaSassAnalyzer
from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassComment,
  NvidiaSassInstruction,
  NvidiaSassNode,
  NvidiaSassRegister,
)
from ml_switcheroo.core.compiler.isa.allocator import GenericRegisterAllocator as RegisterAllocator


def test_nvidia_sass_macro_sigmoid() -> None:
  """Verifies that expand_sigmoid generates correct NVIDIA_SASS instructions."""
  allocator = RegisterAllocator(256, lambda x: NvidiaSassRegister(name=f"R{x}"))
  node_id = "sig1"
  metadata: dict[str, AttributeValue] = {}

  nodes: list[NvidiaSassNode] = expand_sigmoid(allocator, node_id, metadata)
  assert len(nodes) > 5

  comments: list[str] = [n.text for n in nodes if isinstance(n, NvidiaSassComment)]
  assert f"BEGIN Sigmoid ({node_id})" in comments

  opcodes: list[str] = [n.opcode for n in nodes if isinstance(n, NvidiaSassInstruction)]
  assert "MUFU.EX2" in opcodes
  assert "MUFU.RCP" in opcodes
  assert "FADD" in opcodes


def test_nvidia_sass_macro_tanh() -> None:
  """Verifies that expand_tanh generates correct NVIDIA_SASS instructions."""
  allocator = RegisterAllocator(256, lambda x: NvidiaSassRegister(name=f"R{x}"))
  node_id = "tanh1"
  metadata: dict[str, AttributeValue] = {}

  nodes: list[NvidiaSassNode] = expand_tanh(allocator, node_id, metadata)
  assert len(nodes) > 2

  comments: list[str] = [n.text for n in nodes if isinstance(n, NvidiaSassComment)]
  assert f"BEGIN Tanh ({node_id})" in comments


def test_nvidia_sass_macro_gelu() -> None:
  """Verifies that expand_gelu generates correct NVIDIA_SASS instructions."""
  allocator = RegisterAllocator(256, lambda x: NvidiaSassRegister(name=f"R{x}"))
  node_id = "gelu1"
  metadata: dict[str, AttributeValue] = {}

  nodes: list[NvidiaSassNode] = expand_gelu(allocator, node_id, metadata)
  assert len(nodes) > 5

  comments: list[str] = [n.text for n in nodes if isinstance(n, NvidiaSassComment)]
  assert f"BEGIN GELU ({node_id})" in comments

  opcodes: list[str] = [n.opcode for n in nodes if isinstance(n, NvidiaSassInstruction)]
  assert "MUFU.EX2" in opcodes
  assert "MUFU.RCP" in opcodes
  assert "FMUL" in opcodes


def test_nvidia_sass_analyzer_activations() -> None:
  """Verifies analyzer handles activations."""
  instructions: list[NvidiaSassInstruction] = []
  assert len(NvidiaSassAnalyzer.analyze_block("Sigmoid", instructions)) == 0
  assert len(NvidiaSassAnalyzer.analyze_block("Tanh", instructions)) == 0
  assert len(NvidiaSassAnalyzer.analyze_block("GELU", instructions)) == 0
