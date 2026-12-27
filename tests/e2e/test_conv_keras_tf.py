"""Tests for Keras and TF convolutional layers mappings."""

from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.engine import ASTEngine
from ml_switcheroo.semantics.manager import SemanticsManager


def test_conv2d_keras_positional() -> None:
  """Verify `RuntimeConfig` emits `layers.Conv2D(32, 3)` for conv2d keras positional."""
  code = "import torch.nn as nn\nself.conv = nn.Conv2d(1, 32, 3)"
  config = RuntimeConfig(source_framework="torch", target_framework="keras")
  semantics = SemanticsManager()
  engine = ASTEngine(semantics, config)
  result = engine.run(code)

  assert "layers.Conv2D(filters=32, kernel_size=3)" in result.code


def test_conv2d_tensorflow_positional() -> None:
  """Verify `RuntimeConfig` handles conv2d tensorflow positional as expected."""
  code = "import torch.nn as nn\nself.conv = nn.Conv2d(1, 32, 3)"
  config = RuntimeConfig(source_framework="torch", target_framework="tensorflow")
  semantics = SemanticsManager()
  engine = ASTEngine(semantics, config)
  result = engine.run(code)

  assert "tf.keras.layers.Conv2D(filters=32, kernel_size=3)" in result.code


def test_conv_transpose2d_keras_positional() -> None:
  """Verify `RuntimeConfig` handles conv transpose2d keras positional as expected."""
  code = "import torch.nn as nn\nself.conv = nn.ConvTranspose2d(1, 32, 3)"
  config = RuntimeConfig(source_framework="torch", target_framework="keras")
  semantics = SemanticsManager()
  engine = ASTEngine(semantics, config)
  result = engine.run(code)

  assert "layers.Conv2DTranspose(filters=32, kernel_size=3" in result.code


def test_conv1d_keras_positional() -> None:
  """Verify `RuntimeConfig` emits `layers.Conv1D(1, 32, 3` for conv1d keras positional."""
  code = "import torch.nn as nn\nself.conv = nn.Conv1d(1, 32, 3)"
  config = RuntimeConfig(source_framework="torch", target_framework="keras")
  semantics = SemanticsManager()
  engine = ASTEngine(semantics, config)
  result = engine.run(code)

  assert "layers.Conv1D(1, 32, 3" in result.code


def test_conv3d_tensorflow_positional() -> None:
  """Verify `RuntimeConfig` handles conv3d tensorflow positional as expected."""
  code = "import torch.nn as nn\nself.conv = nn.Conv3d(1, 32, 3)"
  config = RuntimeConfig(source_framework="torch", target_framework="tensorflow")
  semantics = SemanticsManager()
  engine = ASTEngine(semantics, config)
  result = engine.run(code)

  assert "tf.keras.layers.Conv3D(1, 32, 3" in result.code
