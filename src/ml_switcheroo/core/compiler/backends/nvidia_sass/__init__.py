"""NVIDIA_SASS Backend Package.

Contains the backend implementation for synthesizing NVIDIA SASS assembly
from the Logical Graph representation.
"""

from ml_switcheroo.core.compiler.backends.nvidia_sass.backend import NvidiaSassBackend
from ml_switcheroo.core.compiler.backends.nvidia_sass.emitter import NvidiaSassEmitter
from ml_switcheroo.core.compiler.backends.nvidia_sass.synthesizer import NvidiaSassSynthesizer

NVIDIA_SASS_DIALECT_KEY: str = "nvidia_sass"

__all__ = ["NVIDIA_SASS_DIALECT_KEY", "NvidiaSassBackend", "NvidiaSassEmitter", "NvidiaSassSynthesizer"]
