"""RDNA Backend Package.

Contains the backend implementation for synthesizing AMD RDNA assembly
from the Logical Graph representation.
"""

from ml_switcheroo.core.compiler.backends.rdna.emitter import RdnaEmitter
from ml_switcheroo.core.compiler.backends.rdna.synthesizer import RdnaBackend, RdnaSynthesizer

RDNA_DIALECT_KEY: str = "rdna"

__all__ = ["RDNA_DIALECT_KEY", "RdnaBackend", "RdnaEmitter", "RdnaSynthesizer"]
