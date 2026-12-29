"""RDNA Backend Package (`gfx1030`, `gfx1100`, `gfx1150`, `gfx1200`).

Exports the Tier-3 AMD RDNA AMDHSA assembly and ELF64 `.hsaco` compiler backend,
synthesizer, binary `CheckedIso` codec, and emitter.
"""

from ml_switcheroo.core.compiler.backends.rdna.backend import RdnaBackend
from ml_switcheroo.core.compiler.backends.rdna.emitter import RdnaEmitter
from ml_switcheroo.core.compiler.backends.rdna.encoder import (
  build_rdna_instruction_iso,
  decode_rdna_instruction,
  decode_rdna_program,
  encode_rdna_instruction,
  encode_rdna_program,
)
from ml_switcheroo.core.compiler.backends.rdna.hsaco import (
  DecodedHsacoKernel,
  HsacoBuildRequest,
  decode_hsaco,
  encode_hsaco,
)
from ml_switcheroo.core.compiler.backends.rdna.synthesizer import RdnaDualRegisterAllocator, RdnaSynthesizer

RDNA_DIALECT_KEY: str = "rdna"

__all__ = [
  "RDNA_DIALECT_KEY",
  "DecodedHsacoKernel",
  "HsacoBuildRequest",
  "RdnaBackend",
  "RdnaDualRegisterAllocator",
  "RdnaEmitter",
  "RdnaSynthesizer",
  "build_rdna_instruction_iso",
  "decode_hsaco",
  "decode_rdna_instruction",
  "decode_rdna_program",
  "encode_hsaco",
  "encode_rdna_instruction",
  "encode_rdna_program",
]
