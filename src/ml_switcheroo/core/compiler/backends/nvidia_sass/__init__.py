"""NVIDIA_SASS Backend Package.

Contains the Tier-3 backend implementation for synthesizing scheduled NVIDIA SASS
assembly and standalone 64-bit CUDA ELF `.cubin` binaries from `LogicalGraph`.
"""

from ml_switcheroo.core.compiler.backends.nvidia_sass.abi import (
  SassKernelAbiPlan,
  SassKernelParamSpec,
  plan_kernel_abi,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass.arch_profiles import (
  CANONICAL_SASS_SPECS,
  SM_ARCH_PROFILES,
  SmArchProfileSpec,
  get_sm_arch_profile,
  verify_canonical_sass_instruction,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass.backend import NvidiaSassBackend
from ml_switcheroo.core.compiler.backends.nvidia_sass.cubin import (
  CubinBuildRequest,
  DecodedCubinKernel,
  decode_cubin,
  encode_cubin,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass.emitter import NvidiaSassEmitter
from ml_switcheroo.core.compiler.backends.nvidia_sass.encoder import (
  build_sass_instruction_128_iso,
  decode_instruction_128,
  decode_sass_program_128,
  encode_instruction_128,
  encode_sass_program_128,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass.scheduler import (
  schedule_sass_nodes,
  verify_schedule_hazard_free,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass.synthesizer import NvidiaSassSynthesizer

NVIDIA_SASS_DIALECT_KEY: str = "nvidia_sass"

__all__ = [
  "CANONICAL_SASS_SPECS",
  "NVIDIA_SASS_DIALECT_KEY",
  "SM_ARCH_PROFILES",
  "CubinBuildRequest",
  "DecodedCubinKernel",
  "NvidiaSassBackend",
  "NvidiaSassEmitter",
  "NvidiaSassSynthesizer",
  "SassKernelAbiPlan",
  "SassKernelParamSpec",
  "SmArchProfileSpec",
  "build_sass_instruction_128_iso",
  "decode_cubin",
  "decode_instruction_128",
  "decode_sass_program_128",
  "encode_cubin",
  "encode_instruction_128",
  "encode_sass_program_128",
  "get_sm_arch_profile",
  "plan_kernel_abi",
  "schedule_sass_nodes",
  "verify_canonical_sass_instruction",
  "verify_schedule_hazard_free",
]
