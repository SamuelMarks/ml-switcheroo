"""Facade for AMD RDNA procedural macro expanders (`gfx1030` - `gfx1200`)."""

from ml_switcheroo.core.compiler.backends.rdna.activation import (
  expand_gelu,
  expand_leakyrelu,
  expand_relu,
  expand_sigmoid,
  expand_silu,
  expand_softmax,
  expand_tanh,
)
from ml_switcheroo.core.compiler.backends.rdna.conv import (
  expand_avgpool2d,
  expand_conv1d,
  expand_conv2d,
  expand_conv3d,
  expand_conv_general_dilated,
  expand_depthwiseconv2d,
  expand_maxpool2d,
)
from ml_switcheroo.core.compiler.backends.rdna.gemm import (
  expand_generic_linalg,
  expand_linear,
)
from ml_switcheroo.core.compiler.backends.rdna.misc import (
  expand_adam,
  expand_dropout,
  expand_flatten,
  expand_l,
  expand_reshape,
  expand_transpose,
  expand_variable,
)
from ml_switcheroo.core.compiler.backends.rdna.reduction import (
  expand_batchnorm,
  expand_generic_norm,
  expand_generic_reduction,
  expand_layernorm,
  expand_mean,
  expand_rmsnorm,
  expand_sum,
)
from ml_switcheroo.core.compiler.backends.rdna.wmma import (
  expand_wmma_gemm,
  expand_wmma_rdna3_gemm,
  expand_wmma_rdna4_gemm,
)
from ml_switcheroo.core.compiler.isa.allocator import RegisterAllocatorProtocol

__all__ = [
  "RegisterAllocatorProtocol",
  "expand_adam",
  "expand_avgpool2d",
  "expand_batchnorm",
  "expand_conv1d",
  "expand_conv2d",
  "expand_conv3d",
  "expand_conv_general_dilated",
  "expand_depthwiseconv2d",
  "expand_dropout",
  "expand_flatten",
  "expand_gelu",
  "expand_generic_linalg",
  "expand_generic_norm",
  "expand_generic_reduction",
  "expand_l",
  "expand_layernorm",
  "expand_leakyrelu",
  "expand_linear",
  "expand_maxpool2d",
  "expand_mean",
  "expand_relu",
  "expand_reshape",
  "expand_rmsnorm",
  "expand_sigmoid",
  "expand_silu",
  "expand_softmax",
  "expand_sum",
  "expand_tanh",
  "expand_transpose",
  "expand_variable",
  "expand_wmma_gemm",
  "expand_wmma_rdna3_gemm",
  "expand_wmma_rdna4_gemm",
]
