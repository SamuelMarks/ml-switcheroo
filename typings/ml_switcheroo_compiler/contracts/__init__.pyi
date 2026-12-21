"""Strict type stubs for `ml_switcheroo_compiler.contracts` (v0.0.6)."""

from ml_switcheroo_compiler.contracts.backend_algebra import (
  BackendAlgebraBundle as BackendAlgebraBundle,
)
from ml_switcheroo_compiler.contracts.backend_algebra import (
  verify_backend_algebra_bundle as verify_backend_algebra_bundle,
)
from ml_switcheroo_compiler.contracts.conversion_pipeline import (
  DialectConversionOutput as DialectConversionOutput,
)
from ml_switcheroo_compiler.contracts.conversion_pipeline import (
  convert_between_dialects as convert_between_dialects,
)
from ml_switcheroo_compiler.contracts.conversion_pipeline import (
  convert_tensor_between_dialects as convert_tensor_between_dialects,
)
from ml_switcheroo_compiler.contracts.conversion_pipeline import (
  trace_functionalized_module_to_proven_graph as trace_functionalized_module_to_proven_graph,
)
from ml_switcheroo_compiler.contracts.conversion_pipeline import (
  verify_dialect_conversion_commutativity as verify_dialect_conversion_commutativity,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import (
  ConvKernelLayout as ConvKernelLayout,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import (
  DialectEqualityWitnesses as DialectEqualityWitnesses,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import (
  DialectLawSamples as DialectLawSamples,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import (
  DialectRuntimeId as DialectRuntimeId,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import (
  FrontendDialectContract as FrontendDialectContract,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import (
  FunctionalizedModule as FunctionalizedModule,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import (
  PureForwardFn as PureForwardFn,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import (
  RNGDisciplineWitness as RNGDisciplineWitness,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import (
  SpatialLayout as SpatialLayout,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import (
  StateParadigm as StateParadigm,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import (
  TensorTree as TensorTree,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import (
  dialect_default_conv_kernel_layout as dialect_default_conv_kernel_layout,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import (
  dialect_default_spatial_layout as dialect_default_spatial_layout,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import (
  permute_4d_activation as permute_4d_activation,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import (
  permute_4d_conv_kernel as permute_4d_conv_kernel,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import (
  permute_flattened_spatial_linear_weight as permute_flattened_spatial_linear_weight,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import (
  tensor_tree_leaves as tensor_tree_leaves,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import (
  tensor_tree_map as tensor_tree_map,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import (
  verify_frontend_dialect_laws as verify_frontend_dialect_laws,
)
from ml_switcheroo_compiler.contracts.iso import (
  CheckedIso as CheckedIso,
)
from ml_switcheroo_compiler.contracts.iso import (
  codec_to_checked_iso as codec_to_checked_iso,
)
from ml_switcheroo_compiler.contracts.iso import (
  compose_checked_iso as compose_checked_iso,
)
from ml_switcheroo_compiler.contracts.iso import (
  identity_checked_iso as identity_checked_iso,
)
from ml_switcheroo_compiler.contracts.iso import (
  invert_checked_iso as invert_checked_iso,
)
from ml_switcheroo_compiler.contracts.iso import (
  verify_checked_iso_laws as verify_checked_iso_laws,
)

__all__ = [
  "BackendAlgebraBundle",
  "CheckedIso",
  "ConvKernelLayout",
  "DialectConversionOutput",
  "DialectEqualityWitnesses",
  "DialectLawSamples",
  "DialectRuntimeId",
  "FrontendDialectContract",
  "FunctionalizedModule",
  "PureForwardFn",
  "RNGDisciplineWitness",
  "SpatialLayout",
  "StateParadigm",
  "TensorTree",
  "codec_to_checked_iso",
  "compose_checked_iso",
  "convert_between_dialects",
  "convert_tensor_between_dialects",
  "dialect_default_conv_kernel_layout",
  "dialect_default_spatial_layout",
  "identity_checked_iso",
  "invert_checked_iso",
  "permute_4d_activation",
  "permute_4d_conv_kernel",
  "permute_flattened_spatial_linear_weight",
  "tensor_tree_leaves",
  "tensor_tree_map",
  "trace_functionalized_module_to_proven_graph",
  "verify_backend_algebra_bundle",
  "verify_checked_iso_laws",
  "verify_dialect_conversion_commutativity",
  "verify_frontend_dialect_laws",
]
