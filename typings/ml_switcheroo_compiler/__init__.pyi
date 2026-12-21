"""Strict type stubs for `ml_switcheroo_compiler` v0.0.6."""

from ml_switcheroo_compiler import contracts as contracts
from ml_switcheroo_compiler import tree_util as tree_util
from ml_switcheroo_compiler.backends.op_adt import (
  CanonicalOp as CanonicalOp,
)
from ml_switcheroo_compiler.backends.op_adt import (
  OpEvalDictionaries as OpEvalDictionaries,
)
from ml_switcheroo_compiler.backends.op_adt import (
  evaluate_canonical_op as evaluate_canonical_op,
)
from ml_switcheroo_compiler.backends.op_adt import (
  parse_node_to_canonical_op as parse_node_to_canonical_op,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  AOTCompilerDictionary as AOTCompilerDictionary,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  AOTCompilerTypeclass as AOTCompilerTypeclass,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  BackendCapabilityBundle as BackendCapabilityBundle,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  CodeEmitterDictionary as CodeEmitterDictionary,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  CodeEmitterTypeclass as CodeEmitterTypeclass,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  CoreEagerDictionary as CoreEagerDictionary,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  CoreEagerTypeclass as CoreEagerTypeclass,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  verify_capability_bundle as verify_capability_bundle,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  verify_core_eager_typeclass as verify_core_eager_typeclass,
)
from ml_switcheroo_compiler.contracts import (
  BackendAlgebraBundle as BackendAlgebraBundle,
)
from ml_switcheroo_compiler.contracts import (
  CheckedIso as CheckedIso,
)
from ml_switcheroo_compiler.contracts import (
  ConvKernelLayout as ConvKernelLayout,
)
from ml_switcheroo_compiler.contracts import (
  DialectConversionOutput as DialectConversionOutput,
)
from ml_switcheroo_compiler.contracts import (
  DialectEqualityWitnesses as DialectEqualityWitnesses,
)
from ml_switcheroo_compiler.contracts import (
  DialectLawSamples as DialectLawSamples,
)
from ml_switcheroo_compiler.contracts import (
  FrontendDialectContract as FrontendDialectContract,
)
from ml_switcheroo_compiler.contracts import (
  FunctionalizedModule as FunctionalizedModule,
)
from ml_switcheroo_compiler.contracts import (
  RNGDisciplineWitness as RNGDisciplineWitness,
)
from ml_switcheroo_compiler.contracts import (
  SpatialLayout as SpatialLayout,
)
from ml_switcheroo_compiler.contracts import (
  StateParadigm as StateParadigm,
)
from ml_switcheroo_compiler.contracts import (
  codec_to_checked_iso as codec_to_checked_iso,
)
from ml_switcheroo_compiler.contracts import (
  compose_checked_iso as compose_checked_iso,
)
from ml_switcheroo_compiler.contracts import (
  convert_between_dialects as convert_between_dialects,
)
from ml_switcheroo_compiler.contracts import (
  convert_tensor_between_dialects as convert_tensor_between_dialects,
)
from ml_switcheroo_compiler.contracts import (
  identity_checked_iso as identity_checked_iso,
)
from ml_switcheroo_compiler.contracts import (
  invert_checked_iso as invert_checked_iso,
)
from ml_switcheroo_compiler.contracts import (
  verify_backend_algebra_bundle as verify_backend_algebra_bundle,
)
from ml_switcheroo_compiler.contracts import (
  verify_checked_iso_laws as verify_checked_iso_laws,
)
from ml_switcheroo_compiler.contracts import (
  verify_dialect_conversion_commutativity as verify_dialect_conversion_commutativity,
)
from ml_switcheroo_compiler.contracts import (
  verify_frontend_dialect_laws as verify_frontend_dialect_laws,
)
from ml_switcheroo_compiler.core.config import (
  EagerExecutionScope as EagerExecutionScope,
)
from ml_switcheroo_compiler.core.errors import (
  COMPILER_DOMAIN_ERROR_EQ as COMPILER_DOMAIN_ERROR_EQ,
)
from ml_switcheroo_compiler.core.errors import (
  COMPILER_DOMAIN_ERROR_PRETTY as COMPILER_DOMAIN_ERROR_PRETTY,
)
from ml_switcheroo_compiler.core.errors import (
  ArchiveCodecFault as ArchiveCodecFault,
)
from ml_switcheroo_compiler.core.errors import (
  AutodiffFault as AutodiffFault,
)
from ml_switcheroo_compiler.core.errors import (
  BackendCapabilityFault as BackendCapabilityFault,
)
from ml_switcheroo_compiler.core.errors import (
  BackendEmitFault as BackendEmitFault,
)
from ml_switcheroo_compiler.core.errors import (
  CapabilityKind as CapabilityKind,
)
from ml_switcheroo_compiler.core.errors import (
  CompilerDomainError as CompilerDomainError,
)
from ml_switcheroo_compiler.core.errors import (
  CompilerError as CompilerError,
)
from ml_switcheroo_compiler.core.errors import (
  DistributedTopologyFault as DistributedTopologyFault,
)
from ml_switcheroo_compiler.core.errors import (
  FrontendLiftFault as FrontendLiftFault,
)
from ml_switcheroo_compiler.core.errors import (
  InterpreterEvalFault as InterpreterEvalFault,
)
from ml_switcheroo_compiler.core.errors import (
  InvariantViolationFault as InvariantViolationFault,
)
from ml_switcheroo_compiler.core.errors import (
  IrUpstreamFault as IrUpstreamFault,
)
from ml_switcheroo_compiler.core.errors import (
  PassExecutionFault as PassExecutionFault,
)
from ml_switcheroo_compiler.core.errors import (
  ShapeDTypeFault as ShapeDTypeFault,
)
from ml_switcheroo_compiler.core.errors import (
  VerificationError as VerificationError,
)
from ml_switcheroo_compiler.core.errors import (
  VerificationFailureKind as VerificationFailureKind,
)
from ml_switcheroo_compiler.core.errors import (
  format_compiler_domain_error as format_compiler_domain_error,
)
from ml_switcheroo_compiler.core.errors import (
  raise_compiler_boundary as raise_compiler_boundary,
)
from ml_switcheroo_compiler.core.errors import (
  to_compiler_boundary_exception as to_compiler_boundary_exception,
)
from ml_switcheroo_compiler.core.tensor import (
  RaggedTensor as RaggedTensor,
)
from ml_switcheroo_compiler.core.tensor import (
  SparseTensor as SparseTensor,
)
from ml_switcheroo_compiler.core.tensor import (
  Tensor as Tensor,
)
from ml_switcheroo_compiler.core.tensor import (
  TensorArray as TensorArray,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  SCALAR_TANGENT_EQ as SCALAR_TANGENT_EQ,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  SCALAR_TANGENT_MONOID as SCALAR_TANGENT_MONOID,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  DifferentiableOpDictionary as DifferentiableOpDictionary,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  GraphCotangentElem as GraphCotangentElem,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  ScalarTangentElem as ScalarTangentElem,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  TangentKind as TangentKind,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  build_graph_cotangent_monoid as build_graph_cotangent_monoid,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  is_symbolic_zero_node as is_symbolic_zero_node,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  verify_jvp_vjp_adjoint_law as verify_jvp_vjp_adjoint_law,
)
from ml_switcheroo_compiler.interpreter.typeclass_evaluator import (
  evaluate_graph_with_typeclass as evaluate_graph_with_typeclass,
)
from ml_switcheroo_compiler.serialization.codecs import (
  FROZEN_TENSOR_ARCHIVE_CODEC as FROZEN_TENSOR_ARCHIVE_CODEC,
)
from ml_switcheroo_compiler.serialization.codecs import (
  FROZEN_TENSOR_ARCHIVE_EQ as FROZEN_TENSOR_ARCHIVE_EQ,
)
from ml_switcheroo_compiler.serialization.codecs import (
  TENSOR_MAP_BYTES_CODEC as TENSOR_MAP_BYTES_CODEC,
)
from ml_switcheroo_compiler.serialization.codecs import (
  TENSOR_MAP_JSON_CODEC as TENSOR_MAP_JSON_CODEC,
)
from ml_switcheroo_compiler.serialization.codecs import (
  UTF8_BYTES_STR_CODEC as UTF8_BYTES_STR_CODEC,
)
from ml_switcheroo_compiler.serialization.codecs import (
  FrozenTensorArchive as FrozenTensorArchive,
)
from ml_switcheroo_compiler.serialization.ir_format import (
  COMPILER_IR_BYTES_CODEC as COMPILER_IR_BYTES_CODEC,
)
from ml_switcheroo_compiler.serialization.ir_format import (
  COMPILER_IR_STR_CODEC as COMPILER_IR_STR_CODEC,
)
from ml_switcheroo_compiler.serialization.ir_format import (
  COMPILER_IR_YAML_CODEC as COMPILER_IR_YAML_CODEC,
)
from ml_switcheroo_compiler.serialization.ir_format import (
  COMPILER_PROVEN_ACYCLIC_JSON_CODEC as COMPILER_PROVEN_ACYCLIC_JSON_CODEC,
)
from ml_switcheroo_compiler.tracing.tracer import (
  trace_callable_to_proven_graph as trace_callable_to_proven_graph,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  SCHEMA_PROOF_PASS as SCHEMA_PROOF_PASS,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  SHARDING_PROOF_PASS as SHARDING_PROOF_PASS,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  TypedCompilerPass as TypedCompilerPass,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  build_grounding_proof_pass as build_grounding_proof_pass,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  compose_typed_passes as compose_typed_passes,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  fixpoint_endo_pass as fixpoint_endo_pass,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  lift_callable_to_typed_pass as lift_callable_to_typed_pass,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  lift_endo_to_acyclic_pass as lift_endo_to_acyclic_pass,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  prove_full_graph_pipeline as prove_full_graph_pipeline,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  typed_pass_to_proven_endo as typed_pass_to_proven_endo,
)
from ml_switcheroo_compiler.tree_util import (
  BOOL_ALL_MONOID as BOOL_ALL_MONOID,
)
from ml_switcheroo_compiler.tree_util import (
  BOOL_ANY_MONOID as BOOL_ANY_MONOID,
)
from ml_switcheroo_compiler.tree_util import (
  TREE_DEF_EQ as TREE_DEF_EQ,
)
from ml_switcheroo_compiler.tree_util import (
  TREE_DEF_HASH as TREE_DEF_HASH,
)
from ml_switcheroo_compiler.tree_util import (
  TREE_DEF_PRETTY as TREE_DEF_PRETTY,
)
from ml_switcheroo_compiler.tree_util import (
  PyTree as PyTree,
)
from ml_switcheroo_compiler.tree_util import (
  PyTreeNodeTypeclass as PyTreeNodeTypeclass,
)
from ml_switcheroo_compiler.tree_util import (
  TreeDef as TreeDef,
)
from ml_switcheroo_compiler.tree_util import (
  is_registered_pytree_node as is_registered_pytree_node,
)
from ml_switcheroo_compiler.tree_util import (
  register_pytree_node as register_pytree_node,
)
from ml_switcheroo_compiler.tree_util import (
  tree_all as tree_all,
)
from ml_switcheroo_compiler.tree_util import (
  tree_all_by as tree_all_by,
)
from ml_switcheroo_compiler.tree_util import (
  tree_any as tree_any,
)
from ml_switcheroo_compiler.tree_util import (
  tree_any_by as tree_any_by,
)
from ml_switcheroo_compiler.tree_util import (
  tree_flatten as tree_flatten,
)
from ml_switcheroo_compiler.tree_util import (
  tree_fold_map as tree_fold_map,
)
from ml_switcheroo_compiler.tree_util import (
  tree_leaves as tree_leaves,
)
from ml_switcheroo_compiler.tree_util import (
  tree_map as tree_map,
)
from ml_switcheroo_compiler.tree_util import (
  tree_map_result as tree_map_result,
)
from ml_switcheroo_compiler.tree_util import (
  tree_reduce as tree_reduce,
)
from ml_switcheroo_compiler.tree_util import (
  tree_structure as tree_structure,
)
from ml_switcheroo_compiler.tree_util import (
  tree_transpose as tree_transpose,
)
from ml_switcheroo_compiler.tree_util import (
  tree_traverse_result as tree_traverse_result,
)
from ml_switcheroo_compiler.tree_util import (
  tree_traverse_validation as tree_traverse_validation,
)
from ml_switcheroo_compiler.tree_util import (
  tree_unflatten as tree_unflatten,
)
from ml_switcheroo_compiler.tree_util import (
  tree_unflatten_result as tree_unflatten_result,
)
from ml_switcheroo_ir import (
  AcyclicAndSchemaPhase as AcyclicAndSchemaPhase,
)
from ml_switcheroo_ir import (
  AcyclicSchemaShardingPhase as AcyclicSchemaShardingPhase,
)
from ml_switcheroo_ir import (
  AcyclicSortedPhase as AcyclicSortedPhase,
)
from ml_switcheroo_ir import (
  Codec as Codec,
)
from ml_switcheroo_ir import (
  CodecError as CodecError,
)
from ml_switcheroo_ir import (
  Eq as Eq,
)
from ml_switcheroo_ir import (
  Err as Err,
)
from ml_switcheroo_ir import (
  FullyVerifiedPhase as FullyVerifiedPhase,
)
from ml_switcheroo_ir import (
  GroundedPhase as GroundedPhase,
)
from ml_switcheroo_ir import (
  Invalid as Invalid,
)
from ml_switcheroo_ir import (
  Monoid as Monoid,
)
from ml_switcheroo_ir import (
  NonEmpty as NonEmpty,
)
from ml_switcheroo_ir import (
  Ok as Ok,
)
from ml_switcheroo_ir import (
  ProvenGraph as ProvenGraph,
)
from ml_switcheroo_ir import (
  Result as Result,
)
from ml_switcheroo_ir import (
  Semigroup as Semigroup,
)
from ml_switcheroo_ir import (
  Valid as Valid,
)
from ml_switcheroo_ir import (
  Validation as Validation,
)

__version__: str

__all__ = [
  "BOOL_ALL_MONOID",
  "BOOL_ANY_MONOID",
  "COMPILER_DOMAIN_ERROR_EQ",
  "COMPILER_DOMAIN_ERROR_PRETTY",
  "COMPILER_IR_BYTES_CODEC",
  "COMPILER_IR_STR_CODEC",
  "COMPILER_IR_YAML_CODEC",
  "COMPILER_PROVEN_ACYCLIC_JSON_CODEC",
  "FROZEN_TENSOR_ARCHIVE_CODEC",
  "FROZEN_TENSOR_ARCHIVE_EQ",
  "SCALAR_TANGENT_EQ",
  "SCALAR_TANGENT_MONOID",
  "SCHEMA_PROOF_PASS",
  "SHARDING_PROOF_PASS",
  "TENSOR_MAP_BYTES_CODEC",
  "TENSOR_MAP_JSON_CODEC",
  "TREE_DEF_EQ",
  "TREE_DEF_HASH",
  "TREE_DEF_PRETTY",
  "UTF8_BYTES_STR_CODEC",
  "AOTCompilerDictionary",
  "AOTCompilerTypeclass",
  "AcyclicAndSchemaPhase",
  "AcyclicSchemaShardingPhase",
  "AcyclicSortedPhase",
  "ArchiveCodecFault",
  "AutodiffFault",
  "BackendAlgebraBundle",
  "BackendCapabilityBundle",
  "BackendCapabilityFault",
  "BackendEmitFault",
  "CanonicalOp",
  "CapabilityKind",
  "CheckedIso",
  "CodeEmitterDictionary",
  "CodeEmitterTypeclass",
  "Codec",
  "CodecError",
  "CompilerDomainError",
  "CompilerError",
  "ConvKernelLayout",
  "CoreEagerDictionary",
  "CoreEagerTypeclass",
  "DialectConversionOutput",
  "DialectEqualityWitnesses",
  "DialectLawSamples",
  "DifferentiableOpDictionary",
  "DistributedTopologyFault",
  "EagerExecutionScope",
  "Eq",
  "Err",
  "FrontendDialectContract",
  "FrontendLiftFault",
  "FrozenTensorArchive",
  "FullyVerifiedPhase",
  "FunctionalizedModule",
  "GraphCotangentElem",
  "GroundedPhase",
  "InterpreterEvalFault",
  "Invalid",
  "InvariantViolationFault",
  "IrUpstreamFault",
  "Monoid",
  "NonEmpty",
  "Ok",
  "OpEvalDictionaries",
  "PassExecutionFault",
  "ProvenGraph",
  "PyTree",
  "PyTreeNodeTypeclass",
  "RNGDisciplineWitness",
  "RaggedTensor",
  "Result",
  "ScalarTangentElem",
  "Semigroup",
  "ShapeDTypeFault",
  "SparseTensor",
  "SpatialLayout",
  "StateParadigm",
  "TangentKind",
  "Tensor",
  "TensorArray",
  "TreeDef",
  "TypedCompilerPass",
  "Valid",
  "Validation",
  "VerificationError",
  "VerificationFailureKind",
  "__version__",
  "build_graph_cotangent_monoid",
  "build_grounding_proof_pass",
  "codec_to_checked_iso",
  "compose_checked_iso",
  "compose_typed_passes",
  "contracts",
  "convert_between_dialects",
  "convert_tensor_between_dialects",
  "evaluate_canonical_op",
  "evaluate_graph_with_typeclass",
  "fixpoint_endo_pass",
  "format_compiler_domain_error",
  "identity_checked_iso",
  "invert_checked_iso",
  "is_registered_pytree_node",
  "is_symbolic_zero_node",
  "lift_callable_to_typed_pass",
  "lift_endo_to_acyclic_pass",
  "parse_node_to_canonical_op",
  "prove_full_graph_pipeline",
  "raise_compiler_boundary",
  "register_pytree_node",
  "to_compiler_boundary_exception",
  "trace_callable_to_proven_graph",
  "tree_all",
  "tree_all_by",
  "tree_any",
  "tree_any_by",
  "tree_flatten",
  "tree_fold_map",
  "tree_leaves",
  "tree_map",
  "tree_map_result",
  "tree_reduce",
  "tree_structure",
  "tree_transpose",
  "tree_traverse_result",
  "tree_traverse_validation",
  "tree_unflatten",
  "tree_unflatten_result",
  "tree_util",
  "typed_pass_to_proven_endo",
  "verify_backend_algebra_bundle",
  "verify_capability_bundle",
  "verify_checked_iso_laws",
  "verify_core_eager_typeclass",
  "verify_dialect_conversion_commutativity",
  "verify_frontend_dialect_laws",
  "verify_jvp_vjp_adjoint_law",
]
