"""Property-based algebraic law tests for `ml-switcheroo-compiler` v0.0.6 conformed typeclasses."""

from __future__ import annotations

import math
import typing
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from hypothesis import given, settings
from hypothesis import strategies as st
from ml_switcheroo_compiler.backends.op_adt import (
  ActivationOp,
  BinaryMathOp,
  CanonicalOp,
  CreationOp,
  FlipOp,
  ReductionOp,
  ReshapeOp,
  SoftmaxOp,
  TransposeOp,
  UnaryMathOp,
  WhereSelectOp,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  SCHEMA_PROOF_PASS,
  SHARDING_PROOF_PASS,
  TypedCompilerPass,
  build_grounding_proof_pass,
  compose_typed_passes,
)
from ml_switcheroo_compiler.tree_util import (
  tree_flatten,
  tree_unflatten,
  tree_unflatten_result,
)
from ml_switcheroo_ir import (
  AcyclicAndSchemaPhase,
  AcyclicSchemaShardingPhase,
  AcyclicSortedPhase,
  DType,
  Eq,
  Err,
  FullyVerifiedPhase,
  LogicalGraph,
  LogicalNode,
  Ok,
  ProvenGraph,
  Valid,
)
from typing_extensions import assert_never

from ml_switcheroo.core.compiler.backends.compiler_bridge import (
  REGISTERED_BACKEND_ALGEBRA_BUNDLES,
  resolve_target_algebra_bundle,
)
from ml_switcheroo.core.compiler.compiler_typeclasses import (
  CONFORMED_IR_BYTES_CODEC,
  CONFORMED_IR_JSON_CODEC,
  CONFORMED_IR_YAML_CODEC,
  CONFORMED_LOGICAL_GRAPH_EQ,
  CONFORMED_PROVEN_ACYCLIC_JSON_CODEC,
  CONFORMED_SCHEMA_PROOF_PASS,
  CONFORMED_SHARDING_PROOF_PASS,
  FROZEN_TENSOR_ARCHIVE_CODEC,
  FROZEN_TENSOR_ARCHIVE_EQ,
  FROZEN_TENSOR_ARCHIVE_PYTREE_TYPECLASS,
  SCALAR_TANGENT_EQ,
  SCALAR_TANGENT_MONOID,
  BackendAlgebraBundle,
  ConformedTypedPass,
  DifferentiableOpDictionary,
  FrozenTensorArchive,
  HostOperand,
  MinimalCoreEagerPrimitives,
  ScalarTangentElem,
  SpatialLayout,
  TangentKind,
  build_conformed_grounding_pass,
  decode_with_domain_codec,
  derive_core_eager_dictionary,
  evaluate_proven_graph_typeclass,
  verify_backend_algebra_bundle,
  verify_core_eager_algebraic_laws,
  verify_core_eager_typeclass,
  verify_jvp_vjp_adjoint_law,
)
from ml_switcheroo.core.compiler.ir import (
  COMPILER_GRAPH_BOUNDARY_CODEC,
  canonicalize_compiler_graph,
)
from ml_switcheroo.core.tensor_core import (
  ON_DEVICE_TENSOR_APPROX_EQ,
  OnDeviceTraceTensor,
)
from ml_switcheroo.errors import SwitcherooDomainError
from ml_switcheroo.types import PassName, parse_node_id
from tests.laws.strategies import (
  CumulativeProvenGraph,
  canonical_ops,
  cumulative_proven_graphs,
  proven_acyclic_graphs,
)

_P = typing.TypeVar("_P")


def _scalar_tangents() -> st.SearchStrategy[ScalarTangentElem]:
  """Build a Hypothesis strategy generating `ScalarTangentElem` values across all `TangentKind` variants.

  Returns:
      Strategy producing `ZERO`, `NO_TANGENT`, and finite `VALUE` tangent elements.
  """
  return st.one_of(
    st.just(ScalarTangentElem.zero()),
    st.just(ScalarTangentElem.no_tangent()),
    st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False).map(ScalarTangentElem.of),
  )


def test_scalar_tangent_eq_and_monoid_laws() -> None:
  """Check `SCALAR_TANGENT_EQ` equivalence laws and `SCALAR_TANGENT_MONOID` identity, associativity, and absorption."""

  def _impl(
    a: ScalarTangentElem,
    b: ScalarTangentElem,
    c: ScalarTangentElem,
  ) -> None:
    """Check `SCALAR_TANGENT_EQ` equivalence laws and `SCALAR_TANGENT_MONOID` identity, associativity, and absorption.

    Args:
        a: First `ScalarTangentElem`.
        b: Second `ScalarTangentElem`.
        c: Third `ScalarTangentElem`.
    """
    assert SCALAR_TANGENT_EQ.eq(a, a)
    assert SCALAR_TANGENT_EQ.eq(a, b) == SCALAR_TANGENT_EQ.eq(b, a)
    if SCALAR_TANGENT_EQ.eq(a, b) and SCALAR_TANGENT_EQ.eq(b, c):
      assert SCALAR_TANGENT_EQ.eq(a, c)

    empty = SCALAR_TANGENT_MONOID.empty()
    assert empty.kind == TangentKind.ZERO
    assert SCALAR_TANGENT_EQ.eq(SCALAR_TANGENT_MONOID.combine(empty, a), a)
    assert SCALAR_TANGENT_EQ.eq(SCALAR_TANGENT_MONOID.combine(a, empty), a)

    lhs = SCALAR_TANGENT_MONOID.combine(SCALAR_TANGENT_MONOID.combine(a, b), c)
    rhs = SCALAR_TANGENT_MONOID.combine(a, SCALAR_TANGENT_MONOID.combine(b, c))
    assert SCALAR_TANGENT_EQ.eq(lhs, rhs)

    no_tan = ScalarTangentElem.no_tangent()
    assert SCALAR_TANGENT_MONOID.combine(no_tan, a).kind == TangentKind.NO_TANGENT
    assert SCALAR_TANGENT_MONOID.combine(a, no_tan).kind == TangentKind.NO_TANGENT

  (settings(max_examples=40, deadline=None))(
    (given(a=_scalar_tangents(), b=_scalar_tangents(), c=_scalar_tangents()))(_impl)
  )()


def _bilinear_primal(xs: Sequence[float]) -> tuple[float, ...]:
  """Evaluate the scalar bilinear primal `f(x0, x1) = x0 * x1 + 2 * x0`.

  Args:
      xs: Two-element primal coordinate sequence `(x0, x1)`.

  Returns:
      Single-element tuple containing the primal scalar output.
  """
  return (xs[0] * xs[1] + 2.0 * xs[0],)


def _bilinear_jvp(xs: Sequence[float], vs: Sequence[float]) -> tuple[float, ...]:
  """Evaluate the forward-mode pushforward `df(x)[v]` for `_bilinear_primal`.

  Args:
      xs: Two-element primal coordinate sequence `(x0, x1)`.
      vs: Two-element tangent vector `(v0, v1)`.

  Returns:
      Single-element tuple containing the directional derivative.
  """
  return ((xs[1] + 2.0) * vs[0] + xs[0] * vs[1],)


def _bilinear_vjp(xs: Sequence[float], us: Sequence[float]) -> tuple[float, ...]:
  """Evaluate the reverse-mode pullback `df(x)^*(u)` for `_bilinear_primal`.

  Args:
      xs: Two-element primal coordinate sequence `(x0, x1)`.
      us: Single-element output cotangent sequence `(u0,)`.

  Returns:
      Two-element tuple containing the input cotangent coordinates.
  """
  return ((xs[1] + 2.0) * us[0], xs[0] * us[0])


def test_differentiable_op_jvp_vjp_adjoint_duality_law() -> None:
  """Check `<JVP(x, v), u> == <v, VJP(x, u)>` across `from_jvp` and `from_vjp` minimal complete definitions."""

  def _impl(
    x0: float,
    x1: float,
    v0: float,
    v1: float,
    u0: float,
  ) -> None:
    """Check `<JVP(x, v), u> == <v, VJP(x, u)>` across `from_jvp` and `from_vjp` minimal complete definitions.

    Args:
        x0: First primal coordinate.
        x1: Second primal coordinate.
        v0: First tangent coordinate.
        v1: Second tangent coordinate.
        u0: Scalar output cotangent coordinate.
    """
    from_jvp_dict = DifferentiableOpDictionary.from_jvp("bilinear_jvp", _bilinear_primal, _bilinear_jvp)
    res_jvp = verify_jvp_vjp_adjoint_law(from_jvp_dict, (x0, x1), (v0, v1), (u0,), tol=1e-4)
    assert isinstance(res_jvp, Valid)

    from_vjp_dict = DifferentiableOpDictionary.from_vjp("bilinear_vjp", _bilinear_primal, _bilinear_vjp)
    res_vjp = verify_jvp_vjp_adjoint_law(from_vjp_dict, (x0, x1), (v0, v1), (u0,), tol=1e-4)
    assert isinstance(res_vjp, Valid)

  (settings(max_examples=25, deadline=None))(
    (
      given(
        x0=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
        x1=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
        v0=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
        v1=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
        u0=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
      )
    )(_impl)
  )()


def test_conformed_ir_codecs_and_boundary_isomorphism_laws() -> None:
  """Check idempotence and roundtrip laws across `COMPILER_GRAPH_BOUNDARY_CODEC` and `CONFORMED_*_CODEC`s."""

  def _impl(
    proven: ProvenGraph[AcyclicSortedPhase],
  ) -> None:
    """Check idempotence and roundtrip laws across `COMPILER_GRAPH_BOUNDARY_CODEC` and `CONFORMED_*_CODEC`s.

    Args:
        proven: Generated `ProvenGraph[AcyclicSortedPhase]`.
    """
    branch_graph = LogicalGraph(name="true_branch_sub")
    branch_graph.nodes["b_in"] = LogicalNode(
      id="b_in",
      op_type="Constant",
      attributes={"value": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)},
    )
    raw_compiler_graph = canonicalize_compiler_graph(proven.thaw())
    first_id = next(iter(raw_compiler_graph.nodes))
    raw_compiler_graph.nodes[first_id].attributes["true_branch"] = branch_graph

    canon_once = canonicalize_compiler_graph(raw_compiler_graph)
    canon_twice = canonicalize_compiler_graph(canon_once)
    assert CONFORMED_LOGICAL_GRAPH_EQ.eq(canon_once, canon_twice)
    assert "true_branch" not in canon_once.nodes[first_id].attributes
    assert "true_branch" in canon_once.nodes[first_id].subgraphs
    true_branch_sub = canon_once.nodes[first_id].subgraphs["true_branch"]
    assert isinstance(true_branch_sub, LogicalGraph)
    assert true_branch_sub.nodes["b_in"].attributes["value"] == [
      [1.0, 2.0],
      [3.0, 4.0],
    ]

    rehydrated = COMPILER_GRAPH_BOUNDARY_CODEC.encode(canon_once)
    assert "true_branch" in rehydrated.nodes[first_id].attributes
    decoded_boundary = COMPILER_GRAPH_BOUNDARY_CODEC.decode(rehydrated)
    assert isinstance(decoded_boundary, Ok)
    assert CONFORMED_LOGICAL_GRAPH_EQ.eq(decoded_boundary.value, canon_once)

    thawed = proven.thaw()
    json_wire = CONFORMED_IR_JSON_CODEC.encode(thawed)
    json_rt = decode_with_domain_codec(CONFORMED_IR_JSON_CODEC, json_wire)
    assert isinstance(json_rt, Ok)
    assert set(json_rt.value.nodes.keys()) == set(thawed.nodes.keys())

    yaml_wire = CONFORMED_IR_YAML_CODEC.encode(thawed)
    yaml_rt = decode_with_domain_codec(CONFORMED_IR_YAML_CODEC, yaml_wire)
    assert isinstance(yaml_rt, Ok)
    assert set(yaml_rt.value.nodes.keys()) == set(thawed.nodes.keys())

    bytes_wire = CONFORMED_IR_BYTES_CODEC.encode(thawed)
    bytes_rt = decode_with_domain_codec(CONFORMED_IR_BYTES_CODEC, bytes_wire)
    assert isinstance(bytes_rt, Ok)
    assert set(bytes_rt.value.nodes.keys()) == set(thawed.nodes.keys())

    proven_wire = CONFORMED_PROVEN_ACYCLIC_JSON_CODEC.encode(proven)
    proven_rt = decode_with_domain_codec(CONFORMED_PROVEN_ACYCLIC_JSON_CODEC, proven_wire)
    assert isinstance(proven_rt, Ok)
    ordered_ids = [n.id for n in proven_rt.value.ordered_nodes]
    assert set(ordered_ids) == {n.id for n in proven.ordered_nodes}
    positions = {nid: idx for idx, nid in enumerate(ordered_ids)}
    for edge in proven_rt.value.graph.edges:
      assert positions[edge.source] < positions[edge.target]

  (settings(max_examples=25, deadline=None))((given(proven=proven_acyclic_graphs()))(_impl))()


def test_frozen_tensor_archive_codec_and_pytree_typeclass_laws() -> None:
  """Check `FROZEN_TENSOR_ARCHIVE_CODEC` roundtrip and `PyTreeNodeTypeclass` flatten/unflatten laws."""

  def _impl(
    mapping: dict[str, tuple[float, ...]],
  ) -> None:
    """Check `FROZEN_TENSOR_ARCHIVE_CODEC` roundtrip and `PyTreeNodeTypeclass` flatten/unflatten laws.

    Args:
        mapping: Generated parameter-to-float-tuple dictionary.
    """
    assert FROZEN_TENSOR_ARCHIVE_PYTREE_TYPECLASS.node_type is FrozenTensorArchive
    archive = FrozenTensorArchive.from_dict(mapping)
    assert FROZEN_TENSOR_ARCHIVE_EQ.eq(archive, archive)
    encoded = FROZEN_TENSOR_ARCHIVE_CODEC.encode(archive)
    decoded = decode_with_domain_codec(FROZEN_TENSOR_ARCHIVE_CODEC, encoded)
    assert isinstance(decoded, Ok)
    assert FROZEN_TENSOR_ARCHIVE_EQ.eq(decoded.value, archive)
    assert decoded.value.to_dict() == mapping

    leaves, treedef = tree_flatten(archive)
    reconstructed = tree_unflatten(treedef, leaves)
    assert isinstance(reconstructed, FrozenTensorArchive)
    assert FROZEN_TENSOR_ARCHIVE_EQ.eq(reconstructed, archive)

    reconstructed_res = tree_unflatten_result(treedef, leaves)
    assert isinstance(reconstructed_res, Ok)
    assert isinstance(reconstructed_res.value, FrozenTensorArchive)
    assert FROZEN_TENSOR_ARCHIVE_EQ.eq(reconstructed_res.value, archive)

  (settings(max_examples=25, deadline=None))(
    (
      given(
        mapping=st.dictionaries(
          keys=st.text(alphabet="abcdefghij_", min_size=1, max_size=8),
          values=st.lists(
            st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False), min_size=0, max_size=6
          ).map(tuple),
          max_size=5,
        )
      )
    )(_impl)
  )()


def _coerce_ndarray(data: HostOperand, dtype: str | None) -> npt.NDArray[np.float64]:
  """Coerce a `HostOperand` into a float64/configured `numpy.ndarray`.

  Args:
      data: Scalar or nested sequence operand.
      dtype: Optional numpy dtype string.

  Returns:
      Constructed `numpy.ndarray`.
  """
  resolved_dt = dtype if dtype is not None else "float64"
  return np.asarray(0.0 if data is None else data, dtype=resolved_dt)


def _transpose_ndarray(arr: npt.NDArray[np.float64], axes: Sequence[int] | None) -> npt.NDArray[np.float64]:
  """Transpose `arr` with optional `axes` permutation.

  Args:
      arr: Input `numpy.ndarray`.
      axes: Optional axis permutation sequence.

  Returns:
      Transposed `numpy.ndarray`.
  """
  return np.transpose(arr, axes=tuple(axes) if axes is not None else None)


def _sum_ndarray(
  arr: npt.NDArray[np.float64],
  axis: Sequence[int] | int | None,
  keepdims: bool,
) -> npt.NDArray[np.float64]:
  """Reduce `arr` by summation along `axis`.

  Args:
      arr: Input `numpy.ndarray`.
      axis: Optional reduction axis or axes.
      keepdims: Whether reduced dimensions are retained.

  Returns:
      Reduced `numpy.ndarray`.
  """
  norm_axis = tuple(axis) if isinstance(axis, Sequence) else axis
  if keepdims:
    return np.asarray(np.sum(arr, axis=norm_axis, keepdims=True), dtype=np.float64)
  return np.asarray(np.sum(arr, axis=norm_axis, keepdims=False), dtype=np.float64)


def test_core_eager_and_backend_algebra_bundle_laws() -> None:
  """Check `CoreEagerDictionary`, `verify_backend_algebra_bundle`, and `evaluate_proven_graph_typeclass`."""
  primitives: MinimalCoreEagerPrimitives[npt.NDArray[np.float64]] = MinimalCoreEagerPrimitives(
    zeros_fn=lambda shape, _dtype: np.zeros(shape, dtype=np.float64),
    ones_fn=lambda shape, _dtype: np.ones(shape, dtype=np.float64),
    array_fn=_coerce_ndarray,
    exp_fn=np.exp,
    log_fn=np.log,
    sin_fn=np.sin,
    cos_fn=np.cos,
    add_fn=np.add,
    multiply_fn=np.multiply,
    divide_fn=np.divide,
    matmul_fn=np.matmul,
    reshape_fn=np.reshape,
    transpose_fn=_transpose_ndarray,
    sum_fn=_sum_ndarray,
  )
  verified_eager = verify_core_eager_typeclass(derive_core_eager_dictionary(primitives))
  assert isinstance(verified_eager, Valid)
  eager_dict = verified_eager.value
  approx_eq: Eq[npt.NDArray[np.float64]] = Eq(eq=lambda lhs, rhs: bool(np.allclose(lhs, rhs, atol=1e-5)))
  law_res = verify_core_eager_algebraic_laws(eager_dict, approx_eq, label="numpy_mcd")
  assert isinstance(law_res, Valid)

  np_bundle: BackendAlgebraBundle[npt.NDArray[np.float64], str, str] = BackendAlgebraBundle(
    backend_name="numpy_mcd",
    spatial_layout=SpatialLayout.NCHW,
    core=eager_dict,
  )
  assert isinstance(verify_backend_algebra_bundle(np_bundle, approx_eq), Valid)

  for target_key in ("webgpu", "wasm", "cuda", "llvm_cpp", "pure_python"):
    assert target_key in REGISTERED_BACKEND_ALGEBRA_BUNDLES
    bundle = resolve_target_algebra_bundle(target_key)
    assert isinstance(verify_backend_algebra_bundle(bundle, ON_DEVICE_TENSOR_APPROX_EQ), Valid)

  graph = LogicalGraph(name="eval_dag")
  graph.nodes["x"] = LogicalNode(id="x", op_type="Input", shape_metadata=(2,), dtype=DType.float64)
  graph.nodes["y"] = LogicalNode(id="y", op_type="Exp", inputs=["x"], shape_metadata=(2,), dtype=DType.float64)
  graph.add_edge("x", "y")
  graph.inputs = ["x"]
  graph.outputs = ["y"]
  proven: ProvenGraph[AcyclicSortedPhase] = ProvenGraph.mint(
    graph,
    ordered_nodes=(graph.nodes["x"], graph.nodes["y"]),
  )

  x_res = parse_node_id("x")
  y_res = parse_node_id("y")
  assert isinstance(x_res, Ok)
  assert isinstance(y_res, Ok)
  x_id = x_res.value
  y_id = y_res.value
  out_res = evaluate_proven_graph_typeclass(
    proven,
    {x_id: np.array([0.0, 1.0], dtype=np.float64)},
    eager_dict,
  )
  assert isinstance(out_res, Ok)
  assert y_id in out_res.value
  assert math.isclose(float(out_res.value[y_id][0]), 1.0, rel_tol=1e-6)
  assert math.isclose(float(out_res.value[y_id][1]), math.e, rel_tol=1e-6)


def _sample_inputs_for_canonical_op(op: CanonicalOp) -> tuple[OnDeviceTraceTensor, ...]:
  """Build valid `OnDeviceTraceTensor` operands matching the arity and shape constraints of `op`.

  Args:
      op: Closed `CanonicalOp` variant under test.

  Returns:
      Tuple of `OnDeviceTraceTensor` operands.
  """
  t_a = OnDeviceTraceTensor(shape=(2, 2), data=[0.5, 1.5, 2.0, 0.25], dtype="float64")
  t_b = OnDeviceTraceTensor(shape=(2, 2), data=[1.0, 0.5, 0.5, 2.0], dtype="float64")
  t_cond = OnDeviceTraceTensor(shape=(2, 2), data=[1.0, 0.0, 0.0, 1.0], dtype="float64")
  if isinstance(op, CreationOp):
    return ()
  if isinstance(op, (UnaryMathOp, ReductionOp, ReshapeOp, TransposeOp, FlipOp, ActivationOp, SoftmaxOp)):
    return (t_a,)
  if isinstance(op, BinaryMathOp):
    return (t_a, t_b)
  if isinstance(op, WhereSelectOp):
    return (t_cond, t_a, t_b)
  assert_never(op)


def test_canonical_op_evaluation_determinism_law() -> None:
  """Verify `BackendAlgebraBundle.evaluate_op` is pure and deterministic across all `CanonicalOp` variants."""

  def _impl(op: CanonicalOp) -> None:
    """Verify `BackendAlgebraBundle.evaluate_op` is pure and deterministic across all `CanonicalOp` variants.

    Args:
        op: Generated closed `CanonicalOp` variant.
    """
    bundle = resolve_target_algebra_bundle("webgpu")
    inputs = _sample_inputs_for_canonical_op(op)
    res1 = bundle.evaluate_op(op, inputs)
    res2 = bundle.evaluate_op(op, inputs)
    assert type(res1) is type(res2)
    if isinstance(res1, Ok) and isinstance(res2, Ok):
      assert ON_DEVICE_TENSOR_APPROX_EQ.eq(res1.value, res2.value)
    elif isinstance(res1, Err) and isinstance(res2, Err):
      assert res1.error == res2.error

  (settings(max_examples=35, deadline=None))((given(op=canonical_ops()))(_impl))()


def _typed_identity_pass(phase_label: str) -> TypedCompilerPass[_P, _P]:
  """Construct the Kleisli identity `TypedCompilerPass[_P, _P]`.

  Args:
      phase_label: Identifier tag for the identity pass.

  Returns:
      Identity `TypedCompilerPass[_P, _P]`.
  """
  return TypedCompilerPass(name=f"id_{phase_label}", run_pass=lambda pg: Ok(pg))


def _conformed_identity_pass(phase_label: str) -> ConformedTypedPass[_P, _P, SwitcherooDomainError]:
  """Construct the Kleisli identity `ConformedTypedPass[_P, _P, SwitcherooDomainError]`.

  Args:
      phase_label: Identifier tag for the identity pass.

  Returns:
      Identity `ConformedTypedPass[_P, _P, SwitcherooDomainError]`.
  """
  return ConformedTypedPass(name=PassName(f"id_{phase_label}"), run_pass=lambda pg: Ok(pg))


def test_typed_compiler_pass_kleisli_category_laws_over_cumulative_phases() -> None:
  """Verify Kleisli left identity, right identity, and associativity over cumulative `ProvenGraph` phases."""

  def _impl(
    proven: ProvenGraph[AcyclicSortedPhase],
  ) -> None:
    """Verify Kleisli left identity, right identity, and associativity over cumulative `ProvenGraph` phases.

    Args:
        proven: Generated `ProvenGraph[AcyclicSortedPhase]`.
    """
    manifest_ok: dict[str, tuple[str, ...]] = {"ai.onnx": ("Input", "Output", "Relu", "Sigmoid", "Neg", "Abs")}
    ground_pass = build_grounding_proof_pass(snapshots_path=manifest_ok)
    ground_fail_pass = build_grounding_proof_pass(snapshots_path="__empty_manifest__")

    # Raw TypedCompilerPass Kleisli laws: SCHEMA_PROOF_PASS >>> SHARDING_PROOF_PASS >>> ground_pass
    id_acyclic: TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase] = _typed_identity_pass("acyclic")
    id_schema: TypedCompilerPass[AcyclicAndSchemaPhase, AcyclicAndSchemaPhase] = _typed_identity_pass("schema")

    left_id = compose_typed_passes(id_acyclic, SCHEMA_PROOF_PASS).run_pass(proven)
    direct = SCHEMA_PROOF_PASS.run_pass(proven)
    right_id = compose_typed_passes(SCHEMA_PROOF_PASS, id_schema).run_pass(proven)
    assert left_id == direct
    assert right_id == direct

    assoc_lhs: TypedCompilerPass[AcyclicSortedPhase, FullyVerifiedPhase] = compose_typed_passes(
      compose_typed_passes(SCHEMA_PROOF_PASS, SHARDING_PROOF_PASS),
      ground_pass,
    )
    assoc_rhs: TypedCompilerPass[AcyclicSortedPhase, FullyVerifiedPhase] = compose_typed_passes(
      SCHEMA_PROOF_PASS,
      compose_typed_passes(SHARDING_PROOF_PASS, ground_pass),
    )
    res_lhs = assoc_lhs.run_pass(proven)
    res_rhs = assoc_rhs.run_pass(proven)
    assert res_lhs == res_rhs
    assert isinstance(res_lhs, Ok)

    # Also verify Kleisli associativity on short-circuiting Err path
    err_lhs = compose_typed_passes(
      compose_typed_passes(SCHEMA_PROOF_PASS, SHARDING_PROOF_PASS), ground_fail_pass
    ).run_pass(proven)
    err_rhs = compose_typed_passes(
      SCHEMA_PROOF_PASS, compose_typed_passes(SHARDING_PROOF_PASS, ground_fail_pass)
    ).run_pass(proven)
    assert err_lhs == err_rhs
    assert isinstance(err_lhs, Err)

    # ConformedTypedPass Kleisli laws over SwitcherooDomainError
    cid_acyclic: ConformedTypedPass[AcyclicSortedPhase, AcyclicSortedPhase, SwitcherooDomainError] = (
      _conformed_identity_pass("acyclic")
    )
    cid_schema: ConformedTypedPass[AcyclicAndSchemaPhase, AcyclicAndSchemaPhase, SwitcherooDomainError] = (
      _conformed_identity_pass("schema")
    )
    conf_ground = build_conformed_grounding_pass(snapshots_path=manifest_ok)

    c_left = cid_acyclic.and_then(CONFORMED_SCHEMA_PROOF_PASS)(proven)
    c_direct = CONFORMED_SCHEMA_PROOF_PASS(proven)
    c_right = CONFORMED_SCHEMA_PROOF_PASS.and_then(cid_schema)(proven)
    assert c_left == c_direct
    assert c_right == c_direct

    c_assoc_lhs = CONFORMED_SCHEMA_PROOF_PASS.and_then(CONFORMED_SHARDING_PROOF_PASS).and_then(conf_ground)(proven)
    c_assoc_rhs = CONFORMED_SCHEMA_PROOF_PASS.and_then(CONFORMED_SHARDING_PROOF_PASS.and_then(conf_ground))(proven)
    assert c_assoc_lhs == c_assoc_rhs
    assert isinstance(c_assoc_lhs, Ok)

    id_shard: TypedCompilerPass[AcyclicSchemaShardingPhase, AcyclicSchemaShardingPhase] = _typed_identity_pass("shard")
    shard_res = compose_typed_passes(SCHEMA_PROOF_PASS, SHARDING_PROOF_PASS).run_pass(proven)
    assert isinstance(shard_res, Ok)
    assert id_shard.run_pass(shard_res.value) == Ok(shard_res.value)

  (settings(max_examples=25, deadline=None))((given(proven=proven_acyclic_graphs()))(_impl))()


def test_cumulative_proven_graph_topological_invariants() -> None:
  """Verify cumulative `ProvenGraph` witnesses across all 4 phases maintain topological DAG ordering."""

  def _impl(cum_proven: CumulativeProvenGraph) -> None:
    """Verify cumulative `ProvenGraph` witnesses across all 4 phases maintain topological DAG ordering.

    Args:
        cum_proven: Generated cumulative `ProvenGraph` witness.
    """
    positions = {str(nid): idx for idx, nid in enumerate(cum_proven.ordered_node_ids)}
    for edge in cum_proven.graph.edges:
      assert positions[edge.source] < positions[edge.target]

  (settings(max_examples=20, deadline=None))((given(cum_proven=cumulative_proven_graphs()))(_impl))()
