"""Property-based algebraic law tests for `ml-switcheroo-compiler` v0.0.3 conformed typeclasses."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from hypothesis import given, settings
from hypothesis import strategies as st
from ml_switcheroo_ir import (
  AcyclicSortedPhase,
  DType,
  Eq,
  LogicalGraph,
  LogicalNode,
  Ok,
  ProvenGraph,
  Valid,
)

from ml_switcheroo.core.compiler.compiler_typeclasses import (
  CONFORMED_IR_BYTES_CODEC,
  CONFORMED_IR_JSON_CODEC,
  CONFORMED_IR_YAML_CODEC,
  CONFORMED_LOGICAL_GRAPH_EQ,
  CONFORMED_PROVEN_ACYCLIC_JSON_CODEC,
  FROZEN_TENSOR_ARCHIVE_CODEC,
  FROZEN_TENSOR_ARCHIVE_EQ,
  SCALAR_TANGENT_EQ,
  SCALAR_TANGENT_MONOID,
  DifferentiableOpDictionary,
  FrozenTensorArchive,
  HostOperand,
  MinimalCoreEagerPrimitives,
  ScalarTangentElem,
  TangentKind,
  decode_with_domain_codec,
  derive_core_eager_dictionary,
  evaluate_proven_graph_typeclass,
  verify_core_eager_algebraic_laws,
  verify_core_eager_typeclass,
  verify_jvp_vjp_adjoint_law,
)
from ml_switcheroo.core.compiler.ir import (
  COMPILER_GRAPH_BOUNDARY_CODEC,
  canonicalize_compiler_graph,
)
from ml_switcheroo.types import make_node_id
from tests.laws.strategies import proven_acyclic_graphs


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


@settings(max_examples=40, deadline=None)
@given(a=_scalar_tangents(), b=_scalar_tangents(), c=_scalar_tangents())
def test_scalar_tangent_eq_and_monoid_laws(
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


@settings(max_examples=25, deadline=None)
@given(
  x0=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
  x1=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
  v0=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
  v1=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
  u0=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
)
def test_differentiable_op_jvp_vjp_adjoint_duality_law(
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


@settings(max_examples=25, deadline=None)
@given(proven=proven_acyclic_graphs())
def test_conformed_ir_codecs_and_boundary_isomorphism_laws(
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
  raw_compiler_graph = canonicalize_compiler_graph(proven.graph)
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

  json_wire = CONFORMED_IR_JSON_CODEC.encode(proven.graph)
  json_rt = decode_with_domain_codec(CONFORMED_IR_JSON_CODEC, json_wire)
  assert isinstance(json_rt, Ok)
  assert set(json_rt.value.nodes.keys()) == set(proven.graph.nodes.keys())

  yaml_wire = CONFORMED_IR_YAML_CODEC.encode(proven.graph)
  yaml_rt = decode_with_domain_codec(CONFORMED_IR_YAML_CODEC, yaml_wire)
  assert isinstance(yaml_rt, Ok)
  assert set(yaml_rt.value.nodes.keys()) == set(proven.graph.nodes.keys())

  bytes_wire = CONFORMED_IR_BYTES_CODEC.encode(proven.graph)
  bytes_rt = decode_with_domain_codec(CONFORMED_IR_BYTES_CODEC, bytes_wire)
  assert isinstance(bytes_rt, Ok)
  assert set(bytes_rt.value.nodes.keys()) == set(proven.graph.nodes.keys())

  proven_wire = CONFORMED_PROVEN_ACYCLIC_JSON_CODEC.encode(proven)
  proven_rt = decode_with_domain_codec(CONFORMED_PROVEN_ACYCLIC_JSON_CODEC, proven_wire)
  assert isinstance(proven_rt, Ok)
  ordered_ids = [n.id for n in proven_rt.value.ordered_nodes]
  assert set(ordered_ids) == {n.id for n in proven.ordered_nodes}
  positions = {nid: idx for idx, nid in enumerate(ordered_ids)}
  for edge in proven_rt.value.graph.edges:
    assert positions[edge.source] < positions[edge.target]


@settings(max_examples=25, deadline=None)
@given(
  mapping=st.dictionaries(
    keys=st.text(alphabet="abcdefghij_", min_size=1, max_size=8),
    values=st.lists(
      st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
      min_size=0,
      max_size=6,
    ).map(tuple),
    max_size=5,
  )
)
def test_frozen_tensor_archive_codec_roundtrip_law(
  mapping: dict[str, tuple[float, ...]],
) -> None:
  """Check `FROZEN_TENSOR_ARCHIVE_CODEC` roundtrip and `FROZEN_TENSOR_ARCHIVE_EQ` reflexivity.

  Args:
      mapping: Generated parameter-to-float-tuple dictionary.
  """
  archive = FrozenTensorArchive.from_dict(mapping)
  assert FROZEN_TENSOR_ARCHIVE_EQ.eq(archive, archive)
  encoded = FROZEN_TENSOR_ARCHIVE_CODEC.encode(archive)
  decoded = decode_with_domain_codec(FROZEN_TENSOR_ARCHIVE_CODEC, encoded)
  assert isinstance(decoded, Ok)
  assert FROZEN_TENSOR_ARCHIVE_EQ.eq(decoded.value, archive)
  assert decoded.value.to_dict() == mapping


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


def test_core_eager_typeclass_laws_and_proven_evaluator() -> None:
  """Check `CoreEagerDictionary` algebraic laws and `evaluate_proven_graph_typeclass` over `ProvenGraph`."""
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
  eager_dict = verify_core_eager_typeclass(derive_core_eager_dictionary(primitives))
  approx_eq: Eq[npt.NDArray[np.float64]] = Eq(eq=lambda lhs, rhs: bool(np.allclose(lhs, rhs, atol=1e-5)))
  law_res = verify_core_eager_algebraic_laws(eager_dict, approx_eq, label="numpy_mcd")
  assert isinstance(law_res, Valid)

  graph = LogicalGraph(name="eval_dag")
  graph.nodes["x"] = LogicalNode(id="x", op_type="Input", shape_metadata=(2,), dtype=DType.float64)
  graph.nodes["y"] = LogicalNode(id="y", op_type="Exp", inputs=["x"], shape_metadata=(2,), dtype=DType.float64)
  graph.add_edge("x", "y")
  graph.inputs = ["x"]
  graph.outputs = ["y"]
  proven: ProvenGraph[AcyclicSortedPhase] = ProvenGraph(
    graph=graph,
    ordered_nodes=(graph.nodes["x"], graph.nodes["y"]),
  )

  x_id = make_node_id("x")
  y_id = make_node_id("y")
  out_res = evaluate_proven_graph_typeclass(
    proven,
    {x_id: np.array([0.0, 1.0], dtype=np.float64)},
    eager_dict,
  )
  assert isinstance(out_res, Ok)
  assert y_id in out_res.value
  assert math.isclose(float(out_res.value[y_id][0]), 1.0, rel_tol=1e-6)
  assert math.isclose(float(out_res.value[y_id][1]), math.e, rel_tol=1e-6)
