"""Property-based laws for `CheckedIso`, `FrontendDialectContract`, and dialect conversion commutativity."""

from __future__ import annotations

import libcst as cst
from hypothesis import given, settings
from hypothesis import strategies as st
from ml_switcheroo_compiler.contracts.frontend_dialect import TensorTree
from ml_switcheroo_compiler.contracts.iso import (
  CheckedIso,
  compose_checked_iso,
  identity_checked_iso,
  invert_checked_iso,
  verify_checked_iso_laws,
)
from ml_switcheroo_compiler.core.errors import CompilerDomainError
from ml_switcheroo_ir import AcyclicSortedPhase, Eq, LogicalGraph, LogicalNode, Ok, ProvenGraph, Result, Valid
from ml_switcheroo_ir.typeclasses import STR_EQ

from ml_switcheroo.core.compiler.backends.ir import (
  PROVEN_GRAPH_JSON_IR_ISO,
  PROVEN_GRAPH_PYTHON_IR_ISO,
)
from ml_switcheroo.core.compiler.backends.mlir_backend import build_mlir_module_graph_iso
from ml_switcheroo.core.compiler.isa import (
  IsaModule,
  IsaNode,
  build_nvidia_sass_isa_graph_iso,
  build_rdna_isa_graph_iso,
)
from ml_switcheroo.core.ir_bridge.lifting import build_cst_proven_graph_iso
from ml_switcheroo.core.mlir.cst import ModuleNode
from ml_switcheroo.core.mlir.types import MLIR_TYPE_STR_ISO, MLIRType
from ml_switcheroo.core.typeclass_instances import EQ_MLIR_TYPE
from ml_switcheroo.frameworks.dialect_contracts import (
  COMPILER_TENSOR_EQ,
  EXECUTABLE_DIALECT_CONTRACTS,
  FLAX_NNX_DIALECT_CONTRACT,
  JAX_DIALECT_CONTRACT,
  KERAS_DIALECT_CONTRACT,
  MLX_DIALECT_CONTRACT,
  NUMPY_DIALECT_CONTRACT,
  PAXML_DIALECT_CONTRACT,
  TORCH_DIALECT_CONTRACT,
  DialectModuleState,
  build_dialect_equality_witnesses,
  build_dialect_law_samples,
  verify_dialect_conversion_commutativity,
  verify_frontend_dialect_laws,
  verify_registered_dialect_contract,
)
from ml_switcheroo.semantics.arguments import (
  HWIO_TO_OIHW_WEIGHT_SHAPE_ISO,
  NCHW_TO_NHWC_SHAPE_ISO,
  NHWC_TO_NCHW_SHAPE_ISO,
  OIHW_TO_HWIO_WEIGHT_SHAPE_ISO,
)
from ml_switcheroo.semantics.casting import (
  JAX_CANONICAL_DTYPE_ISO,
  JAX_TO_TORCH_DTYPE_ISO,
  TORCH_CANONICAL_DTYPE_ISO,
  TORCH_TO_JAX_DTYPE_ISO,
)
from ml_switcheroo.semantics.manager import SemanticsManager
from tests.laws.strategies import mlir_types

_TUPLE_INT_EQ: Eq[tuple[int, ...]] = Eq(eq=lambda a, b: a == b)
_PROVEN_NODE_SET_EQ: Eq[ProvenGraph[AcyclicSortedPhase]] = Eq(
  eq=lambda a, b: (
    [(n.id, n.op_type) for n in a.ordered_nodes] == [(n.id, n.op_type) for n in b.ordered_nodes]
    and set(a.graph.inputs) == set(b.graph.inputs)
    and set(a.graph.outputs) == set(b.graph.outputs)
  )
)
_GRAPH_OP_SEQ_EQ: Eq[LogicalGraph] = Eq(
  eq=lambda a, b: [n.op_type for n in a.nodes.values()] == [n.op_type for n in b.nodes.values()]
)


def test_mlir_type_str_checked_iso_laws() -> None:
  """Verify `MLIR_TYPE_STR_ISO` satisfies `verify_checked_iso_laws` across generated `MLIRType` trees."""

  def _impl(mlir_t: MLIRType) -> None:
    """Verify `MLIR_TYPE_STR_ISO` satisfies `verify_checked_iso_laws` across generated `MLIRType` trees.

    Args:
        mlir_t: Generated `MLIRType` tree.
    """
    enc = MLIR_TYPE_STR_ISO.to_target(mlir_t)
    assert isinstance(enc, Ok)
    res = verify_checked_iso_laws(
      MLIR_TYPE_STR_ISO,
      EQ_MLIR_TYPE,
      STR_EQ,
      (mlir_t,),
      (enc.value,),
      label="mlir_type_str_iso",
    )
    assert isinstance(res, Valid)

  (settings(max_examples=35, deadline=None))((given(mlir_t=mlir_types()))(_impl))()


def test_nchw_nhwc_and_weight_layout_checked_iso_laws() -> None:
  """Verify `NCHW <-> NHWC` and `OIHW <-> HWIO` shape permutation `CheckedIso` roundtrip and composition laws."""

  def _impl(d0: int, d1: int, d2: int, d3: int) -> None:
    """Verify `NCHW <-> NHWC` and `OIHW <-> HWIO` shape permutation `CheckedIso` roundtrip and composition laws.

    Args:
        d0: First tensor dimension extent.
        d1: Second tensor dimension extent.
        d2: Third tensor dimension extent.
        d3: Fourth tensor dimension extent.
    """
    nchw = (d0, d1, d2, d3)
    nhwc = (d0, d2, d3, d1)
    res_act = verify_checked_iso_laws(
      NCHW_TO_NHWC_SHAPE_ISO,
      _TUPLE_INT_EQ,
      _TUPLE_INT_EQ,
      (nchw,),
      (nhwc,),
      label="nchw_nhwc_iso",
    )
    assert isinstance(res_act, Valid)

    hwio = (d2, d3, d1, d0)
    res_w = verify_checked_iso_laws(
      OIHW_TO_HWIO_WEIGHT_SHAPE_ISO,
      _TUPLE_INT_EQ,
      _TUPLE_INT_EQ,
      (nchw,),
      (hwio,),
      label="oihw_hwio_iso",
    )
    assert isinstance(res_w, Valid)

    roundtrip_iso = compose_checked_iso(NCHW_TO_NHWC_SHAPE_ISO, NHWC_TO_NCHW_SHAPE_ISO)
    expected_id: CheckedIso[tuple[int, ...], tuple[int, ...]] = identity_checked_iso()
    assert roundtrip_iso.to_target(nchw) == expected_id.to_target(nchw)
    assert compose_checked_iso(OIHW_TO_HWIO_WEIGHT_SHAPE_ISO, HWIO_TO_OIHW_WEIGHT_SHAPE_ISO).to_target(nchw) == Ok(nchw)

  (settings(max_examples=35, deadline=None))(
    (
      given(
        d0=st.integers(min_value=1, max_value=16),
        d1=st.integers(min_value=1, max_value=16),
        d2=st.integers(min_value=1, max_value=16),
        d3=st.integers(min_value=1, max_value=16),
      )
    )(_impl)
  )()


def test_dtype_bijection_checked_iso_laws() -> None:
  """Verify `TORCH_CANONICAL_DTYPE_ISO`, `JAX_CANONICAL_DTYPE_ISO`, and `TORCH_TO_JAX_DTYPE_ISO` roundtrip laws."""
  torch_samples = ("torch.float32", "torch.float64", "torch.int32", "torch.int64", "torch.bool")
  canon_samples = ("float32", "float64", "int32", "int64", "bool")
  jax_samples = ("jnp.float32", "jnp.float64", "jnp.int32", "jnp.int64", "jnp.bool_")

  assert isinstance(
    verify_checked_iso_laws(TORCH_CANONICAL_DTYPE_ISO, STR_EQ, STR_EQ, torch_samples, canon_samples, label="torch_dt"),
    Valid,
  )
  assert isinstance(
    verify_checked_iso_laws(JAX_CANONICAL_DTYPE_ISO, STR_EQ, STR_EQ, jax_samples, canon_samples, label="jax_dt"),
    Valid,
  )
  assert isinstance(
    verify_checked_iso_laws(TORCH_TO_JAX_DTYPE_ISO, STR_EQ, STR_EQ, torch_samples, jax_samples, label="torch_jax_dt"),
    Valid,
  )
  assert isinstance(
    verify_checked_iso_laws(
      invert_checked_iso(JAX_TO_TORCH_DTYPE_ISO),
      STR_EQ,
      STR_EQ,
      torch_samples,
      jax_samples,
      label="inv_jax_torch_dt",
    ),
    Valid,
  )


def test_cst_mlir_ir_and_isa_checked_iso_laws() -> None:
  """Verify `verify_checked_iso_laws` across `CST <-> IR`, `Python/JSON IR <-> IR`, `MLIR <-> IR`, and `ISA <-> IR`."""
  sem = SemanticsManager()

  # 1. Python/JSON IR <-> ProvenGraph[AcyclicSortedPhase]
  base_graph = LogicalGraph(
    name="IsoNet",
    nodes={
      "x": LogicalNode(id="x", op_type="Input"),
      "r": LogicalNode(id="r", op_type="Relu", inputs=["x"]),
      "out": LogicalNode(id="out", op_type="Output", inputs=["r"]),
    },
    inputs=["x"],
    outputs=["out"],
  )
  base_graph.add_edge("x", "r")
  base_graph.add_edge("r", "out")
  proven_sample: ProvenGraph[AcyclicSortedPhase] = ProvenGraph.mint(
    base_graph,
    ordered_nodes=(base_graph.nodes["x"], base_graph.nodes["r"], base_graph.nodes["out"]),
  )

  py_ir_res = PROVEN_GRAPH_PYTHON_IR_ISO.to_target(proven_sample)
  assert isinstance(py_ir_res, Ok)
  py_ir_eq: Eq[str] = Eq(
    eq=lambda lhs, rhs: PROVEN_GRAPH_PYTHON_IR_ISO.from_target(lhs) == PROVEN_GRAPH_PYTHON_IR_ISO.from_target(rhs)
  )
  assert isinstance(
    verify_checked_iso_laws(
      PROVEN_GRAPH_PYTHON_IR_ISO,
      _PROVEN_NODE_SET_EQ,
      py_ir_eq,
      (proven_sample,),
      (py_ir_res.value,),
      label="proven_python_ir_iso",
    ),
    Valid,
  )

  json_ir_res = PROVEN_GRAPH_JSON_IR_ISO.to_target(proven_sample)
  assert isinstance(json_ir_res, Ok)
  json_ir_eq: Eq[str] = Eq(
    eq=lambda lhs, rhs: PROVEN_GRAPH_JSON_IR_ISO.from_target(lhs) == PROVEN_GRAPH_JSON_IR_ISO.from_target(rhs)
  )
  assert isinstance(
    verify_checked_iso_laws(
      PROVEN_GRAPH_JSON_IR_ISO,
      _PROVEN_NODE_SET_EQ,
      json_ir_eq,
      (proven_sample,),
      (json_ir_res.value,),
      label="proven_json_ir_iso",
    ),
    Valid,
  )

  # 2. CST <-> ProvenGraph[AcyclicSortedPhase]
  cst_iso = build_cst_proven_graph_iso("torch", semantics=sem)
  lowered_cst = cst_iso.from_target(proven_sample)
  assert isinstance(lowered_cst, Ok)
  lifted_proven = cst_iso.to_target(lowered_cst.value)
  assert isinstance(lifted_proven, Ok)
  cst_eq: Eq[cst.Module] = Eq(eq=lambda m1, m2: cst_iso.to_target(m1) == cst_iso.to_target(m2))
  assert isinstance(
    verify_checked_iso_laws(
      cst_iso,
      cst_eq,
      _PROVEN_NODE_SET_EQ,
      (lowered_cst.value,),
      (lifted_proven.value,),
      label="cst_proven_iso",
    ),
    Valid,
  )

  # 3. MLIR <-> LogicalGraph
  mlir_iso = build_mlir_module_graph_iso(semantics=sem)
  mlir_mod_res = mlir_iso.from_target(base_graph)
  assert isinstance(mlir_mod_res, Ok)
  mlir_graph_res = mlir_iso.to_target(mlir_mod_res.value)
  assert isinstance(mlir_graph_res, Ok)
  mlir_mod_eq: Eq[ModuleNode] = Eq(eq=lambda m1, m2: len(m1.body.operations) == len(m2.body.operations))
  assert isinstance(
    verify_checked_iso_laws(
      mlir_iso,
      mlir_mod_eq,
      _GRAPH_OP_SEQ_EQ,
      (mlir_mod_res.value,),
      (mlir_graph_res.value,),
      label="mlir_graph_iso",
    ),
    Valid,
  )

  # 4. NVIDIA SASS & AMD RDNA ISA <-> LogicalGraph
  isa_graph = LogicalGraph(
    name="DecompiledModel",
    nodes={
      "a": LogicalNode(id="a", op_type="Input"),
      "b": LogicalNode(id="b", op_type="Input"),
      "add": LogicalNode(id="add", op_type="Add", inputs=["a", "b"]),
    },
    inputs=["a", "b"],
    outputs=["add"],
  )
  isa_graph.add_edge("a", "add")
  isa_graph.add_edge("b", "add")

  def _isa_instruction_lines(mod: IsaModule[IsaNode]) -> list[str]:
    """Extract canonical non-comment instruction lines from an `IsaModule`.

    Args:
        mod: Hardware `IsaModule` CST.

    Returns:
        Ordered list of trimmed instruction lines.
    """
    return [
      line.strip() for line in mod.to_text().splitlines() if line.strip() and not line.strip().startswith(("//", ";"))
    ]

  isa_mod_eq: Eq[IsaModule[IsaNode]] = Eq(eq=lambda m1, m2: _isa_instruction_lines(m1) == _isa_instruction_lines(m2))

  sass_iso = build_nvidia_sass_isa_graph_iso(semantics=sem)
  sass_mod = sass_iso.from_target(isa_graph)
  assert isinstance(sass_mod, Ok)
  sass_lifted = sass_iso.to_target(sass_mod.value)
  assert isinstance(sass_lifted, Ok)
  assert isinstance(
    verify_checked_iso_laws(
      sass_iso,
      isa_mod_eq,
      _GRAPH_OP_SEQ_EQ,
      (sass_mod.value,),
      (sass_lifted.value,),
      label="sass_isa_iso",
    ),
    Valid,
  )

  rdna_iso = build_rdna_isa_graph_iso(semantics=sem)
  rdna_mod = rdna_iso.from_target(isa_graph)
  assert isinstance(rdna_mod, Ok)
  rdna_lifted = rdna_iso.to_target(rdna_mod.value)
  assert isinstance(rdna_lifted, Ok)
  assert isinstance(
    verify_checked_iso_laws(
      rdna_iso,
      isa_mod_eq,
      _GRAPH_OP_SEQ_EQ,
      (rdna_mod.value,),
      (rdna_lifted.value,),
      label="rdna_isa_iso",
    ),
    Valid,
  )


def test_frontend_dialect_laws_and_conversion_commutativity() -> None:
  """Verify `verify_frontend_dialect_laws` across all 8 dialects and `verify_dialect_conversion_commutativity`."""
  prefix_map = {
    "torch": "torch",
    "pytorch": "torch",
    "jax": "jnp",
    "flax_nnx": "jnp",
    "mlx": "mx",
    "keras": "keras",
    "tensorflow": "tf",
    "numpy": "np",
    "paxml": "jnp",
  }
  eq_witnesses = build_dialect_equality_witnesses()
  for dialect_key, contract in EXECUTABLE_DIALECT_CONTRACTS.items():
    assert isinstance(verify_registered_dialect_contract(dialect_key), Valid)
    samples = build_dialect_law_samples(contract.dialect_name, prefix_map[dialect_key])
    assert isinstance(verify_frontend_dialect_laws(contract, eq_witnesses, samples), Valid)

  dialect_pairs = (
    (TORCH_DIALECT_CONTRACT, JAX_DIALECT_CONTRACT),
    (JAX_DIALECT_CONTRACT, TORCH_DIALECT_CONTRACT),
    (TORCH_DIALECT_CONTRACT, MLX_DIALECT_CONTRACT),
    (NUMPY_DIALECT_CONTRACT, KERAS_DIALECT_CONTRACT),
    (FLAX_NNX_DIALECT_CONTRACT, PAXML_DIALECT_CONTRACT),
  )
  for src_c, dst_c in dialect_pairs:
    src_samples = build_dialect_law_samples(src_c.dialect_name, prefix_map[src_c.dialect_name])
    target_dialect_name = dst_c.dialect_name

    def _translate_to_target(
      params: TensorTree,
      buffers: TensorTree,
      _target: str = target_dialect_name,
    ) -> Result[CompilerDomainError, DialectModuleState]:
      """Reconstruct target `DialectModuleState` from `(params, buffers)` `TensorTree`s.

      Args:
          params: Parameter `TensorTree` converted to target dialect.
          buffers: Buffer `TensorTree` converted to target dialect.
          _target: Bound target dialect identifier.

      Returns:
          `Ok(DialectModuleState)` targeting `_target`.
      """
      return Ok(DialectModuleState(_target, params, buffers))

    comm_res = verify_dialect_conversion_commutativity(
      src_c,
      dst_c,
      src_samples.sample_modules[0],
      _translate_to_target,
      src_samples.sample_inputs,
      COMPILER_TENSOR_EQ,
    )
    assert isinstance(comm_res, Valid)
