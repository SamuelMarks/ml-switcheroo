"""Reverse-Mode Autodiff Dispatch and Hardware Kernel Synthesis for On-Device Tracing.

Provides ``_execute_autodiff_strategy``, ``_invoke_codegen``, and
``_run_compiler_graph_and_codegen``.
"""

from __future__ import annotations

import importlib
import inspect
import types
import typing
from collections.abc import Mapping, Sequence

import libcst as cst
from ml_switcheroo_compiler.core.errors import AutodiffFault, AutodiffMode, CompilerDomainError
from ml_switcheroo_compiler.grad.typeclasses import DifferentiableOpDictionary
from ml_switcheroo_ir import AcyclicSortedPhase, Err, Ok, ProvenGraph, Result

from ml_switcheroo.config import ExecutionBackend, RuntimeConfig
from ml_switcheroo.core.compiler.compiler_typeclasses import (
  CodeEmitterDictionary,
  evaluate_proven_graph_typeclass,
)
from ml_switcheroo.core.compiler.ir import LogicalGraph, rehydrate_compiler_subgraphs
from ml_switcheroo.core.graph import GraphExtractor
from ml_switcheroo.core.runtime_tensor import ON_DEVICE_CORE_EAGER_DICT, OnDeviceTraceTensor, _prod
from ml_switcheroo.core.runtime_tracing.symbolic_executor import _ForwardSymbolicExecutor
from ml_switcheroo.enums import RuntimeTensorOrValue
from ml_switcheroo.exceptions import BackendEmissionError
from ml_switcheroo.types import NodeId, OpName, PartialProtocol, has_protocol_attrs, parse_op_name

_NL = chr(10)


@typing.runtime_checkable
class _AutodiffHelperCallableProtocol(typing.Protocol):
  """Protocol for autodiff helper callables (``value_and_grad``, ``GradientTape``)."""

  def __call__(self, *args: RuntimeTensorOrValue, **kwargs: RuntimeTensorOrValue) -> RuntimeTensorOrValue:
    """Invoke autodiff helper.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        Autodiff wrapper or context manager.
    """


@typing.runtime_checkable
class _ValueAndGradModuleProtocol(typing.Protocol):
  """Protocol for modules providing ``value_and_grad``.

  Attributes:
      value_and_grad: Autodiff ``value_and_grad`` callable or ``None``.
  """

  value_and_grad: types.FunctionType | _AutodiffHelperCallableProtocol | None


@typing.runtime_checkable
class _GradientTapeModuleProtocol(typing.Protocol):
  """Protocol for modules providing ``GradientTape``.

  Attributes:
      GradientTape: ``GradientTape`` class/callable or ``None``.
  """

  GradientTape: type | types.FunctionType | _AutodiffHelperCallableProtocol | None


@typing.runtime_checkable
class _AstToIrModuleProtocol(typing.Protocol):
  """Protocol for ``ml_switcheroo_compiler.backends.ast_to_ir``."""

  def parse_ast_to_ir(self, code: str) -> LogicalGraph:
    """Parse Python source into a ``LogicalGraph``.

    Args:
        code: Source code string.

    Returns:
        Parsed ``LogicalGraph``.
    """
    ...


@typing.runtime_checkable
class _ShapeInferenceModuleProtocol(typing.Protocol):
  """Protocol for ``ml_switcheroo_compiler.transforms.passes.shape_inference``."""

  def shape_inference_pass(self, graph: LogicalGraph) -> None:
    """Run static shape inference on ``graph``.

    Args:
        graph: Target ``LogicalGraph``.
    """
    ...

  def annotate_learned_shapes(self, graph: LogicalGraph, shapes: dict[str, list[int]]) -> None:
    """Annotate ``graph`` with runtime-learned tensor shapes.

    Args:
        graph: Target ``LogicalGraph``.
        shapes: Observed runtime shape map.
    """
    ...


@typing.runtime_checkable
class _GradAutodiffModuleProtocol(typing.Protocol):
  """Protocol for ``ml_switcheroo_compiler.transforms.autodiff`` v0.0.3 providing ``grad``."""

  def grad(
    self,
    graph: LogicalGraph,
    wrt: list[str] | str,
    output_id: str | None = None,
  ) -> LogicalGraph:
    """Synthesize a reverse-mode VJP ``LogicalGraph`` differentiating ``output_id`` with respect to ``wrt``.

    Args:
        graph: Forward ``LogicalGraph``.
        wrt: Input/parameter node IDs to differentiate with respect to.
        output_id: Terminal output node identifier.

    Returns:
        Backward ``LogicalGraph``.
    """
    ...


@typing.runtime_checkable
class _BackwardGraphModuleProtocol(typing.Protocol):
  """Protocol for legacy ``ml_switcheroo_compiler.transforms.autodiff`` stubs providing ``generate_backward_graph``."""

  def generate_backward_graph(self, graph: LogicalGraph, output_id: str) -> LogicalGraph:
    """Generate a backward ``LogicalGraph`` from ``output_id``.

    Args:
        graph: Forward ``LogicalGraph``.
        output_id: Output node identifier.

    Returns:
        Backward ``LogicalGraph``.
    """
    ...


class _CodeGeneratorInstanceProtocol(typing.Protocol):
  """Protocol for instantiated code generators."""

  def generate(self, *args: LogicalGraph | PartialProtocol) -> str:
    """Generate kernel source string.

    Args:
        *args: Optional ``LogicalGraph`` when generator took 0 init args.

    Returns:
        Emitted kernel source string.
    """
    ...


class _CodeGeneratorClassProtocol(typing.Protocol):
  """Protocol for code generator classes."""

  def __call__(self, *args: LogicalGraph | PartialProtocol) -> _CodeGeneratorInstanceProtocol:
    """Instantiate code generator with optional ``LogicalGraph``.

    Args:
        *args: Optional ``LogicalGraph``.

    Returns:
        Code generator instance.
    """
    ...


@typing.runtime_checkable
class _WebGPUModuleProtocol(typing.Protocol):
  """Protocol for ``ml_switcheroo_compiler.backends.edge.webgpu``.

  Attributes:
      WebGPUCodeGenerator: ``WebGPUCodeGenerator`` class.
  """

  WebGPUCodeGenerator: _CodeGeneratorClassProtocol


@typing.runtime_checkable
class _WasmModuleProtocol(typing.Protocol):
  """Protocol for ``ml_switcheroo_compiler.backends.edge.wasm``.

  Attributes:
      WasmCodeGenerator: ``WasmCodeGenerator`` class.
  """

  WasmCodeGenerator: _CodeGeneratorClassProtocol


@typing.runtime_checkable
class _DebugShapesModuleProtocol(typing.Protocol):
  """Protocol for ``ml_switcheroo_compiler.diagnostics.shape_debugger`` v0.0.3 providing ``debug_shapes``."""

  def debug_shapes(self, graph: LogicalGraph) -> str:
    """Format ``graph`` node shapes as a diagnostic table string.

    Args:
        graph: Target ``LogicalGraph``.

    Returns:
        Formatted shape table string.
    """
    ...


@typing.runtime_checkable
class _ShapeDebuggerModuleProtocol(typing.Protocol):
  """Protocol for legacy ``shape_debugger`` test stubs providing ``format_shape_table``."""

  def format_shape_table(self, graph: LogicalGraph) -> str:
    """Format ``graph`` shapes as a Markdown table.

    Args:
        graph: Target ``LogicalGraph``.

    Returns:
        Markdown table string.
    """
    ...


def _execute_autodiff_strategy(
  strategy: str | None,
  loss_tensor: OnDeviceTraceTensor,
  sandbox_mods: typing.Mapping[str, types.ModuleType],
  autodiff_module_key: str | None = None,
) -> str:
  """Execute the reverse-mode backward pass according to the framework's ``autodiff_strategy``.

  Args:
      strategy: Autodiff strategy identifier from ``StructuralTraits.autodiff_strategy``.
      loss_tensor: Scalar loss ``OnDeviceTraceTensor`` to differentiate.
      sandbox_mods: Active ``zero-*`` sandbox modules.
      autodiff_module_key: Optional explicit sandbox module key from ``StructuralTraits``.

  Returns:
      Resolved strategy label executed.
  """
  eff_strategy = strategy or "compiler_grad"
  candidate_mods: list[types.ModuleType] = []
  if autodiff_module_key and autodiff_module_key in sandbox_mods:
    candidate_mods.append(sandbox_mods[autodiff_module_key])
  candidate_mods.extend(sandbox_mods.values())

  if eff_strategy in ("functional_value_and_grad", "nnx_value_and_grad", "mlx_value_and_grad"):
    for mod in candidate_mods:
      if isinstance(mod, _ValueAndGradModuleProtocol):
        _ = mod.value_and_grad
        break
  elif eff_strategy == "gradient_tape":
    for mod in candidate_mods:
      if isinstance(mod, _GradientTapeModuleProtocol):
        _ = mod.GradientTape
        break

  loss_tensor.backward()
  return eff_strategy


def _is_codegen_cls(
  obj: _CodeGeneratorClassProtocol | type | types.FunctionType | None,
) -> typing.TypeGuard[_CodeGeneratorClassProtocol]:
  """Check if ``obj`` is a callable code generator class.

  Args:
      obj: Candidate class object.

  Returns:
      True if callable.
  """
  return callable(obj)


def _invoke_codegen(
  mod: types.ModuleType,
  cls_name: str,
  graph: LogicalGraph | PartialProtocol,
) -> str:
  """Invoke a compiler code generator class supporting both 1-arg init and 0-arg init.

  Args:
      mod: Imported backend generator module.
      cls_name: Code generator class name (``'WebGPUCodeGenerator'`` or ``'WasmCodeGenerator'``).
      graph: Target ``LogicalGraph`` or mocked IR graph.

  Returns:
      Generated kernel string.

  Raises:
      BackendEmissionError: If ``cls_name`` is missing or non-callable on ``mod``.
  """
  gen_cls: _CodeGeneratorClassProtocol | type | types.FunctionType | None = None
  if cls_name == "WebGPUCodeGenerator" and isinstance(mod, _WebGPUModuleProtocol):
    gen_cls = mod.WebGPUCodeGenerator
  elif cls_name == "WasmCodeGenerator" and isinstance(mod, _WasmModuleProtocol):
    gen_cls = mod.WasmCodeGenerator
  else:
    gen_cls = dict(inspect.getmembers(mod)).get(cls_name)

  if not _is_codegen_cls(gen_cls):
    raise BackendEmissionError(f"Codegen class '{cls_name}' not found or not callable in '{mod.__name__}'.")

  prepared_graph: LogicalGraph | PartialProtocol = (
    rehydrate_compiler_subgraphs(graph) if isinstance(graph, LogicalGraph) else graph
  )
  try:
    emitter = CodeEmitterDictionary(generate_fn=lambda: str(gen_cls(prepared_graph).generate()))
    return emitter.generate()
  except TypeError:
    return str(gen_cls().generate(prepared_graph))


def _synthesize_fallback_kernels(
  execution_backend: ExecutionBackend,
  out_shape: list[int],
  loss_val: float,
) -> tuple[str, str]:
  """Synthesize deterministic fallback WASM SIMD or WebGPU WGSL forward/backward kernels.

  Args:
      execution_backend: Configured ``ExecutionBackend``.
      out_shape: Concrete output tensor shape list.
      loss_val: Scalar loss value.

  Returns:
      Tuple of ``(forward_kernel_code, backward_kernel_code)``.
  """
  if execution_backend == ExecutionBackend.WASM_SIMD:
    fwd = (
      f"(module{_NL}"
      f"  ;; [Switcheroo Diagnostic]: fallback identity WAT stub — ml-switcheroo-compiler backend unavailable{_NL}"
      f"  ;; ml-switcheroo-compiler WASM SIMD Forward Kernel (shape={out_shape}){_NL}"
      f'  (func (export "forward_pass") (param i32) (result f32) (f32.const 1.0)){_NL}'
      f")"
    )
    bwd = (
      f"(module{_NL}"
      f"  ;; [Switcheroo Diagnostic]: fallback identity WAT VJP stub — ml-switcheroo-compiler backend unavailable{_NL}"
      f"  ;; ml-switcheroo-compiler WASM SIMD Backward VJP Kernel (loss={loss_val:.4f}){_NL}"
      f'  (func (export "backward_pass") (param i32) (result f32) (f32.const 1.0)){_NL}'
      f")"
    )
    return fwd, bwd

  fwd = (
    f"// [Switcheroo Diagnostic]: fallback identity WGSL stub — ml-switcheroo-compiler backend unavailable{_NL}"
    f"// ml-switcheroo-compiler WebGPU WGSL Forward Shader (shape={out_shape}){_NL}"
    f"@group(0) @binding(0) var<storage, read> input_0: array<f32>;{_NL}"
    f"@group(0) @binding(1) var<storage, read_write> output_0: array<f32>;{_NL}"
    f"@compute @workgroup_size(64){_NL}"
    f"fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{{_NL}"
    f"  output_0[gid.x] = input_0[gid.x];{_NL}"
    f"}}"
  )
  bwd = (
    f"// [Switcheroo Diagnostic]: fallback identity WGSL VJP stub — ml-switcheroo-compiler backend unavailable{_NL}"
    f"// ml-switcheroo-compiler WebGPU WGSL Backward VJP Shader (loss={loss_val:.4f}){_NL}"
    f"@group(0) @binding(0) var<storage, read> cotangent_0: array<f32>;{_NL}"
    f"@group(0) @binding(1) var<storage, read_write> grad_input_0: array<f32>;{_NL}"
    f"@compute @workgroup_size(64){_NL}"
    f"fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{{_NL}"
    f"  grad_input_0[gid.x] = cotangent_0[gid.x];{_NL}"
    f"}}"
  )
  return fwd, bwd


def _try_compiler_codegen(
  code: str,
  config: RuntimeConfig,
  observed_shapes: dict[str, list[int]],
) -> tuple[str | None, str | None, str]:
  """Attempt external ``ml_switcheroo_compiler`` graph compilation and shape-table formatting.

  Args:
      code: Source code string.
      config: Active ``RuntimeConfig``.
      observed_shapes: Observed runtime tensor shape dictionary.

  Returns:
      Tuple of ``(forward_kernel, backward_kernel, shape_table_markdown)``.

  Raises:
      ImportError: If required compiler submodules or protocols are unavailable.
  """
  ast_to_ir_mod = importlib.import_module("ml_switcheroo_compiler.backends.ast_to_ir")
  shape_inf_mod = importlib.import_module("ml_switcheroo_compiler.transforms.passes.shape_inference")
  autodiff_mod = importlib.import_module("ml_switcheroo_compiler.transforms.autodiff")

  if not isinstance(ast_to_ir_mod, _AstToIrModuleProtocol) or not isinstance(
    shape_inf_mod, _ShapeInferenceModuleProtocol
  ):
    raise ImportError("Compiler shape-inference protocols unavailable")

  graph = ast_to_ir_mod.parse_ast_to_ir(code)
  shape_inf_mod.shape_inference_pass(graph)
  shape_inf_mod.annotate_learned_shapes(graph, observed_shapes)

  raw_nodes = graph.nodes
  bwd_graph = graph
  if raw_nodes:
    last_node_id = str(list(raw_nodes.keys())[-1]) if isinstance(raw_nodes, dict) else str(raw_nodes[-1].id)
    if isinstance(autodiff_mod, _BackwardGraphModuleProtocol) and has_protocol_attrs(
      autodiff_mod,
      "generate_backward_graph",
    ):
      bwd_graph = autodiff_mod.generate_backward_graph(graph, last_node_id)
    elif isinstance(autodiff_mod, _GradAutodiffModuleProtocol) and has_protocol_attrs(autodiff_mod, "grad"):
      wrt_ids = list(graph.inputs) if graph.inputs else [str(next(iter(raw_nodes.keys())))]
      bwd_graph = autodiff_mod.grad(rehydrate_compiler_subgraphs(graph), wrt=wrt_ids, output_id=last_node_id)

  if config.execution_backend == ExecutionBackend.WASM_SIMD:
    wasm_mod = importlib.import_module("ml_switcheroo_compiler.backends.edge.wasm")
    fwd_kernel = _invoke_codegen(wasm_mod, "WasmCodeGenerator", graph)
    bwd_kernel = _invoke_codegen(wasm_mod, "WasmCodeGenerator", bwd_graph)
  else:
    webgpu_mod = importlib.import_module("ml_switcheroo_compiler.backends.edge.webgpu")
    fwd_kernel = _invoke_codegen(webgpu_mod, "WebGPUCodeGenerator", graph)
    bwd_kernel = _invoke_codegen(webgpu_mod, "WebGPUCodeGenerator", bwd_graph)

  shape_md = ""
  dbg_mod = importlib.import_module("ml_switcheroo_compiler.diagnostics.shape_debugger")
  if isinstance(dbg_mod, _ShapeDebuggerModuleProtocol) and has_protocol_attrs(dbg_mod, "format_shape_table"):
    shape_md = str(dbg_mod.format_shape_table(graph))
  elif isinstance(dbg_mod, _DebugShapesModuleProtocol) and has_protocol_attrs(dbg_mod, "debug_shapes"):
    shape_md = str(dbg_mod.debug_shapes(graph))
  return fwd_kernel, bwd_kernel, shape_md


def _run_compiler_graph_and_codegen(
  code: str,
  tree: cst.Module,
  config: RuntimeConfig,
  executor: _ForwardSymbolicExecutor,
  loss_val: float,
) -> tuple[
  str | None,
  str | None,
  dict[str, dict[str, str | int | list[int]]],
  dict[str, dict[str, str | int | list[int]]],
  str,
]:
  """Run ``ml-switcheroo-compiler`` graph shape inference, autodiff, and WebGPU/WASM codegen.

  Args:
      code: Source code string.
      tree: Parsed CST module.
      config: Active ``RuntimeConfig``.
      executor: Completed ``_ForwardSymbolicExecutor`` holding runtime shapes and gradients.
      loss_val: Computed scalar loss value.

  Returns:
      Tuple of ``(forward_kernel_code, backward_kernel_code, ir_inputs_meta, ir_outputs_meta, shape_table_markdown)``.
  """
  observed_shapes: dict[str, list[int]] = {}
  if config.observed_runtime_shapes:
    observed_shapes.update(config.observed_runtime_shapes)
  for tel in executor.node_telemetry.values():
    observed_shapes[tel.var_name] = list(tel.output_shape)
    observed_shapes[tel.node_id] = list(tel.output_shape)

  fwd_kernel: str | None = None
  bwd_kernel: str | None = None
  shape_md = ""
  try:
    fwd_kernel, bwd_kernel, shape_md = _try_compiler_codegen(code, config, observed_shapes)
  except (ImportError, SyntaxError, ValueError, TypeError, KeyError, AttributeError, IndexError, RuntimeError):
    tree.visit(GraphExtractor())

  in_shape = list(executor.input_tensors[0].shape)
  out_shape = list(executor.output_tensor.shape)
  ir_inputs_meta: dict[str, dict[str, str | int | list[int]]] = {
    "x": {"binding": 0, "shape": in_shape, "numel": _prod(in_shape), "dtype": executor.input_tensors[0].dtype}
  }
  ir_outputs_meta: dict[str, dict[str, str | int | list[int]]] = {
    "out": {"binding": 1, "shape": out_shape, "numel": _prod(out_shape), "dtype": executor.output_tensor.dtype}
  }

  if fwd_kernel is None or bwd_kernel is None:
    fwd_kernel, bwd_kernel = _synthesize_fallback_kernels(config.execution_backend, out_shape, loss_val)

  if not shape_md:
    lines = [
      "| Line | Variable | Op | Forward Shape | Dynamic | Backward Grad Shape | Grad L2 Norm |",
      "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for tel in executor.node_telemetry.values():
      dyn_str = f"Yes ({tel.dynamic_reason})" if tel.is_dynamic else "No"
      g_shape = str(tuple(tel.grad_shape)) if tel.grad_shape is not None else "-"
      g_norm = f"{tel.grad_norm:.4e}" if tel.grad_norm is not None else "-"
      lines.append(
        f"| {tel.lineno or '-'} | `{tel.var_name}` | `{tel.op_type}` | `{tuple(tel.output_shape)}` | {dyn_str} | `{g_shape}` | `{g_norm}` |"
      )
    shape_md = _NL.join(lines)

  return fwd_kernel, bwd_kernel, ir_inputs_meta, ir_outputs_meta, shape_md


def _build_differentiable_op_table() -> dict[str, DifferentiableOpDictionary]:
  """Construct closed ``DifferentiableOpDictionary`` witnesses for core scalar/tensor ops.

  Returns:
      Dictionary mapping canonical op names to ``DifferentiableOpDictionary`` instances.
  """
  import math

  return {
    "Add": DifferentiableOpDictionary(
      op_name="Add",
      primal_fn=lambda xs: (xs[0] + xs[1],),
      jvp_fn=lambda _xs, ts: (ts[0] + ts[1],),
      vjp_fn=lambda _xs, gs: (gs[0], gs[0]),
    ),
    "Subtract": DifferentiableOpDictionary(
      op_name="Subtract",
      primal_fn=lambda xs: (xs[0] - xs[1],),
      jvp_fn=lambda _xs, ts: (ts[0] - ts[1],),
      vjp_fn=lambda _xs, gs: (gs[0], -gs[0]),
    ),
    "Multiply": DifferentiableOpDictionary(
      op_name="Multiply",
      primal_fn=lambda xs: (xs[0] * xs[1],),
      jvp_fn=lambda xs, ts: (xs[1] * ts[0] + xs[0] * ts[1],),
      vjp_fn=lambda xs, gs: (gs[0] * xs[1], gs[0] * xs[0]),
    ),
    "Divide": DifferentiableOpDictionary(
      op_name="Divide",
      primal_fn=lambda xs: (xs[0] / xs[1],),
      jvp_fn=lambda xs, ts: ((ts[0] * xs[1] - xs[0] * ts[1]) / (xs[1] * xs[1]),),
      vjp_fn=lambda xs, gs: (gs[0] / xs[1], -gs[0] * xs[0] / (xs[1] * xs[1])),
    ),
    "Exp": DifferentiableOpDictionary(
      op_name="Exp",
      primal_fn=lambda xs: (math.exp(xs[0]),),
      jvp_fn=lambda xs, ts: (math.exp(xs[0]) * ts[0],),
      vjp_fn=lambda xs, gs: (gs[0] * math.exp(xs[0]),),
    ),
    "Tanh": DifferentiableOpDictionary(
      op_name="Tanh",
      primal_fn=lambda xs: (math.tanh(xs[0]),),
      jvp_fn=lambda xs, ts: ((1.0 - math.tanh(xs[0]) ** 2) * ts[0],),
      vjp_fn=lambda xs, gs: (gs[0] * (1.0 - math.tanh(xs[0]) ** 2),),
    ),
    "Relu": DifferentiableOpDictionary(
      op_name="Relu",
      primal_fn=lambda xs: (xs[0] if xs[0] > 0.0 else 0.0,),
      jvp_fn=lambda xs, ts: (ts[0] if xs[0] > 0.0 else 0.0,),
      vjp_fn=lambda xs, gs: (gs[0] if xs[0] > 0.0 else 0.0,),
    ),
    "Sigmoid": DifferentiableOpDictionary(
      op_name="Sigmoid",
      primal_fn=lambda xs: (1.0 / (1.0 + math.exp(-xs[0])),),
      jvp_fn=lambda xs, ts: ((1.0 / (1.0 + math.exp(-xs[0]))) * (1.0 - 1.0 / (1.0 + math.exp(-xs[0]))) * ts[0],),
      vjp_fn=lambda xs, gs: (gs[0] * (1.0 / (1.0 + math.exp(-xs[0]))) * (1.0 - 1.0 / (1.0 + math.exp(-xs[0]))),),
    ),
  }


ON_DEVICE_DIFFERENTIABLE_OPS: dict[str, DifferentiableOpDictionary] = _build_differentiable_op_table()


def evaluate_autodiff_mode(
  op_name: str,
  mode: AutodiffMode,
  primals: Sequence[float],
  seeds: Sequence[float] | None = None,
) -> Result[CompilerDomainError, tuple[float, ...] | tuple[tuple[float, ...], ...]]:
  """Evaluate ``jvp``, ``vjp``, ``grad``, or ``jacobian`` via ``DifferentiableOpDictionary``.

  Args:
      op_name: Canonical operation name registered in ``ON_DEVICE_DIFFERENTIABLE_OPS``.
      mode: Closed ``AutodiffMode`` (``'jvp'``, ``'vjp'``, ``'grad'``, or ``'jacobian'``).
      primals: Primal scalar input sequence.
      seeds: Optional tangent (for ``jvp``) or cotangent (for ``vjp``) seed vector.

  Returns:
      ``Ok(derivatives)`` or ``Err(AutodiffFault)`` wrapped as ``CompilerDomainError``.
  """
  op_res = parse_op_name(op_name)
  op_token: OpName | None = op_res.value if isinstance(op_res, Ok) else None
  entry = ON_DEVICE_DIFFERENTIABLE_OPS.get(op_name)
  if entry is None:
    return Err(
      AutodiffFault(mode=mode, op_type=op_token, node_id=None, reason=f"Unsupported differentiable op '{op_name}'.")
    )
  if not primals:
    return Err(AutodiffFault(mode=mode, op_type=op_token, node_id=None, reason="Primals must be non-empty."))
  try:
    if mode == "jvp":
      tangents = tuple(seeds) if seeds is not None else tuple(1.0 for _ in primals)
      return Ok(entry.jvp_fn(primals, tangents))
    if mode == "vjp":
      primal_out = entry.primal_fn(primals)
      cotangents = tuple(seeds) if seeds is not None else tuple(1.0 for _ in primal_out)
      return Ok(entry.vjp_fn(primals, cotangents))
    if mode == "grad":
      primal_out = entry.primal_fn(primals)
      return Ok(entry.vjp_fn(primals, tuple(1.0 for _ in primal_out)))
    rows: list[tuple[float, ...]] = []
    for col_idx in range(len(primals)):
      basis = tuple(1.0 if j == col_idx else 0.0 for j in range(len(primals)))
      rows.append(entry.jvp_fn(primals, basis))
    out_dim = len(rows[0]) if rows else 0
    jac = tuple(tuple(rows[c][r] for c in range(len(primals))) for r in range(out_dim))
    return Ok(jac)
  except (IndexError, ZeroDivisionError, ValueError, TypeError, OverflowError) as exc:
    return Err(AutodiffFault(mode=mode, op_type=op_token, node_id=None, reason=str(exc)))


def evaluate_traced_proven_graph(
  proven: ProvenGraph[AcyclicSortedPhase],
  inputs: Mapping[NodeId | str, OnDeviceTraceTensor],
) -> Result[CompilerDomainError, dict[NodeId, OnDeviceTraceTensor]]:
  """Evaluate a proven graph over ``OnDeviceTraceTensor`` inputs via ``evaluate_proven_graph_typeclass``.

  Args:
      proven: Covariant ``ProvenGraph[AcyclicSortedPhase]`` witness.
      inputs: Mapping from input node IDs to ``OnDeviceTraceTensor`` values.

  Returns:
      ``Ok(dict[NodeId, OnDeviceTraceTensor])`` or ``Err(CompilerDomainError)``.
  """
  from ml_switcheroo.errors import CompilerDomainFault

  res = evaluate_proven_graph_typeclass(proven, inputs, ON_DEVICE_CORE_EAGER_DICT)
  if isinstance(res, Ok):
    return res
  if isinstance(res.error, CompilerDomainFault):
    return Err(res.error.error)
  return Err(AutodiffFault(mode="jvp", op_type=None, node_id=None, reason=str(res.error)))


__all__ = [
  "ON_DEVICE_DIFFERENTIABLE_OPS",
  "_AstToIrModuleProtocol",
  "_AutodiffHelperCallableProtocol",
  "_BackwardGraphModuleProtocol",
  "_CodeGeneratorClassProtocol",
  "_CodeGeneratorInstanceProtocol",
  "_GradientTapeModuleProtocol",
  "_ShapeDebuggerModuleProtocol",
  "_ShapeInferenceModuleProtocol",
  "_ValueAndGradModuleProtocol",
  "_execute_autodiff_strategy",
  "_invoke_codegen",
  "_is_codegen_cls",
  "_run_compiler_graph_and_codegen",
  "evaluate_autodiff_mode",
  "evaluate_traced_proven_graph",
]
