"""NVIDIA CUDA Constant Bank 0 (`c[0x0]`) Kernel ABI, SIMT Prologue, and `STG.E` Epilogue Synthesis.

Synthesizes authentic CUDA kernel ABI layouts and entry/exit sequences across:
- Ampere / Ada (`sm_80`, `sm_86`, `sm_89`): parameters in `c[0x0][0x160 + ...]`.
- Hopper (`sm_90`): parameters in `c[0x0][0x210 + ...]` with `S2UR` uniform CTA coordinates.
- Blackwell (`sm_100`): parameters in `c[0x0][0x380 + ...]` with `S2UR` uniform CTA coordinates.
"""

from __future__ import annotations

import dataclasses
import typing

from ml_switcheroo.core.compiler.backends.nvidia_sass.allocator import (
  SassMultiBankAllocator,
  as_addr64_reg,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass.arch_profiles import SmArchProfileSpec
from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassComment,
  NvidiaSassImmediate,
  NvidiaSassInstruction,
  NvidiaSassMemory,
  NvidiaSassNode,
  NvidiaSassPredicate,
  NvidiaSassRegister,
)
from ml_switcheroo.core.compiler.ir import LogicalNode


@dataclasses.dataclass(frozen=True, slots=True)
class SassKernelParamSpec:
  """ABI layout record for a single CUDA kernel parameter in Constant Bank 0 (`c[0x0]`).

  Attributes:
      name: Logical parameter name (`'x'`, `'weight'`, `'out'`, `'n_elements'`).
      node_id: Associated `LogicalGraph` node identifier (or `'__n_elements__'`).
      ordinal: Zero-based parameter index for `.nv.info` `EIATTR_KPARAM_INFO`.
      cbank_offset: Byte offset inside `c[0x0]` (`0x160+`, `0x210+`, or `0x380+`).
      byte_size: Parameter width in bytes (`8` for 64-bit pointer, `4` for uint32 count).
      is_pointer: Whether this parameter is a 64-bit global device pointer.
      is_output: Whether this parameter backs a global memory output store (`STG.E`).
  """

  name: str
  node_id: str
  ordinal: int
  cbank_offset: int
  byte_size: int
  is_pointer: bool
  is_output: bool


@dataclasses.dataclass(frozen=True, slots=True)
class SassKernelAbiPlan:
  """Complete Constant Bank 0 parameter layout for a compiled SASS kernel.

  Attributes:
      kernel_name: Sanitized ELF global entry symbol name.
      profile: Target `SmArchProfileSpec`.
      params: Ordered tuple of all kernel parameters (`Inputs`, `Outputs`, `n_elements`).
      input_params: Mapping from `Input` node ID to its `SassKernelParamSpec`.
      output_params: Mapping from `Output` source node ID to its `SassKernelParamSpec`.
      n_elements_param: Trailing 32-bit element-count parameter used by the SIMT bounds guard.
      total_param_bytes: Total byte footprint of the parameter block in `c[0x0]`.
  """

  kernel_name: str
  profile: SmArchProfileSpec
  params: tuple[SassKernelParamSpec, ...]
  input_params: dict[str, SassKernelParamSpec]
  output_params: dict[str, SassKernelParamSpec]
  n_elements_param: SassKernelParamSpec
  total_param_bytes: int


def sanitize_kernel_symbol(raw_name: str) -> str:
  """Normalize a `LogicalGraph` name into a valid CUDA ELF symbol identifier.

  Args:
      raw_name: Raw graph name string.

  Returns:
      Valid C/ELF symbol identifier defaulting to `'switcheroo_sass_kernel'`.
  """
  cleaned = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in raw_name.strip())
  if not cleaned or cleaned[0].isdigit():
    cleaned = f"switcheroo_{cleaned}" if cleaned else "switcheroo_sass_kernel"
  return cleaned


def plan_kernel_abi(
  graph_name: str,
  ordered_nodes: typing.Sequence[LogicalNode],
  input_map: typing.Mapping[str, list[str]],
  profile: SmArchProfileSpec,
) -> SassKernelAbiPlan:
  """Construct a deterministic Constant Bank 0 `SassKernelAbiPlan` for `ordered_nodes`.

  Args:
      graph_name: Name of the `LogicalGraph`.
      ordered_nodes: Topologically sorted `LogicalNode` sequence.
      input_map: Adjacency map from target node ID to incoming source node IDs.
      profile: Target SM microarchitecture profile.

  Returns:
      Constructed `SassKernelAbiPlan`.
  """
  params: list[SassKernelParamSpec] = []
  in_params: dict[str, SassKernelParamSpec] = {}
  out_params: dict[str, SassKernelParamSpec] = {}
  cursor = profile.cbank0_param_base
  ordinal = 0

  for node in ordered_nodes:
    if node.op_type == "Input":
      cursor = (cursor + 7) & ~7
      raw_var = node.attributes.get("name", node.id)
      var_name = str(raw_var) if raw_var else node.id
      spec = SassKernelParamSpec(
        name=var_name,
        node_id=node.id,
        ordinal=ordinal,
        cbank_offset=cursor,
        byte_size=8,
        is_pointer=True,
        is_output=False,
      )
      params.append(spec)
      in_params[node.id] = spec
      cursor += 8
      ordinal += 1

  output_sources: list[tuple[str, str]] = []
  for node in ordered_nodes:
    if node.op_type == "Output":
      srcs = input_map.get(node.id, [])
      if srcs:
        output_sources.append((node.id, srcs[0]))

  if not output_sources:
    non_io = [n for n in ordered_nodes if n.op_type not in ("Input", "Output")]
    if non_io:
      last = non_io[-1]
      output_sources.append(("output", last.id))

  for idx, (out_node_id, src_id) in enumerate(output_sources):
    if src_id in out_params:
      continue
    cursor = (cursor + 7) & ~7
    out_name = "out" if idx == 0 else f"out_{idx}"
    spec_out = SassKernelParamSpec(
      name=out_name,
      node_id=out_node_id,
      ordinal=ordinal,
      cbank_offset=cursor,
      byte_size=8,
      is_pointer=True,
      is_output=True,
    )
    params.append(spec_out)
    out_params[src_id] = spec_out
    cursor += 8
    ordinal += 1

  cursor = (cursor + 3) & ~3
  n_elem_spec = SassKernelParamSpec(
    name="n_elements",
    node_id="__n_elements__",
    ordinal=ordinal,
    cbank_offset=cursor,
    byte_size=4,
    is_pointer=False,
    is_output=False,
  )
  params.append(n_elem_spec)
  cursor += 4

  total_bytes = cursor - profile.cbank0_param_base
  return SassKernelAbiPlan(
    kernel_name=sanitize_kernel_symbol(graph_name or "switcheroo_sass_kernel"),
    profile=profile,
    params=tuple(params),
    input_params=in_params,
    output_params=out_params,
    n_elements_param=n_elem_spec,
    total_param_bytes=total_bytes,
  )


def emit_simt_prologue(plan: SassKernelAbiPlan) -> list[NvidiaSassNode]:
  """Synthesize stack-pointer setup, SIMT thread indexing (`R0`), and bounds `@P0 EXIT;`.

  Args:
      plan: Planned kernel ABI layout.

  Returns:
      Ordered list of prologue `NvidiaSassNode` statements.
  """
  prof = plan.profile
  r0 = NvidiaSassRegister(name="R0")
  r1 = NvidiaSassRegister(name="R1")
  r2 = NvidiaSassRegister(name="R2")
  pt = NvidiaSassRegister(name="PT")
  p0_dst = NvidiaSassPredicate(name="P0", is_guard=False)
  p0_guard = NvidiaSassPredicate(name="P0", is_guard=True)

  nodes: list[NvidiaSassNode] = [
    NvidiaSassComment(text=f"ABI Prologue ({prof.sm_arch}: c[0x0][{hex(prof.cbank0_param_base)}])"),
    NvidiaSassInstruction(
      opcode="MOV",
      operands=[r1, NvidiaSassMemory(base="c[0x0]", offset=prof.cbank0_stack_offset)],
    ),
    NvidiaSassInstruction(
      opcode="S2R",
      operands=[r0, NvidiaSassRegister(name="SR_TID.X")],
    ),
  ]

  if prof.sm_arch in ("sm_90", "sm_100"):
    ur0 = NvidiaSassRegister(name="UR0")
    nodes.append(NvidiaSassInstruction(opcode="S2UR", operands=[ur0, NvidiaSassRegister(name="SR_CTAID.X")]))
    nodes.append(
      NvidiaSassInstruction(
        opcode="IMAD",
        operands=[r0, ur0, NvidiaSassMemory(base="c[0x0]", offset=prof.cbank0_block_dim_offset), r0],
      )
    )
  else:
    nodes.append(NvidiaSassInstruction(opcode="S2R", operands=[r2, NvidiaSassRegister(name="SR_CTAID.X")]))
    nodes.append(
      NvidiaSassInstruction(
        opcode="IMAD",
        operands=[r0, r2, NvidiaSassMemory(base="c[0x0]", offset=prof.cbank0_block_dim_offset), r0],
      )
    )

  nodes.append(
    NvidiaSassInstruction(
      opcode="ISETP.GE.AND",
      operands=[
        p0_dst,
        pt,
        r0,
        NvidiaSassMemory(base="c[0x0]", offset=plan.n_elements_param.cbank_offset),
        pt,
      ],
    )
  )
  nodes.append(NvidiaSassInstruction(opcode="EXIT", operands=[], predicate=p0_guard))
  nodes.append(NvidiaSassComment(text="END ABI Prologue"))
  return nodes


def emit_input_param_marshal(
  param: SassKernelParamSpec,
  banks: SassMultiBankAllocator,
  *,
  load_scalar_value: bool,
) -> tuple[NvidiaSassRegister, list[NvidiaSassNode]]:
  """Marshal an `Input` parameter from `c[0x0][offset]` into a 64-bit pointer pair (and optional `LDG.E` value).

  Args:
      param: `SassKernelParamSpec` describing the input parameter slot in `c[0x0]`.
      banks: Active `SassMultiBankAllocator`.
      load_scalar_value: If `True`, dereferences `[R_ptr.64]` into the node's scalar GPR for pointwise ALU ops;
          if `False`, binds the node's even-aligned 64-bit pointer base `R_{2k}` for loop macros.

  Returns:
      Pair `(bound_register, emitted_nodes)`.
  """
  nodes: list[NvidiaSassNode] = []
  ur_lo, _ur_hi = banks.get_uniform_pair(f"__param_ur_{param.node_id}")
  nodes.append(
    NvidiaSassInstruction(
      opcode="ULDC.64",
      operands=[ur_lo, NvidiaSassMemory(base="c[0x0]", offset=param.cbank_offset)],
    )
  )

  if load_scalar_value:
    with banks.gpr.temp_scope():
      ptr_lo, _ptr_hi = banks.get_aligned_block(f"__in_ptr_{param.node_id}", width=2)
      val_reg = banks.get_register(param.node_id)
      nodes.append(
        NvidiaSassInstruction(
          opcode="IMAD.WIDE",
          operands=[ptr_lo, NvidiaSassRegister(name="R0"), NvidiaSassImmediate(value=4, is_hex=True), ur_lo],
        )
      )
      nodes.append(
        NvidiaSassInstruction(
          opcode="LDG.E",
          operands=[val_reg, NvidiaSassMemory(base=as_addr64_reg(ptr_lo))],
        )
      )
      banks.gpr.free_register(f"__in_ptr_{param.node_id}")
    nodes.insert(0, NvidiaSassComment(text=f"Input {param.name} -> {val_reg.name} (c[0x0][{hex(param.cbank_offset)}])"))
    return val_reg, nodes

  ptr_lo, _ptr_hi = banks.get_aligned_block(param.node_id, width=2)
  nodes.append(
    NvidiaSassInstruction(
      opcode="IMAD.WIDE",
      operands=[ptr_lo, NvidiaSassRegister(name="R0"), NvidiaSassImmediate(value=4, is_hex=True), ur_lo],
    )
  )
  nodes.insert(0, NvidiaSassComment(text=f"Input {param.name} -> {ptr_lo.name} (c[0x0][{hex(param.cbank_offset)}])"))
  return ptr_lo, nodes


def emit_output_store_epilogue(
  param: SassKernelParamSpec,
  src_reg: NvidiaSassRegister,
  emit_return_comment: bool = True,
) -> list[NvidiaSassNode]:
  """Emit 64-bit output pointer calculation and `STG.E.SYS [R2.64], R_result;` store to global DRAM.

  Uses the reserved scratch pairs `UR2:UR3` and `R2:R3` so output writeback never overflows
  tight register budgets.

  Args:
      param: Output `SassKernelParamSpec` in `c[0x0]`.
      src_reg: Source GPR holding the computed output value.
      emit_return_comment: Whether to include the `// Return: <reg>` provenance marker.

  Returns:
      List of epilogue store `NvidiaSassNode` statements.
  """
  ur2 = NvidiaSassRegister(name="UR2")
  r2 = NvidiaSassRegister(name="R2")
  r0 = NvidiaSassRegister(name="R0")

  nodes: list[NvidiaSassNode] = []
  if emit_return_comment:
    nodes.append(NvidiaSassComment(text=f"Return: {src_reg.name}"))
  nodes.append(
    NvidiaSassComment(text=f"ABI Output Store {param.name} <- {src_reg.name} (c[0x0][{hex(param.cbank_offset)}])")
  )
  nodes.append(
    NvidiaSassInstruction(
      opcode="ULDC.64",
      operands=[ur2, NvidiaSassMemory(base="c[0x0]", offset=param.cbank_offset)],
    )
  )
  nodes.append(
    NvidiaSassInstruction(
      opcode="IMAD.WIDE",
      operands=[r2, r0, NvidiaSassImmediate(value=4, is_hex=True), ur2],
    )
  )
  nodes.append(
    NvidiaSassInstruction(
      opcode="STG.E.SYS",
      operands=[NvidiaSassMemory(base=as_addr64_reg(r2)), src_reg],
    )
  )
  return nodes
