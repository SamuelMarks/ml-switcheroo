"""NVIDIA SASS Compiler Backend implementation (`sm_80`, `sm_89`, `sm_90`, `sm_100`).

Orchestrates the full Tier-3 hardware compilation pipeline from `ProvenGraph[AcyclicSortedPhase]`:

1. Constant Bank 0 (`c[0x0][0x160+ / 0x210+ / 0x380+]`) ABI planning and SIMT thread-indexed prologue.
2. Hardware-legal 64-bit pointer, warp-shuffle, and multi-arch Tensor Core (`HMMA`/`WGMMA`/`UTCMMA`) synthesis.
3. Global DRAM `STG.E.SYS` output writeback epilogue and `EXIT;`.
4. Static `SB0..SB5` scoreboard barrier & stall-count scheduling + `.reuse` operand collector hints.
5. Compile-time instruction legality & hazard verification (`verify_canonical_sass_instruction`).
6. Textual `nvdisasm`-compatible emission (`compile_proven`) AND standalone 128-bit binary CUDA ELF64
   `.cubin` assembly (`compile_cubin`).
"""

from __future__ import annotations

import typing

from ml_switcheroo_ir import Err, Ok, Result
from typing_extensions import override

if typing.TYPE_CHECKING:
  from ml_ecosystem_snapshots.grounding.models import GroundingReport

  from ml_switcheroo.semantics.manager import SemanticsManager

from ml_switcheroo.core.compiler.backend import CompilerBackend
from ml_switcheroo.core.compiler.backends.nvidia_sass.abi import (
  SassKernelAbiPlan,
  emit_output_store_epilogue,
  emit_simt_prologue,
  plan_kernel_abi,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass.allocator import as_addr64_reg
from ml_switcheroo.core.compiler.backends.nvidia_sass.arch_profiles import (
  SM_ARCH_PROFILES,
  SmArchProfileSpec,
  get_sm_arch_profile,
  verify_canonical_sass_instruction,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass.cubin import (
  CubinBuildRequest,
  encode_cubin,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass.emitter import NvidiaSassEmitter
from ml_switcheroo.core.compiler.backends.nvidia_sass.scheduler import (
  schedule_sass_nodes,
  verify_schedule_hazard_free,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass.synthesizer import NvidiaSassSynthesizer
from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassComment,
  NvidiaSassDirective,
  NvidiaSassImmediate,
  NvidiaSassInstruction,
  NvidiaSassLabel,
  NvidiaSassMemory,
  NvidiaSassNode,
  NvidiaSassRegister,
)
from ml_switcheroo.core.compiler.ir import AcyclicSortedPhase, ProvenGraph
from ml_switcheroo.errors import SwitcherooDomainError

_MEMORY_POINTER_OP_KINDS: frozenset[str] = frozenset(
  {
    "Conv",
    "Conv1d",
    "Conv2D",
    "Conv2d",
    "Conv3D",
    "Conv3d",
    "DepthwiseConv2d",
    "AvgPool2d",
    "MaxPool2d",
    "BatchNorm2d",
    "LayerNorm",
    "RMSNorm",
    "Linear",
    "Dense",
    "MatMul",
    "matmul",
    "Mean",
    "mean",
    "Dropout",
    "dropout",
    "MSELoss",
    "mseloss",
    "CrossEntropyLoss",
    "crossentropyloss",
    "RNN",
    "rnn",
    "LSTM",
    "LSTMCell",
    "lstm",
    "GRU",
    "GRUCell",
    "gru",
  }
)


class NvidiaSassBackend(CompilerBackend):
  """Tier-3 Compiler Backend for NVIDIA SASS textual assembly and standalone ELF64 `.cubin` binaries.

  Attributes:
      target_arch: Target NVIDIA SM microarchitecture (`'sm_80'`, `'sm_89'`, `'sm_90'`, `'sm_100'`).
      emit_control_codes: Whether textual SASS renders `[B------:R-:W-:Y:S04]` scoreboard prefixes.
      apply_reuse: Whether `.reuse` operand-collector hints are synthesized.
      synthesizer: Middle-end `NvidiaSassSynthesizer`.
      emitter: Textual `NvidiaSassEmitter`.
  """

  def __init__(
    self,
    semantics: "SemanticsManager | None" = None,
    *,
    target_arch: str = "sm_80",
    emit_control_codes: bool = True,
    apply_reuse: bool = True,
  ) -> None:
    """Initialize the `NvidiaSassBackend`.

    Args:
        semantics: Optional `SemanticsManager` instance (lazily constructed when `None`).
        target_arch: Target NVIDIA SM architecture (`'sm_80'`, `'sm_89'`, `'sm_90'`, `'sm_100'`).
        emit_control_codes: Whether textual output renders scoreboard control codes.
        apply_reuse: Whether `.reuse` operand collector hints are enabled.
    """
    if semantics is None:
      from ml_switcheroo.semantics.manager import SemanticsManager

      semantics = SemanticsManager()

    self.target_arch: str = target_arch
    self.emit_control_codes: bool = emit_control_codes
    self.apply_reuse: bool = apply_reuse
    self.synthesizer = NvidiaSassSynthesizer(semantics, target_arch=target_arch)
    self.emitter = NvidiaSassEmitter(emit_control_codes=emit_control_codes)

  @override
  def configure_emission(self, *, emit_trivia_comments: bool) -> None:
    """Configure trivia comment emission on the underlying NVIDIA SASS synthesizer.

    Args:
        emit_trivia_comments: Whether non-runtime trivia comments should be emitted.
    """
    self.synthesizer.emit_trivia_comments = emit_trivia_comments

  def _resolve_profile(self) -> SmArchProfileSpec:
    """Resolve `self.target_arch` to its `SmArchProfileSpec` (defaulting to `sm_80` on unknown tag).

    Returns:
        Matched `SmArchProfileSpec`.
    """
    res = get_sm_arch_profile(self.target_arch)
    if isinstance(res, Ok):
      return res.value
    return SM_ARCH_PROFILES["sm_80"]

  def _input_requires_pointer(
    self,
    input_id: str,
    proven: ProvenGraph[AcyclicSortedPhase],
  ) -> bool:
    """Check whether `input_id` feeds a memory-loop macro expecting a 64-bit pointer register.

    Args:
        input_id: `Input` node identifier.
        proven: Acyclic proven computation graph.

    Returns:
        `True` if any direct consumer expects a 64-bit global device pointer, else `False` (scalar ALU value).
    """
    for edge in proven.graph.edges:
      if edge.source == input_id and edge.target in proven.graph.nodes:
        consumer_op = proven.graph.nodes[edge.target].op_type.split(".")[-1]
        if consumer_op.startswith("Lazy") and len(consumer_op) > 4:
          consumer_op = consumer_op[4:]
        if consumer_op in _MEMORY_POINTER_OP_KINDS:
          return True
    return False

  def _emit_abi_input_loads(
    self,
    abi_plan: SassKernelAbiPlan,
    proven: ProvenGraph[AcyclicSortedPhase],
    input_reg_names: typing.Mapping[str, str],
  ) -> list[NvidiaSassNode]:
    """Emit Constant Bank `c[0x0]` 64-bit `ULDC.64` + `IMAD.WIDE` (+ scalar `LDG.E`) input marshaling.

    Args:
        abi_plan: Planned kernel ABI layout.
        proven: Acyclic proven computation graph.
        input_reg_names: Mapping from `Input` node ID to allocated GPR name (`R4`, `R6`, ...).

    Returns:
        ABI input marshaling instructions bounded by `// BEGIN ABI Inputs` / `// END ABI Inputs`.
    """
    if not abi_plan.input_params:
      return []
    nodes: list[NvidiaSassNode] = [NvidiaSassComment(text="BEGIN ABI Inputs")]
    r0 = NvidiaSassRegister(name="R0")
    ur_cursor = 4
    for idx, (in_id, param) in enumerate(abi_plan.input_params.items()):
      reg_name = input_reg_names.get(in_id, f"R{4 + 2 * idx}")
      target_reg = NvidiaSassRegister(name=reg_name)
      ur_reg = NvidiaSassRegister(name=f"UR{ur_cursor}")
      ur_cursor = min(60, ur_cursor + 2)
      nodes.append(
        NvidiaSassInstruction(
          opcode="ULDC.64",
          operands=[ur_reg, NvidiaSassMemory(base="c[0x0]", offset=param.cbank_offset)],
        )
      )
      if self._input_requires_pointer(in_id, proven):
        nodes.append(
          NvidiaSassInstruction(
            opcode="IMAD.WIDE",
            operands=[target_reg, r0, NvidiaSassImmediate(value=4, is_hex=True), ur_reg],
          )
        )
      else:
        r2 = NvidiaSassRegister(name="R2")
        nodes.append(
          NvidiaSassInstruction(
            opcode="IMAD.WIDE",
            operands=[r2, r0, NvidiaSassImmediate(value=4, is_hex=True), ur_reg],
          )
        )
        nodes.append(
          NvidiaSassInstruction(
            opcode="LDG.E",
            operands=[target_reg, NvidiaSassMemory(base=as_addr64_reg(r2))],
          )
        )
    nodes.append(NvidiaSassComment(text="END ABI Inputs"))
    return nodes

  @staticmethod
  def _extract_io_reg_names(body_nodes: typing.Sequence[NvidiaSassNode]) -> tuple[dict[str, str], str | None]:
    """Recover `Input -> R<k>` mappings and final `Return: R<k>` register name from `body_nodes`.

    Args:
        body_nodes: Synthesized middle-end body nodes.

    Returns:
        Pair `(input_reg_names, ret_reg_name)`.
    """
    input_reg_names: dict[str, str] = {}
    for b_node in body_nodes:
      if isinstance(b_node, NvidiaSassComment) and b_node.text.startswith("Input ") and "->" in b_node.text:
        lhs, rhs = b_node.text.split("->", 1)
        in_name = lhs[len("Input ") :].strip()
        reg_parts = rhs.strip().split()
        if in_name and reg_parts:
          input_reg_names[in_name] = reg_parts[0]

    ret_reg_name: str | None = None
    for b_node in reversed(body_nodes):
      if isinstance(b_node, NvidiaSassComment) and b_node.text.startswith("Return:"):
        cand = b_node.text.split(":", 1)[1].strip()
        if cand:
          ret_reg_name = cand
          break
    if ret_reg_name is None:
      for b_node in reversed(body_nodes):
        if isinstance(b_node, NvidiaSassInstruction) and b_node.operands:
          op0 = b_node.operands[0]
          if isinstance(op0, NvidiaSassRegister) and op0.name.startswith("R") and op0.name != "RZ":
            ret_reg_name = op0.name
            break
    return input_reg_names, ret_reg_name

  def _assemble_kernel_pipeline(
    self,
    proven: ProvenGraph[AcyclicSortedPhase],
  ) -> tuple[SassKernelAbiPlan, list[NvidiaSassNode], int]:
    """Build the full scheduled SASS node list (`directives + prologue + body + STG.E + EXIT`) and GPR count.

    Args:
        proven: Acyclic proven computation graph.

    Returns:
        Triple `(abi_plan, scheduled_nodes, used_gpr_count)`.
    """
    prof = self._resolve_profile()
    input_map = self.synthesizer._get_input_map(proven.graph)
    abi_plan = plan_kernel_abi(proven.graph.name, proven.ordered_nodes, input_map, prof)

    body_nodes = list(self.synthesizer.from_proven_graph(proven))
    used_gprs = max(16, self.synthesizer.allocator.peak_allocated_count + 2)
    used_gprs += used_gprs % 2
    input_reg_names, ret_reg_name = self._extract_io_reg_names(body_nodes)

    has_body_instructions = any(isinstance(n, NvidiaSassInstruction) for n in body_nodes)
    kname = abi_plan.kernel_name

    full_nodes: list[NvidiaSassNode] = [
      NvidiaSassComment(text=f"NVIDIA_SASS Code Generation (Arch: {prof.sm_arch})"),
      NvidiaSassDirective(name="headerflags", params=[prof.headerflags_literal]),
      NvidiaSassDirective(name="section", params=[f".text.{kname}", '"ax"', "@progbits"]),
      NvidiaSassDirective(name="global", params=[kname]),
      NvidiaSassDirective(name="type", params=[kname, "@function"]),
      NvidiaSassDirective(name="other", params=[kname, '@"STO_CUDA_ENTRY STV_DEFAULT"']),
      NvidiaSassLabel(name=kname),
    ]

    if has_body_instructions or abi_plan.input_params:
      full_nodes.extend(emit_simt_prologue(abi_plan))
      full_nodes.extend(self._emit_abi_input_loads(abi_plan, proven, input_reg_names))

    full_nodes.extend(body_nodes)

    if ret_reg_name is not None and abi_plan.output_params:
      first_out_param = next(iter(abi_plan.output_params.values()))
      full_nodes.append(NvidiaSassComment(text="BEGIN ABI Epilogue"))
      full_nodes.extend(
        emit_output_store_epilogue(
          first_out_param,
          NvidiaSassRegister(name=ret_reg_name),
          emit_return_comment=False,
        )
      )
      full_nodes.append(NvidiaSassComment(text="END ABI Epilogue"))

    has_trailing_exit = False
    for tail in reversed(full_nodes):
      if isinstance(tail, NvidiaSassInstruction):
        has_trailing_exit = tail.opcode.upper() == "EXIT"
        break
    if not has_trailing_exit:
      full_nodes.append(NvidiaSassInstruction(opcode="EXIT", operands=[]))

    scheduled = schedule_sass_nodes(full_nodes, sm_arch=prof.sm_arch, apply_reuse=self.apply_reuse)
    return abi_plan, scheduled, min(prof.max_gprs, used_gprs)

  @override
  def compile_proven(self, proven: ProvenGraph[AcyclicSortedPhase]) -> str:
    """Compile ``ProvenGraph[AcyclicSortedPhase]`` to `nvdisasm`-compatible scheduled NVIDIA SASS text.

    Args:
        proven: Phantom-typed acyclic graph proof witness.

    Returns:
        Formatted NVIDIA SASS kernel assembly text.
    """
    if not proven.ordered_nodes:
      sass_nodes = self.synthesizer.from_proven_graph(proven)
      return self.emitter.emit(sass_nodes)

    _abi_plan, scheduled_nodes, _used_gprs = self._assemble_kernel_pipeline(proven)
    return self.emitter.emit(scheduled_nodes)

  def compile_cubin(
    self,
    proven: ProvenGraph[AcyclicSortedPhase],
    *,
    shared_mem_bytes: int = 0,
  ) -> Result[SwitcherooDomainError, bytes]:
    """Compile ``ProvenGraph[AcyclicSortedPhase]`` into a standalone 64-bit CUDA ELF `.cubin` binary.

    Verifies every scheduled instruction against `verify_canonical_sass_instruction` and simulates
    the warp scoreboard (`verify_schedule_hazard_free`) before packing 128-bit instruction words
    and `.nv.info` TLV metadata into the `.cubin` ELF container.

    Args:
        proven: Phantom-typed acyclic graph proof witness.
        shared_mem_bytes: Optional static shared memory size in bytes.

    Returns:
        `Ok(cubin_bytes)` or `Err(SwitcherooDomainError)`.
    """
    prof_res = get_sm_arch_profile(self.target_arch)
    if isinstance(prof_res, Err):
      return prof_res
    prof = prof_res.value

    abi_plan, scheduled_nodes, used_gprs = self._assemble_kernel_pipeline(proven)

    for node in scheduled_nodes:
      if isinstance(node, NvidiaSassInstruction):
        ops_txt = [op.to_text().strip() for op in node.operands]
        v_res = verify_canonical_sass_instruction(node.opcode, ops_txt, sm_arch=prof.sm_arch)
        if isinstance(v_res, Err):
          return v_res

    sched_res = verify_schedule_hazard_free(scheduled_nodes, sm_arch=prof.sm_arch)
    if isinstance(sched_res, Err):
      return sched_res

    used_bars = (
      1 if any(isinstance(n, NvidiaSassInstruction) and n.opcode.startswith("BAR") for n in scheduled_nodes) else 0
    )
    eff_shared = shared_mem_bytes
    if eff_shared == 0 and any(
      isinstance(n, NvidiaSassInstruction) and n.opcode.startswith(("LDGSTS", "LDSM", "UTMALDG")) for n in scheduled_nodes
    ):
      eff_shared = 4096

    return encode_cubin(
      CubinBuildRequest(
        abi_plan=abi_plan,
        nodes=tuple(scheduled_nodes),
        used_gprs=used_gprs,
        used_barriers=used_bars,
        shared_mem_bytes=eff_shared,
      )
    )

  def validate_instruction(
    self,
    mnemonic: str,
    architecture: str = "sm_80",
    operands: list[str] | None = None,
    modifiers: list[str] | None = None,
  ) -> "GroundingReport | None":
    """Validate a SASS instruction mnemonic against grounded hardware specifications.

    Args:
        mnemonic: Instruction mnemonic (e.g. `'FADD'`, `'FMNMX'`, `'LDG.E'`).
        architecture: Target GPU architecture (defaults to `'sm_80'`).
        operands: Optional register/operand tokens.
        modifiers: Optional instruction modifiers.

    Returns:
        `GroundingReport` when valid or diagnosed, or `None` if external validation fails unexpectedly.
    """
    from ml_ecosystem_snapshots.grounding.hardware import validate_sass_instruction

    full_op = mnemonic + "".join(modifiers or [])
    if operands is not None:
      canon_res = verify_canonical_sass_instruction(full_op, operands, sm_arch=architecture)
      if isinstance(canon_res, Ok):
        return canon_res.value

    try:
      report: "GroundingReport" = validate_sass_instruction(
        mnemonic=mnemonic,
        architecture=architecture,
        operands=operands or ["R0", "R1", "R2"],
        modifiers=modifiers,
      )
      return report
    except (OSError, SyntaxError, ValueError, TypeError, KeyError, RuntimeError):
      return None
