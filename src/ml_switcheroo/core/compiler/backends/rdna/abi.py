"""AMDHSA Code Object v5 (`s[0:1]` Kernarg) ABI, Wave32 Prologue/Epilogue, and Pure-Python MsgPack Metadata.

Synthesizes authentic ROCm / AMDHSA Code Object v5 kernel ABIs across ``gfx1030`` .. ``gfx1200``:

1. 8-byte aligned `global_buffer` pointers in the `s[0:1]` kernarg segment + `n_elements` + `wg_size_x`.
2. Wave32 thread-indexing prologue (`v1 = (s2 * wg_size_x + v0) << 2`) and `s_and_saveexec_b32` bounds guard.
3. Scalar `s_load_dwordx2`/`s_load_b64` kernarg loads + SGPR-base `global_load_*` or 64-bit `v[2m:2m+1]` pointers.
4. Global VRAM `global_store_dword`/`global_store_b32` output writeback epilogue.
5. Complete `.amdhsa_kernel` descriptor directives, `.amdgpu_metadata` YAML blocks, and a pure-Python
   closed-ADT (`MsgPackValue`) binary MessagePack codec for ELF64 `.note` (`NT_AMDGPU_METADATA = 32`).
"""

from __future__ import annotations

import dataclasses
import struct
import typing

from ml_switcheroo_ir import Err, Ok, Result
from typing_extensions import assert_never

from ml_switcheroo.core.compiler.backends.rdna.allocator import emit_64bit_vptr_from_sgpr_base
from ml_switcheroo.core.compiler.backends.rdna.arch_profiles import GfxArchProfileSpec
from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaComment,
  RdnaImmediate,
  RdnaInstruction,
  RdnaLabelRef,
  RdnaMetadataBlock,
  RdnaNode,
  RdnaSGPR,
  RdnaSpecialReg,
  RdnaVGPR,
)
from ml_switcheroo.core.compiler.ir import LogicalNode
from ml_switcheroo.errors import IsaBinaryCodecFault, SwitcherooDomainError


@dataclasses.dataclass(frozen=True, slots=True)
class RdnaKernelParamSpec:
  """ABI layout record for a single AMDHSA kernel argument in the `s[0:1]` kernarg segment.

  Attributes:
      name: Logical argument name (`'x'`, `'weight'`, `'out'`, `'n_elements'`, `'wg_size_x'`).
      node_id: Associated `LogicalGraph` node identifier (or `'__n_elements__'`, `'__wg_size_x__'`).
      ordinal: Zero-based argument index.
      kernarg_offset: Byte offset from `s[0:1]` (`0x0`, `0x8`, `0x10`, ...).
      byte_size: Argument width in bytes (`8` for 64-bit device pointer, `4` for uint32 scalar).
      is_pointer: Whether `value_kind` is `'global_buffer'` (`True`) vs `'by_value'` (`False`).
      is_output: Whether this pointer backs a global VRAM output store.
  """

  name: str
  node_id: str
  ordinal: int
  kernarg_offset: int
  byte_size: int
  is_pointer: bool
  is_output: bool


@dataclasses.dataclass(frozen=True, slots=True)
class RdnaKernelAbiPlan:
  """Complete AMDHSA Code Object v5 kernarg parameter layout for a compiled RDNA kernel.

  Attributes:
      kernel_name: Sanitized ELF global entry symbol name (default `'switcheroo_kernel'`).
      profile: Target `GfxArchProfileSpec`.
      params: Ordered tuple of all kernel arguments.
      input_params: Mapping from `Input` node ID to its `RdnaKernelParamSpec`.
      output_params: Mapping from `Output` source node ID to its `RdnaKernelParamSpec`.
      n_elements_param: Trailing 32-bit total element count argument.
      wg_size_x_param: Trailing 32-bit workgroup X dimension argument.
      kernarg_segment_size: Total byte size of the kernarg segment.
  """

  kernel_name: str
  profile: GfxArchProfileSpec
  params: tuple[RdnaKernelParamSpec, ...]
  input_params: dict[str, RdnaKernelParamSpec]
  output_params: dict[str, RdnaKernelParamSpec]
  n_elements_param: RdnaKernelParamSpec
  wg_size_x_param: RdnaKernelParamSpec
  kernarg_segment_size: int


def sanitize_rdna_kernel_symbol(raw_name: str) -> str:
  """Normalize a symbol string into a valid AMDHSA ELF identifier.

  Args:
      raw_name: Candidate symbol name.

  Returns:
      Valid C/ELF symbol identifier defaulting to `'switcheroo_kernel'`.
  """
  cleaned = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in raw_name.strip())
  if not cleaned or cleaned[0].isdigit():
    return f"switcheroo_{cleaned}" if cleaned else "switcheroo_kernel"
  return cleaned


def plan_rdna_kernel_abi(
  kernel_name: str,
  ordered_nodes: typing.Sequence[LogicalNode],
  input_map: typing.Mapping[str, list[str]],
  profile: GfxArchProfileSpec,
) -> RdnaKernelAbiPlan:
  """Construct a deterministic AMDHSA `s[0:1]` kernarg `RdnaKernelAbiPlan` for `ordered_nodes`.

  Args:
      kernel_name: Desired kernel symbol name (e.g. `'switcheroo_kernel'`).
      ordered_nodes: Topologically sorted `LogicalNode` sequence.
      input_map: Adjacency map from target node ID to incoming source node IDs.
      profile: Target `GfxArchProfileSpec`.

  Returns:
      Constructed `RdnaKernelAbiPlan`.
  """
  params: list[RdnaKernelParamSpec] = []
  in_params: dict[str, RdnaKernelParamSpec] = {}
  out_params: dict[str, RdnaKernelParamSpec] = {}
  cursor = 0
  ordinal = 0

  for node in ordered_nodes:
    if node.op_type == "Input":
      cursor = (cursor + 7) & ~7
      raw_var = node.attributes.get("name", node.id)
      var_name = str(raw_var) if raw_var else node.id
      spec = RdnaKernelParamSpec(
        name=var_name,
        node_id=node.id,
        ordinal=ordinal,
        kernarg_offset=cursor,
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
      output_sources.append(("output", non_io[-1].id))

  for idx, (out_node_id, src_id) in enumerate(output_sources):
    if src_id in out_params:
      continue
    cursor = (cursor + 7) & ~7
    out_name = "out" if idx == 0 else f"out_{idx}"
    spec_out = RdnaKernelParamSpec(
      name=out_name,
      node_id=out_node_id,
      ordinal=ordinal,
      kernarg_offset=cursor,
      byte_size=8,
      is_pointer=True,
      is_output=True,
    )
    params.append(spec_out)
    out_params[src_id] = spec_out
    cursor += 8
    ordinal += 1

  cursor = (cursor + 3) & ~3
  n_elem_spec = RdnaKernelParamSpec(
    name="n_elements",
    node_id="__n_elements__",
    ordinal=ordinal,
    kernarg_offset=cursor,
    byte_size=4,
    is_pointer=False,
    is_output=False,
  )
  params.append(n_elem_spec)
  cursor += 4
  ordinal += 1

  wg_spec = RdnaKernelParamSpec(
    name="wg_size_x",
    node_id="__wg_size_x__",
    ordinal=ordinal,
    kernarg_offset=cursor,
    byte_size=4,
    is_pointer=False,
    is_output=False,
  )
  params.append(wg_spec)
  cursor += 4

  return RdnaKernelAbiPlan(
    kernel_name=sanitize_rdna_kernel_symbol(kernel_name),
    profile=profile,
    params=tuple(params),
    input_params=in_params,
    output_params=out_params,
    n_elements_param=n_elem_spec,
    wg_size_x_param=wg_spec,
    kernarg_segment_size=cursor,
  )


def emit_amdhsa_prologue(
  plan: RdnaKernelAbiPlan,
  exit_label_name: str = ".L_amdhsa_exit",
) -> list[RdnaNode]:
  """Synthesize Wave32 workitem indexing (`v1 = (s2 * wg_size_x + v0) << 2`) and `EXEC` bounds guard.

  Uses `s[0:1]` (`kernarg_segment_ptr`), `s2` (`workgroup_id_x`), `s3` (saved `EXEC`), `s4`/`s5`
  scratch scalar loads, `v0` (`workitem_id_x`), and `v1` (byte offset).

  Args:
      plan: Planned AMDHSA kernarg ABI layout.
      exit_label_name: Local branch target label jumped to when all Wave32 lanes are out of bounds.

  Returns:
      Ordered list of prologue `RdnaNode` statements.
  """
  prof = plan.profile
  s_kernarg = RdnaSGPR(index=0, count=2)
  s_wgid = RdnaSGPR(index=2)
  s_exec_save = RdnaSGPR(index=3)
  s_nelem = RdnaSGPR(index=4)
  s_wgsize = RdnaSGPR(index=5)
  v_tid = RdnaVGPR(index=0)
  v_idx = RdnaVGPR(index=1)
  vcc_lo = RdnaSpecialReg(name="vcc_lo")

  return [
    RdnaComment(text=f"ABI Prologue ({prof.gfx_arch}: kernarg s[0:1], size={plan.kernarg_segment_size})"),
    RdnaInstruction(
      opcode=prof.s_load_b32_op,
      operands=[s_nelem, s_kernarg, RdnaImmediate(value=plan.n_elements_param.kernarg_offset, is_hex=True)],
    ),
    RdnaInstruction(
      opcode=prof.s_load_b32_op,
      operands=[s_wgsize, s_kernarg, RdnaImmediate(value=plan.wg_size_x_param.kernarg_offset, is_hex=True)],
    ),
    RdnaInstruction(opcode="v_mov_b32", operands=[v_idx, s_wgsize]),
    RdnaInstruction(opcode="v_mad_u32_u24", operands=[v_idx, s_wgid, v_idx, v_tid]),
    RdnaInstruction(opcode="v_cmp_gt_u32", operands=[vcc_lo, s_nelem, v_idx]),
    RdnaInstruction(opcode="s_and_saveexec_b32", operands=[s_exec_save, vcc_lo]),
    RdnaInstruction(opcode="s_cbranch_execz", operands=[RdnaLabelRef(name=exit_label_name)]),
    RdnaInstruction(opcode="v_lshlrev_b32", operands=[v_idx, RdnaImmediate(value=2), v_idx]),
    RdnaComment(text="END ABI Prologue"),
  ]


def emit_amdhsa_input_loads(
  plan: RdnaKernelAbiPlan,
  input_reg_map: typing.Mapping[str, RdnaVGPR],
  pointer_input_ids: frozenset[str],
) -> tuple[list[RdnaNode], int]:
  """Marshal `Input` kernarg pointers from `s[0:1]` into SGPR pairs and target VGPRs/64-bit pointer pairs.

  Args:
      plan: Planned AMDHSA kernarg ABI layout.
      input_reg_map: Mapping from `Input` node ID to allocated target `RdnaVGPR`.
      pointer_input_ids: Set of `Input` node IDs whose consumers expect a 64-bit `v[lo:hi]` pointer.

  Returns:
      Pair `(emitted_nodes, next_free_sgpr_index)` bounded by `; BEGIN ABI Inputs` / `; END ABI Inputs`.
  """
  if not plan.input_params:
    return [], 6

  prof = plan.profile
  s_kernarg = RdnaSGPR(index=0, count=2)
  v_byte_off = RdnaVGPR(index=1)
  nodes: list[RdnaNode] = [RdnaComment(text="BEGIN ABI Inputs")]
  sgpr_cursor = 6

  for idx, (in_id, param) in enumerate(plan.input_params.items()):
    s_pair = RdnaSGPR(index=sgpr_cursor, count=2)
    sgpr_cursor = min(96, sgpr_cursor + 2)
    target_vgpr = input_reg_map.get(in_id, RdnaVGPR(index=4 + 2 * idx))
    nodes.append(
      RdnaInstruction(
        opcode=prof.s_load_b64_op,
        operands=[s_pair, s_kernarg, RdnaImmediate(value=param.kernarg_offset, is_hex=True)],
      )
    )
    if in_id in pointer_input_ids:
      even_base = target_vgpr.index if target_vgpr.index % 2 == 0 else max(4, target_vgpr.index - 1)
      v_pair = RdnaVGPR(index=even_base, count=2)
      nodes.extend(emit_64bit_vptr_from_sgpr_base(v_pair, s_pair, v_byte_off))
    else:
      nodes.append(
        RdnaInstruction(
          opcode=prof.global_load_b32_op,
          operands=[RdnaVGPR(index=target_vgpr.index, count=1), v_byte_off, s_pair],
        )
      )

  nodes.append(RdnaComment(text="END ABI Inputs"))
  return nodes, sgpr_cursor


def emit_amdhsa_output_epilogue(
  param: RdnaKernelParamSpec,
  src_reg: RdnaVGPR,
  profile: GfxArchProfileSpec,
  out_sgpr_base: int = 6,
) -> list[RdnaNode]:
  """Emit 64-bit output pointer kernarg load and `global_store_*` writeback to VRAM.

  Args:
      param: Output `RdnaKernelParamSpec` in `s[0:1]`.
      src_reg: VGPR holding the computed 32-bit output scalar.
      profile: Target `GfxArchProfileSpec`.
      out_sgpr_base: Even SGPR pair base index (`s[base:base+1]`) used for the output pointer.

  Returns:
      Epilogue store `RdnaNode` sequence bounded by `; BEGIN ABI Epilogue` / `; END ABI Epilogue`.
  """
  even_s = out_sgpr_base if out_sgpr_base % 2 == 0 else out_sgpr_base + 1
  s_out_pair = RdnaSGPR(index=min(102, even_s), count=2)
  s_kernarg = RdnaSGPR(index=0, count=2)
  v_byte_off = RdnaVGPR(index=1)
  v_val = RdnaVGPR(index=src_reg.index, count=1)

  return [
    RdnaComment(text="BEGIN ABI Epilogue"),
    RdnaComment(text=f"ABI Output Store {param.name} <- {v_val.to_text()} (s[0:1]+{hex(param.kernarg_offset)})"),
    RdnaInstruction(
      opcode=profile.s_load_b64_op,
      operands=[s_out_pair, s_kernarg, RdnaImmediate(value=param.kernarg_offset, is_hex=True)],
    ),
    RdnaInstruction(
      opcode=profile.global_store_b32_op,
      operands=[v_byte_off, v_val, s_out_pair],
    ),
    RdnaComment(text="END ABI Epilogue"),
  ]


def build_amdhsa_kernel_descriptor_block(
  plan: RdnaKernelAbiPlan,
  *,
  used_vgprs: int,
  used_sgprs: int,
  lds_bytes: int = 0,
) -> RdnaMetadataBlock:
  """Construct the `.amdhsa_kernel <name> ... .end_amdhsa_kernel` Code Object v5 CST block.

  Args:
      plan: Planned AMDHSA kernel ABI.
      used_vgprs: High-water physical VGPR count (`>= 4`).
      used_sgprs: High-water physical SGPR count (`>= 8`).
      lds_bytes: Static LDS group segment size in bytes.

  Returns:
      `RdnaMetadataBlock` assemblable by `llvm-mc -triple=amdgcn-amd-amdhsa` across `gfx1030`..`gfx1200`.
  """
  vgpr_cnt = max(4, used_vgprs)
  sgpr_cnt = max(8, used_sgprs)
  body = [
    f"    .amdhsa_group_segment_fixed_size {max(0, lds_bytes)}",
    "    .amdhsa_private_segment_fixed_size 0",
    f"    .amdhsa_kernarg_size {plan.kernarg_segment_size}",
    "    .amdhsa_user_sgpr_count 2",
    "    .amdhsa_user_sgpr_kernarg_segment_ptr 1",
    "    .amdhsa_system_sgpr_workgroup_id_x 1",
    "    .amdhsa_system_vgpr_workitem_id 0",
    f"    .amdhsa_next_free_vgpr {vgpr_cnt}",
    f"    .amdhsa_next_free_sgpr {sgpr_cnt}",
    "    .amdhsa_wavefront_size32 1",
  ]
  return RdnaMetadataBlock(
    directive_name="amdhsa_kernel",
    header_line=f".amdhsa_kernel {plan.kernel_name}",
    body_lines=body,
    footer_line=".end_amdhsa_kernel",
  )


def build_amdgpu_metadata_block(
  plan: RdnaKernelAbiPlan,
  *,
  used_vgprs: int,
  used_sgprs: int,
  lds_bytes: int = 0,
) -> RdnaMetadataBlock:
  """Construct the `.amdgpu_metadata ... .end_amdgpu_metadata` Code Object v5 YAML CST block.

  Args:
      plan: Planned AMDHSA kernel ABI.
      used_vgprs: High-water physical VGPR count.
      used_sgprs: High-water physical SGPR count.
      lds_bytes: Static LDS group segment size in bytes.

  Returns:
      `RdnaMetadataBlock` containing valid `amdhsa.version: [1, 2]` metadata YAML.
  """
  lines: list[str] = [
    "---",
    "amdhsa.kernels:",
    "  - .agpr_count: 0",
    "    .args:",
  ]
  for p in plan.params:
    if p.is_pointer:
      lines.append("      - .address_space: global")
      lines.append(f"        .name: {p.name}")
      lines.append(f"        .offset: {p.kernarg_offset}")
      lines.append(f"        .size: {p.byte_size}")
      lines.append("        .value_kind: global_buffer")
    else:
      lines.append(f"      - .name: {p.name}")
      lines.append(f"        .offset: {p.kernarg_offset}")
      lines.append(f"        .size: {p.byte_size}")
      lines.append("        .value_kind: by_value")

  lines.extend(
    [
      f"    .group_segment_fixed_size: {max(0, lds_bytes)}",
      "    .kernarg_segment_align: 8",
      f"    .kernarg_segment_size: {plan.kernarg_segment_size}",
      "    .max_flat_workgroup_size: 256",
      f"    .name: {plan.kernel_name}",
      "    .private_segment_fixed_size: 0",
      f"    .sgpr_count: {max(8, used_sgprs)}",
      f"    .symbol: {plan.kernel_name}.kd",
      f"    .vgpr_count: {max(4, used_vgprs)}",
      f"    .wavefront_size: {plan.profile.wave_size}",
      f"amdhsa.target: {plan.profile.amdgcn_target_triple}",
      "amdhsa.version:",
      "  - 1",
      "  - 2",
      "...",
    ]
  )
  return RdnaMetadataBlock(
    directive_name="amdgpu_metadata",
    header_line=".amdgpu_metadata",
    body_lines=lines,
    footer_line=".end_amdgpu_metadata",
  )


# ---------------------------------------------------------------------------
# Pure-Python Closed-ADT Binary MessagePack Codec for NT_AMDGPU_METADATA (32)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class MsgPackInt:
  """Signed or unsigned integer MessagePack value.

  Attributes:
      value: Integer payload (`int`).
  """

  value: int


@dataclasses.dataclass(frozen=True, slots=True)
class MsgPackBool:
  """Boolean MessagePack value.

  Attributes:
      value: Boolean payload (`bool`).
  """

  value: bool


@dataclasses.dataclass(frozen=True, slots=True)
class MsgPackStr:
  """UTF-8 string MessagePack value.

  Attributes:
      value: String payload (`str`).
  """

  value: str


@dataclasses.dataclass(frozen=True, slots=True)
class MsgPackList:
  """Ordered MessagePack array value.

  Attributes:
      items: Tuple of child `MsgPackValue` elements.
  """

  items: tuple[MsgPackValue, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class MsgPackMap:
  """Ordered string-keyed MessagePack map value.

  Attributes:
      entries: Tuple of `(key, MsgPackValue)` pairs.
  """

  entries: tuple[tuple[str, MsgPackValue], ...]


MsgPackValue: typing.TypeAlias = MsgPackInt | MsgPackBool | MsgPackStr | MsgPackList | MsgPackMap


def _encode_msgpack_int(num: int) -> bytes:
  """Pack an integer into minimal canonical MessagePack wire bytes.

  Args:
      num: Signed or unsigned integer (`-2^63 .. 2^64-1`).

  Returns:
      Encoded MessagePack integer bytes.
  """
  if 0 <= num <= 0x7F:
    return bytes((num,))
  if -32 <= num < 0:
    return bytes((num & 0xFF,))
  if 0 <= num <= 0xFF:
    return struct.pack(">BB", 0xCC, num)
  if 0 <= num <= 0xFFFF:
    return struct.pack(">BH", 0xCD, num)
  if 0 <= num <= 0xFFFFFFFF:
    return struct.pack(">BI", 0xCE, num)
  if num >= 0:
    return struct.pack(">BQ", 0xCF, num & 0xFFFFFFFFFFFFFFFF)
  if -128 <= num < 0:
    return struct.pack(">Bb", 0xD0, num)
  if -32768 <= num < 0:
    return struct.pack(">Bh", 0xD1, num)
  return struct.pack(">Bi", 0xD2, num) if -2147483648 <= num < 0 else struct.pack(">Bq", 0xD3, num)


def _encode_msgpack_str(text: str) -> bytes:
  """Pack a UTF-8 string into canonical MessagePack wire bytes.

  Args:
      text: String value to encode.

  Returns:
      Encoded MessagePack string bytes.
  """
  raw = text.encode("utf-8")
  n = len(raw)
  if n <= 31:
    return bytes((0xA0 | n,)) + raw
  if n <= 0xFF:
    return struct.pack(">BB", 0xD9, n) + raw
  if n <= 0xFFFF:
    return struct.pack(">BH", 0xDA, n) + raw
  return struct.pack(">BI", 0xDB, n) + raw


def encode_msgpack(val: MsgPackValue) -> bytes:
  """Serialize a closed `MsgPackValue` ADT into binary MessagePack bytes via exhaustive pattern matching.

  Args:
      val: Closed `MsgPackValue` instance.

  Returns:
      Serialized big-endian MessagePack wire bytes.
  """
  match val:
    case MsgPackBool(value=b):
      return b"\xc3" if b else b"\xc2"
    case MsgPackInt(value=num):
      return _encode_msgpack_int(num)
    case MsgPackStr(value=text):
      return _encode_msgpack_str(text)
    case MsgPackList(items=items):
      n = len(items)
      hdr = (
        bytes((0x90 | n,)) if n <= 15 else (struct.pack(">BH", 0xDC, n) if n <= 0xFFFF else struct.pack(">BI", 0xDD, n))
      )
      return hdr + b"".join(encode_msgpack(it) for it in items)
    case MsgPackMap(entries=entries):
      n_m = len(entries)
      hdr_m = (
        bytes((0x80 | n_m,))
        if n_m <= 15
        else (struct.pack(">BH", 0xDE, n_m) if n_m <= 0xFFFF else struct.pack(">BI", 0xDF, n_m))
      )
      body = bytearray(hdr_m)
      for k, v in entries:
        body.extend(_encode_msgpack_str(k))
        body.extend(encode_msgpack(v))
      return bytes(body)
    case _ as unreachable:
      assert_never(unreachable)


_INT_TAG_FORMATS: dict[int, tuple[str, int]] = {
  0xCC: (">B", 1),
  0xCD: (">H", 2),
  0xCE: (">I", 4),
  0xCF: (">Q", 8),
  0xD0: (">b", 1),
  0xD1: (">h", 2),
  0xD2: (">i", 4),
  0xD3: (">q", 8),
}

_LEN_TAG_FORMATS: dict[int, tuple[str, int]] = {
  0xD9: (">B", 1),
  0xDA: (">H", 2),
  0xDB: (">I", 4),
  0xDC: (">H", 2),
  0xDD: (">I", 4),
  0xDE: (">H", 2),
  0xDF: (">I", 4),
}


def _decode_msgpack_at(
  buf: bytes,
  pos: int,
) -> Result[IsaBinaryCodecFault, tuple[MsgPackValue, int]]:
  """Decode a single `MsgPackValue` from `buf` starting at `pos`.

  Args:
      buf: Raw MessagePack byte buffer.
      pos: Starting byte cursor.

  Returns:
      `Ok((decoded_value, next_pos))` or `Err(IsaBinaryCodecFault)`.
  """
  if pos >= len(buf):
    return Err(IsaBinaryCodecFault("rdna", "gfx1030", "msgpack_meta", None, "Truncated MessagePack buffer."))

  tag = buf[pos]
  cur = pos + 1

  if tag <= 0x7F:
    return Ok((MsgPackInt(tag), cur))
  if tag >= 0xE0:
    return Ok((MsgPackInt(tag - 256), cur))
  if tag in (0xC2, 0xC3):
    return Ok((MsgPackBool(tag == 0xC3), cur))

  if tag in _INT_TAG_FORMATS:
    fmt, sz = _INT_TAG_FORMATS[tag]
    if cur + sz > len(buf):
      return Err(IsaBinaryCodecFault("rdna", "gfx1030", "msgpack_meta", None, "Truncated MessagePack integer."))
    unpacked_i: int = struct.unpack_from(fmt, buf, cur)[0]
    return Ok((MsgPackInt(unpacked_i), cur + sz))

  if 0xA0 <= tag <= 0xBF or tag in (0xD9, 0xDA, 0xDB):
    if 0xA0 <= tag <= 0xBF:
      s_len = tag & 0x1F
    else:
      fmt_s, sz_s = _LEN_TAG_FORMATS[tag]
      if cur + sz_s > len(buf):
        return Err(IsaBinaryCodecFault("rdna", "gfx1030", "msgpack_meta", None, "Truncated MessagePack str header."))
      s_len = struct.unpack_from(fmt_s, buf, cur)[0]
      cur += sz_s
    if cur + s_len > len(buf):
      return Err(IsaBinaryCodecFault("rdna", "gfx1030", "msgpack_meta", None, "Truncated MessagePack str payload."))
    return Ok((MsgPackStr(buf[cur : cur + s_len].decode("utf-8", errors="replace")), cur + s_len))

  if 0x90 <= tag <= 0x9F or tag in (0xDC, 0xDD):
    return _decode_msgpack_array(buf, tag, cur)

  if 0x80 <= tag <= 0x8F or tag in (0xDE, 0xDF):
    return _decode_msgpack_map(buf, tag, cur)

  return Err(IsaBinaryCodecFault("rdna", "gfx1030", "msgpack_meta", None, f"Unsupported MessagePack tag {hex(tag)}."))


def _decode_msgpack_array(
  buf: bytes,
  tag: int,
  cur: int,
) -> Result[IsaBinaryCodecFault, tuple[MsgPackValue, int]]:
  """Decode a MessagePack array (`fixarray`, `array16`, `array32`).

  Args:
      buf: Raw MessagePack byte buffer.
      tag: Array leading tag byte.
      cur: Byte cursor immediately following `tag`.

  Returns:
      `Ok((MsgPackList, next_pos))` or `Err(IsaBinaryCodecFault)`.
  """
  if 0x90 <= tag <= 0x9F:
    count = tag & 0x0F
  else:
    fmt, sz = _LEN_TAG_FORMATS[tag]
    if cur + sz > len(buf):
      return Err(IsaBinaryCodecFault("rdna", "gfx1030", "msgpack_meta", None, "Truncated MessagePack array header."))
    count = struct.unpack_from(fmt, buf, cur)[0]
    cur += sz
  items: list[MsgPackValue] = []
  for _ in range(count):
    elem_res = _decode_msgpack_at(buf, cur)
    if isinstance(elem_res, Err):
      return elem_res
    elem_val, cur = elem_res.value
    items.append(elem_val)
  return Ok((MsgPackList(tuple(items)), cur))


def _decode_msgpack_map(
  buf: bytes,
  tag: int,
  cur: int,
) -> Result[IsaBinaryCodecFault, tuple[MsgPackValue, int]]:
  """Decode a MessagePack string-keyed map (`fixmap`, `map16`, `map32`).

  Args:
      buf: Raw MessagePack byte buffer.
      tag: Map leading tag byte.
      cur: Byte cursor immediately following `tag`.

  Returns:
      `Ok((MsgPackMap, next_pos))` or `Err(IsaBinaryCodecFault)`.
  """
  if 0x80 <= tag <= 0x8F:
    count = tag & 0x0F
  else:
    fmt, sz = _LEN_TAG_FORMATS[tag]
    if cur + sz > len(buf):
      return Err(IsaBinaryCodecFault("rdna", "gfx1030", "msgpack_meta", None, "Truncated MessagePack map header."))
    count = struct.unpack_from(fmt, buf, cur)[0]
    cur += sz
  entries: list[tuple[str, MsgPackValue]] = []
  for _ in range(count):
    k_res = _decode_msgpack_at(buf, cur)
    if isinstance(k_res, Err):
      return k_res
    k_val, cur = k_res.value
    if not isinstance(k_val, MsgPackStr):
      return Err(IsaBinaryCodecFault("rdna", "gfx1030", "msgpack_meta", None, "MessagePack map key must be string."))
    v_res = _decode_msgpack_at(buf, cur)
    if isinstance(v_res, Err):
      return v_res
    v_val, cur = v_res.value
    entries.append((k_val.value, v_val))
  return Ok((MsgPackMap(tuple(entries)), cur))


def decode_msgpack(buf: bytes) -> Result[IsaBinaryCodecFault, MsgPackValue]:
  """Decode a root `MsgPackValue` from binary MessagePack `buf`.

  Args:
      buf: Raw MessagePack bytes.

  Returns:
      `Ok(MsgPackValue)` or `Err(IsaBinaryCodecFault)`.
  """
  res = _decode_msgpack_at(buf, 0)
  if isinstance(res, Err):
    return res
  return Ok(res.value[0])


def build_amdhsa_metadata_msgpack(
  plan: RdnaKernelAbiPlan,
  *,
  used_vgprs: int,
  used_sgprs: int,
  lds_bytes: int = 0,
) -> bytes:
  """Encode AMDHSA Code Object v5 `NT_AMDGPU_METADATA` (`amdhsa.version: [1, 2]`) into binary MessagePack.

  Args:
      plan: Planned AMDHSA kernel ABI.
      used_vgprs: High-water physical VGPR count.
      used_sgprs: High-water physical SGPR count.
      lds_bytes: Static LDS group segment size in bytes.

  Returns:
      Binary MessagePack payload for `.note` (`NT_AMDGPU_METADATA = 32`).
  """
  arg_items: list[MsgPackValue] = []
  for p in plan.params:
    fields: list[tuple[str, MsgPackValue]] = []
    if p.is_pointer:
      fields.append((".address_space", MsgPackStr("global")))
    fields.extend(
      [
        (".name", MsgPackStr(p.name)),
        (".offset", MsgPackInt(p.kernarg_offset)),
        (".size", MsgPackInt(p.byte_size)),
        (".value_kind", MsgPackStr("global_buffer" if p.is_pointer else "by_value")),
        (".is_output", MsgPackBool(p.is_output)),
      ]
    )
    arg_items.append(MsgPackMap(tuple(fields)))

  kernel_map = MsgPackMap(
    (
      (".agpr_count", MsgPackInt(0)),
      (".args", MsgPackList(tuple(arg_items))),
      (".group_segment_fixed_size", MsgPackInt(max(0, lds_bytes))),
      (".kernarg_segment_align", MsgPackInt(8)),
      (".kernarg_segment_size", MsgPackInt(plan.kernarg_segment_size)),
      (".max_flat_workgroup_size", MsgPackInt(256)),
      (".name", MsgPackStr(plan.kernel_name)),
      (".private_segment_fixed_size", MsgPackInt(0)),
      (".sgpr_count", MsgPackInt(max(8, used_sgprs))),
      (".symbol", MsgPackStr(f"{plan.kernel_name}.kd")),
      (".vgpr_count", MsgPackInt(max(4, used_vgprs))),
      (".wavefront_size", MsgPackInt(plan.profile.wave_size)),
    )
  )
  root = MsgPackMap(
    (
      ("amdhsa.kernels", MsgPackList((kernel_map,))),
      ("amdhsa.target", MsgPackStr(plan.profile.amdgcn_target_triple)),
      ("amdhsa.version", MsgPackList((MsgPackInt(1), MsgPackInt(2)))),
    )
  )
  return encode_msgpack(root)


def _map_dict(node: MsgPackMap) -> dict[str, MsgPackValue]:
  """Convert `MsgPackMap` entries into a lookup dictionary.

  Args:
      node: `MsgPackMap` node.

  Returns:
      Dictionary mapping string keys to `MsgPackValue` values.
  """
  return dict(node.entries)


def parse_amdhsa_metadata_msgpack(
  payload: bytes,
) -> Result[SwitcherooDomainError, tuple[str, tuple[RdnaKernelParamSpec, ...], int, int, int]]:
  """Unpack `NT_AMDGPU_METADATA` MessagePack bytes into `(kernel_name, params, vgprs, sgprs, lds_bytes)`.

  Args:
      payload: Raw MessagePack payload extracted from `.note` (`NT_AMDGPU_METADATA`).

  Returns:
      `Ok((kernel_name, params, vgpr_count, sgpr_count, lds_bytes))` or `Err(IsaBinaryCodecFault)`.
  """
  dec_res = decode_msgpack(payload)
  if isinstance(dec_res, Err):
    return dec_res
  if not isinstance(dec_res.value, MsgPackMap):
    return Err(IsaBinaryCodecFault("rdna", "gfx1030", "msgpack_meta", None, "Root metadata must be MsgPackMap."))

  root = _map_dict(dec_res.value)
  kernels_val = root.get("amdhsa.kernels")
  if (
    not isinstance(kernels_val, MsgPackList) or not kernels_val.items or not isinstance(kernels_val.items[0], MsgPackMap)
  ):
    return Err(IsaBinaryCodecFault("rdna", "gfx1030", "msgpack_meta", None, "Missing amdhsa.kernels[0] map."))

  kdict = _map_dict(kernels_val.items[0])
  kname_val = kdict.get(".name")
  kname = kname_val.value if isinstance(kname_val, MsgPackStr) else "switcheroo_kernel"
  vgpr_v = kdict.get(".vgpr_count")
  vgprs = vgpr_v.value if isinstance(vgpr_v, MsgPackInt) else 4
  sgpr_v = kdict.get(".sgpr_count")
  sgprs = sgpr_v.value if isinstance(sgpr_v, MsgPackInt) else 8
  lds_v = kdict.get(".group_segment_fixed_size")
  lds = lds_v.value if isinstance(lds_v, MsgPackInt) else 0

  params: list[RdnaKernelParamSpec] = []
  args_val = kdict.get(".args")
  if isinstance(args_val, MsgPackList):
    for ordinal, item in enumerate(args_val.items):
      if not isinstance(item, MsgPackMap):
        continue
      ad = _map_dict(item)
      nm_v = ad.get(".name")
      off_v = ad.get(".offset")
      sz_v = ad.get(".size")
      vk_v = ad.get(".value_kind")
      out_v = ad.get(".is_output")
      p_off = off_v.value if isinstance(off_v, MsgPackInt) else ordinal * 8
      p_sz = sz_v.value if isinstance(sz_v, MsgPackInt) else 8
      vk = vk_v.value if isinstance(vk_v, MsgPackStr) else "global_buffer"
      is_ptr = vk == "global_buffer"
      p_nm = nm_v.value if isinstance(nm_v, MsgPackStr) else (f"arg_{ordinal}" if is_ptr else "n_elements")
      is_out = out_v.value if isinstance(out_v, MsgPackBool) else (is_ptr and p_nm.startswith("out"))
      params.append(
        RdnaKernelParamSpec(
          name=p_nm,
          node_id=p_nm,
          ordinal=ordinal,
          kernarg_offset=p_off,
          byte_size=p_sz,
          is_pointer=is_ptr,
          is_output=is_out,
        )
      )

  return Ok((kname, tuple(params), vgprs, sgprs, lds))
