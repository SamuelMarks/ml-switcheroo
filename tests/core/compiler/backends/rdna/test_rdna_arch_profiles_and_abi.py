"""Comprehensive unit tests for `arch_profiles.py`, `allocator.py`, and `abi.py` (`gfx1030` - `gfx1200`)."""

from __future__ import annotations

import struct

from ml_switcheroo_ir import Err, LogicalGraph, LogicalNode, Ok
from typing_extensions import override

from ml_switcheroo.core.compiler.backends.rdna.abi import (
  MsgPackBool,
  MsgPackInt,
  MsgPackList,
  MsgPackMap,
  MsgPackStr,
  MsgPackValue,
  build_amdgpu_metadata_block,
  build_amdhsa_kernel_descriptor_block,
  build_amdhsa_metadata_msgpack,
  decode_msgpack,
  emit_amdhsa_input_loads,
  emit_amdhsa_output_epilogue,
  emit_amdhsa_prologue,
  encode_msgpack,
  parse_amdhsa_metadata_msgpack,
  plan_rdna_kernel_abi,
  sanitize_rdna_kernel_symbol,
)
from ml_switcheroo.core.compiler.backends.rdna.allocator import (
  RdnaMultiBankAllocator,
  allocate_64bit_vgpr_pair,
  allocate_aligned_vgpr_slice,
  allocate_scalar_or_vgpr_temp,
  emit_64bit_base_plus_voffset,
  emit_64bit_vptr_advance,
  emit_64bit_vptr_from_sgpr_base,
  emit_64bit_vptr_init,
  split_64bit_vgpr,
)
from ml_switcheroo.core.compiler.backends.rdna.arch_profiles import (
  ALL_SUPPORTED_GFX_ARCHS,
  GFX_ARCH_PROFILES,
  build_canonical_rdna_ghost_isa_refs,
  get_gfx_arch_profile,
  get_gfx_arch_profile_by_elf_mach,
  resolve_gfx_profile_from_metadata,
  resolve_rdna_instruction_spec,
  verify_canonical_rdna_instruction,
  verify_rdna_dual_instruction,
  verify_rdna_node,
)
from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaComment,
  RdnaDualInstruction,
  RdnaInstruction,
  RdnaReg,
  RdnaSGPR,
  RdnaVGPR,
)


class _PlainVgprStubAllocator:
  """Minimal non-aligned VGPR allocator test double."""

  def __init__(self, start_idx: int = 5) -> None:
    """Initialize VGPR index cursor.

    Args:
        start_idx: Starting VGPR index.
    """
    self.idx: int = start_idx

  def get_register(self, var_name: str) -> RdnaReg:
    """Return a VGPR for `var_name`.

    Args:
        var_name: Variable name.

    Returns:
        Allocated `RdnaVGPR`.
    """
    _ = var_name
    return RdnaVGPR(index=self.idx)

  def allocate_temp(self) -> RdnaReg:
    """Return a temporary VGPR.

    Returns:
        Temporary `RdnaVGPR`.
    """
    out = RdnaVGPR(index=self.idx)
    self.idx += 1
    return out


class _AlignedOnlyStubAllocator(_PlainVgprStubAllocator):
  """Test double implementing `AlignedRegisterAllocatorProtocol` without `AddrPairAllocatorProtocol`."""

  def get_aligned_block(self, var_name: str, width: int = 2) -> tuple[RdnaReg, ...]:
    """Return an aligned tuple of `RdnaVGPR` registers.

    Args:
        var_name: Variable name.
        width: Tuple width.

    Returns:
        Aligned register tuple.
    """
    _ = var_name
    return tuple(RdnaVGPR(index=8 + i) for i in range(width))

  def allocate_aligned_temp(self, width: int = 2) -> tuple[RdnaReg, ...]:
    """Return an aligned temporary tuple of `RdnaVGPR` registers.

    Args:
        width: Tuple width.

    Returns:
        Aligned temporary register tuple.
    """
    return tuple(RdnaVGPR(index=16 + i) for i in range(width))


class _AlignedNonVgprStubAllocator(_PlainVgprStubAllocator):
  """Test double returning `RdnaSGPR` from `allocate_aligned_temp` to exercise non-VGPR fallbacks."""

  def get_aligned_block(self, var_name: str, width: int = 2) -> tuple[RdnaReg, ...]:
    """Return an aligned tuple of `RdnaSGPR` registers.

    Args:
        var_name: Variable name.
        width: Tuple width.

    Returns:
        Aligned SGPR tuple.
    """
    _ = var_name
    return tuple(RdnaSGPR(index=8 + i) for i in range(width))

  def allocate_aligned_temp(self, width: int = 2) -> tuple[RdnaReg, ...]:
    """Return an aligned temporary tuple of `RdnaSGPR` registers.

    Args:
        width: Tuple width.

    Returns:
        Aligned temporary SGPR tuple.
    """
    return tuple(RdnaSGPR(index=8 + i) for i in range(width))

  @staticmethod
  def allocate_temp_sgpr() -> RdnaReg:
    """Return a scalar register.

    Returns:
        `RdnaSGPR(index=4)`.
    """
    return RdnaSGPR(index=4)

  @override
  def allocate_temp(self) -> RdnaReg:
    """Return a scalar register from `allocate_temp`.

    Returns:
        `RdnaSGPR(index=4)`.
    """
    return self.allocate_temp_sgpr()


def test_gfx_arch_profiles_properties_and_canonical_specs() -> None:
  """Verify all `GfxArchProfileSpec` properties, ELF machine flags, and `GhostIsaRef` catalog entries."""
  for arch in ALL_SUPPORTED_GFX_ARCHS:
    res = get_gfx_arch_profile(arch)
    assert isinstance(res, Ok)
    prof = res.value
    assert prof.amdgcn_target_triple == f"amdgcn-amd-amdhsa--{arch}"
    triple_res = get_gfx_arch_profile(prof.amdgcn_target_triple)
    assert isinstance(triple_res, Ok)
    assert triple_res.value == prof
    elf_res = get_gfx_arch_profile_by_elf_mach(prof.elf_mach_flag)
    assert isinstance(elf_res, Ok)
    assert elf_res.value == prof

  assert isinstance(get_gfx_arch_profile("gfx9999"), Err)
  assert isinstance(get_gfx_arch_profile_by_elf_mach(0xFF), Err)
  assert resolve_gfx_profile_from_metadata(None).gfx_arch == "gfx1030"
  assert resolve_gfx_profile_from_metadata({"gfx_arch": 123}).gfx_arch == "gfx1030"
  assert resolve_gfx_profile_from_metadata({"gfx_arch": "gfx9999"}).gfx_arch == "gfx1030"
  assert resolve_gfx_profile_from_metadata({"gfx_arch": "gfx1200"}).gfx_arch == "gfx1200"
  assert isinstance(verify_canonical_rdna_instruction("s_branch", ["MY_TARGET"], gfx_arch="gfx1100"), Ok)

  p10 = GFX_ARCH_PROFILES["gfx1030"]
  assert p10.s_load_b32_op == "s_load_dword"
  assert p10.s_load_b64_op == "s_load_dwordx2"
  assert p10.s_load_b128_op == "s_load_dwordx4"
  assert p10.global_load_b32_op == "global_load_dword"
  assert p10.global_load_b128_op == "global_load_dwordx4"
  assert p10.global_store_b32_op == "global_store_dword"
  assert p10.ds_load_b32_op == "ds_read_b32"
  assert p10.ds_store_b32_op == "ds_write_b32"
  assert p10.ds_load_b128_op == "ds_read_b128"
  assert p10.ds_store_b128_op == "ds_write_b128"
  assert p10.v_max_f32_op == "v_max_f32"
  assert p10.v_min_f32_op == "v_min_f32"

  p12 = GFX_ARCH_PROFILES["gfx1200"]
  assert p12.s_load_b32_op == "s_load_b32"
  assert p12.s_load_b64_op == "s_load_b64"
  assert p12.s_load_b128_op == "s_load_b128"
  assert p12.global_load_b32_op == "global_load_b32"
  assert p12.global_load_b128_op == "global_load_b128"
  assert p12.global_store_b32_op == "global_store_b32"
  assert p12.ds_load_b32_op == "ds_load_b32"
  assert p12.ds_store_b32_op == "ds_store_b32"
  assert p12.ds_load_b128_op == "ds_load_b128"
  assert p12.ds_store_b128_op == "ds_store_b128"
  assert p12.v_max_f32_op == "v_max_num_f32"
  assert p12.v_min_f32_op == "v_min_num_f32"

  assert resolve_rdna_instruction_spec("v_add_f32_e64")[2] == "_e64"
  assert resolve_rdna_instruction_spec("v_add_f32_dpp")[2] == "_dpp"
  assert resolve_rdna_instruction_spec("v_not_real_e32")[0] is None

  refs = build_canonical_rdna_ghost_isa_refs()
  assert "v_fmac_f32" in refs
  assert "v_fmac_f32_e32" in refs
  assert "v_fmac_f32_e64" in refs
  assert "v_abs_f32" not in refs


def test_verify_canonical_rdna_instruction_and_vopd_rules() -> None:
  """Verify instruction legality diagnostics across VOP2 `vsrc1`, slices, WMMA v1/v2, and VOPD parity."""
  assert isinstance(verify_canonical_rdna_instruction("v_add_f32", ["v4", "v5", "v6"], gfx_arch="gfx999"), Err)
  assert isinstance(verify_canonical_rdna_instruction("v_abs_f32", ["v4", "v5"], gfx_arch="gfx1030"), Err)
  assert isinstance(verify_canonical_rdna_instruction("s_load_b64", ["s[4:5]", "s[0:1]", "0x0"], gfx_arch="gfx1030"), Err)
  assert isinstance(verify_canonical_rdna_instruction("v_dual_fmac_f32", ["v4", "v5", "v6"], gfx_arch="gfx1030"), Err)
  assert isinstance(verify_canonical_rdna_instruction("v_add_f32", ["v4", "v5"], gfx_arch="gfx1030"), Err)
  assert isinstance(verify_canonical_rdna_instruction("s_endpgm_e64", [], gfx_arch="gfx1100"), Err)

  # VOP2 vsrc1 literal rejection vs VOP3 _e64 / v_cndmask_b32 SGPR promotion
  assert isinstance(verify_canonical_rdna_instruction("v_add_f32", ["v4", "v5", "0"], gfx_arch="gfx1030"), Err)
  assert isinstance(
    verify_canonical_rdna_instruction("v_add_f32_e64", ["v4", "-v5", "|0|"], ["clamp"], gfx_arch="gfx1100"), Ok
  )
  assert isinstance(verify_canonical_rdna_instruction("v_add_f32_e32", ["v4", "-v5", "v6"], gfx_arch="gfx1100"), Err)
  assert isinstance(
    verify_canonical_rdna_instruction("v_add_f32_dpp", ["v4", "v4", "v4"], ["row_shr:1"], gfx_arch="gfx1100"), Ok
  )
  assert isinstance(verify_canonical_rdna_instruction("v_cndmask_b32", ["v4", "v5", "0", "s6"], gfx_arch="gfx1100"), Ok)

  # Register bounds & 8-register slice checks
  assert isinstance(verify_canonical_rdna_instruction("v_mov_b32", ["v300", "v1"], gfx_arch="gfx1100"), Err)
  assert isinstance(
    verify_canonical_rdna_instruction("s_load_b64", ["s[106:107]", "s[0:1]", "0x0"], gfx_arch="gfx1100"), Err
  )
  assert isinstance(verify_canonical_rdna_instruction("s_load_b64", ["s[1:2]", "s[0:1]", "0x0"], gfx_arch="gfx1100"), Err)

  # WMMA v1 (8-VGPR A/B) vs WMMA v2 (4-VGPR A/B) & bad slice checks
  assert isinstance(
    verify_canonical_rdna_instruction(
      "v_wmma_f32_16x16x16_f16", ["v[0:7]", "v[8:15]", "v[16:23]", "v[0:7]"], gfx_arch="gfx1100"
    ),
    Ok,
  )
  assert isinstance(
    verify_canonical_rdna_instruction(
      "v_wmma_f32_16x16x16_f16", ["v[1:8]", "a[0:7]", "s0", "v[0:3]"], gfx_arch="gfx1100"
    ),
    Err,
  )
  assert isinstance(
    verify_canonical_rdna_instruction("v_wmma_f32_16x16x16_f16", ["v[0:7]", "v[8:15]"], gfx_arch="gfx1100"),
    Err,
  )
  assert isinstance(
    verify_canonical_rdna_instruction(
      "v_wmma_f32_16x16x16_f16", ["v[0:7]", "v[8:11]", "v[12:15]", "v[0:7]"], gfx_arch="gfx1200"
    ),
    Ok,
  )
  assert isinstance(
    verify_canonical_rdna_instruction(
      "v_wmma_f16_16x16x16_f16", ["v[0:3]", "v[8:11]", "v[12:15]", "v[0:3]"], gfx_arch="gfx1200"
    ),
    Ok,
  )

  # VOPD verification
  good_dual = RdnaDualInstruction(
    op_x=RdnaInstruction(opcode="v_dual_fmac_f32", operands=[RdnaVGPR(4), RdnaVGPR(6), RdnaVGPR(8)]),
    op_y=RdnaInstruction(opcode="v_dual_fmac_f32", operands=[RdnaVGPR(5), RdnaVGPR(7), RdnaVGPR(9)]),
  )
  assert isinstance(verify_rdna_dual_instruction(good_dual, gfx_arch="gfx999"), Err)
  assert isinstance(verify_rdna_dual_instruction(good_dual, gfx_arch="gfx1030"), Err)
  assert isinstance(verify_rdna_dual_instruction(good_dual, gfx_arch="gfx1100"), Ok)
  assert isinstance(verify_rdna_node(good_dual, gfx_arch="gfx1200"), Ok)
  assert isinstance(verify_rdna_node(good_dual.op_x, gfx_arch="gfx1200"), Ok)
  assert verify_rdna_node(RdnaComment(text="ok"), gfx_arch="gfx1200") == Ok(None)

  bad_opx = RdnaDualInstruction(op_x=RdnaInstruction(opcode="v_not_op"), op_y=good_dual.op_y)
  bad_opy = RdnaDualInstruction(op_x=good_dual.op_x, op_y=RdnaInstruction(opcode="v_not_op"))
  same_parity_and_bank = RdnaDualInstruction(
    op_x=RdnaInstruction(opcode="v_dual_fmac_f32", operands=[RdnaVGPR(4), RdnaVGPR(6), RdnaVGPR(8)]),
    op_y=RdnaInstruction(opcode="v_dual_fmac_f32", operands=[RdnaVGPR(6), RdnaVGPR(10), RdnaVGPR(12)]),
  )
  assert isinstance(verify_rdna_dual_instruction(bad_opx, gfx_arch="gfx1100"), Err)
  assert isinstance(verify_rdna_dual_instruction(bad_opy, gfx_arch="gfx1100"), Err)
  assert isinstance(verify_rdna_dual_instruction(same_parity_and_bank, gfx_arch="gfx1100"), Err)


def test_rdna_multi_bank_allocator_and_64bit_carry_helpers() -> None:
  """Verify `RdnaMultiBankAllocator` across VGPR/SGPR/LDS banks, fallback stubs, and 64-bit pointer math."""
  alloc = RdnaMultiBankAllocator()
  assert alloc.used_vgpr_count == 4
  assert alloc.used_sgpr_count == 8

  v_in = alloc.get_abi_input_register("in0")
  assert v_in.index == 4
  v_x = alloc.get_register("x")
  assert v_x.index == 6
  _ = [alloc.get_register(f"r{i}") for i in range(3)]
  assert alloc.used_vgpr_count % 4 == 0
  s_a = alloc.get_scalar_register("sa")
  assert s_a.index == 4
  s_pair = alloc.get_sgpr_pair("kptr")
  assert s_pair.count == 2
  assert s_pair.index % 2 == 0
  with alloc.temp_scope():
    assert isinstance(allocate_scalar_or_vgpr_temp(alloc), RdnaSGPR)
    assert allocate_64bit_vgpr_pair(alloc).count == 2
    assert allocate_aligned_vgpr_slice(alloc, 8).count == 8
    assert alloc.allocate_sgpr_pair().count == 2
    assert alloc.allocate_aligned_temp(4)[0].index % 4 == 0
    assert alloc.get_aligned_block("frag", 4)[0].index % 4 == 0

  assert alloc.allocate_lds_bytes(20, align=16) == 0
  assert alloc.allocate_lds_bytes(32, align=16) == 32
  assert alloc.used_lds_bytes == 64

  g = LogicalGraph(nodes={"n": LogicalNode("n", "Input")})
  alloc.build_liveness(g)
  alloc.record_usage("n")
  alloc.reset()
  assert alloc.used_lds_bytes == 0

  # Fallback allocator stubs
  plain = _PlainVgprStubAllocator(start_idx=5)
  assert isinstance(allocate_scalar_or_vgpr_temp(plain), RdnaVGPR)
  assert allocate_64bit_vgpr_pair(plain).index == 6
  assert allocate_aligned_vgpr_slice(plain, 4).index == 4

  aligned_only = _AlignedOnlyStubAllocator()
  assert allocate_64bit_vgpr_pair(aligned_only) == RdnaVGPR(index=16, count=2)
  assert allocate_aligned_vgpr_slice(aligned_only, 4) == RdnaVGPR(index=16, count=4)

  non_vgpr = _AlignedNonVgprStubAllocator()
  assert allocate_64bit_vgpr_pair(non_vgpr).count == 2
  assert allocate_aligned_vgpr_slice(non_vgpr, 4).count == 4

  # 64-bit pointer helpers
  assert split_64bit_vgpr(RdnaSGPR(index=0)) == (RdnaVGPR(index=2), RdnaVGPR(index=3))
  dst_p = RdnaVGPR(index=8, count=2)
  assert len(emit_64bit_vptr_init(dst_p, RdnaSGPR(index=6, count=2))) == 2
  assert len(emit_64bit_vptr_init(dst_p, RdnaSGPR(index=6, count=1))) == 2
  assert len(emit_64bit_vptr_init(dst_p, RdnaVGPR(index=4, count=2))) == 2
  assert len(emit_64bit_vptr_init(dst_p, RdnaVGPR(index=5, count=1))) == 2
  assert len(emit_64bit_vptr_init(dst_p, None)) == 2
  assert len(emit_64bit_vptr_from_sgpr_base(dst_p, RdnaSGPR(index=6, count=2), None)) == 2
  assert len(emit_64bit_vptr_from_sgpr_base(dst_p, RdnaSGPR(index=6, count=2), RdnaVGPR(index=1))) == 3
  assert len(emit_64bit_vptr_advance(dst_p, 4)) == 2
  assert len(emit_64bit_vptr_advance(dst_p, RdnaVGPR(index=1))) == 2
  assert len(emit_64bit_base_plus_voffset(dst_p, RdnaVGPR(index=4, count=2), RdnaVGPR(index=1))) == 3


def test_amdhsa_abi_planning_envelopes_and_msgpack_codec() -> None:
  """Verify `plan_rdna_kernel_abi`, prologue/epilogue builders, and all `MsgPackValue` wire tiers & errors."""
  assert sanitize_rdna_kernel_symbol("  ") == "switcheroo_kernel"
  assert sanitize_rdna_kernel_symbol("9bad-name") == "switcheroo_9bad_name"
  assert sanitize_rdna_kernel_symbol("valid_sym") == "valid_sym"

  prof = GFX_ARCH_PROFILES["gfx1100"]
  nodes = [
    LogicalNode("x", "Input", attributes={"name": "x"}),
    LogicalNode("add", "Add"),
    LogicalNode("o1", "Output"),
    LogicalNode("o2", "Output"),
  ]
  plan = plan_rdna_kernel_abi("my_k", nodes, {"add": ["x"], "o1": ["add"], "o2": ["add"]}, prof)
  assert len(plan.output_params) == 1

  # Implicit output fallback when no explicit Output node exists
  plan_imp = plan_rdna_kernel_abi("imp_k", [LogicalNode("a", "Add")], {}, prof)
  assert len(plan_imp.output_params) == 1
  plan_unwired_out = plan_rdna_kernel_abi("unw_k", [LogicalNode("o", "Output")], {}, prof)
  assert len(plan_unwired_out.output_params) == 0
  plan_empty = plan_rdna_kernel_abi("emp_k", [], {}, prof)
  assert emit_amdhsa_input_loads(plan_empty, {}, frozenset()) == ([], 6)

  assert len(emit_amdhsa_prologue(plan)) == 10
  in_ptr, _ = emit_amdhsa_input_loads(plan, {"x": RdnaVGPR(index=5)}, frozenset({"x"}))
  in_scl, s_next = emit_amdhsa_input_loads(plan, {"x": RdnaVGPR(index=4)}, frozenset())
  assert any(isinstance(n, RdnaInstruction) and n.opcode == "v_add_co_u32" for n in in_ptr)
  assert any(isinstance(n, RdnaInstruction) and n.opcode == "global_load_b32" for n in in_scl)
  epi = emit_amdhsa_output_epilogue(next(iter(plan.output_params.values())), RdnaVGPR(index=8), prof, out_sgpr_base=7)
  assert any(isinstance(n, RdnaInstruction) and n.opcode == "global_store_b32" for n in epi)
  _ = s_next

  kd_blk = build_amdhsa_kernel_descriptor_block(plan, used_vgprs=12, used_sgprs=16, lds_bytes=512)
  md_blk = build_amdgpu_metadata_block(plan, used_vgprs=12, used_sgprs=16, lds_bytes=512)
  assert ".amdhsa_kernarg_size" in kd_blk.to_text()
  assert "amdhsa.version:" in md_blk.to_text()

  # Exercise all integer, string, array, and map binary MessagePack tags
  big_str_8 = "a" * 40
  big_str_16 = "b" * 300
  big_list_16 = MsgPackList(tuple(MsgPackInt(i) for i in range(20)))
  big_map_16 = MsgPackMap(tuple((f"k{i}", MsgPackInt(i)) for i in range(18)))
  sample = MsgPackMap(
    (
      ("b_t", MsgPackBool(True)),
      ("b_f", MsgPackBool(False)),
      ("i_posfix", MsgPackInt(7)),
      ("i_negfix", MsgPackInt(-5)),
      ("i_u8", MsgPackInt(200)),
      ("i_u16", MsgPackInt(1000)),
      ("i_u32", MsgPackInt(100_000)),
      ("i_u64", MsgPackInt(5_000_000_000)),
      ("i_s8", MsgPackInt(-100)),
      ("i_s16", MsgPackInt(-1000)),
      ("i_s32", MsgPackInt(-100_000)),
      ("i_s64", MsgPackInt(-5_000_000_000)),
      ("s_fix", MsgPackStr("ok")),
      ("s_8", MsgPackStr(big_str_8)),
      ("s_16", MsgPackStr(big_str_16)),
      ("l_fix", MsgPackList((MsgPackInt(1),))),
      ("l_16", big_list_16),
      ("m_16", big_map_16),
    )
  )
  wire = encode_msgpack(sample)
  dec = decode_msgpack(wire)
  assert dec == Ok(sample)

  # 32-bit str32 / array32 / map32 wire headers
  s32_hdr = struct.pack(">BI", 0xDB, 3) + b"xyz"
  assert decode_msgpack(s32_hdr) == Ok(MsgPackStr("xyz"))
  _ = encode_msgpack(MsgPackStr("c" * 65536))
  a32_hdr = struct.pack(">BI", 0xDD, 1) + b"\x01"
  assert decode_msgpack(a32_hdr) == Ok(MsgPackList((MsgPackInt(1),)))
  m32_hdr = struct.pack(">BI", 0xDF, 1) + b"\xa1k\x02"
  assert decode_msgpack(m32_hdr) == Ok(MsgPackMap((("k", MsgPackInt(2)),)))

  # Error branches in MessagePack decoder & AMDHSA metadata unpacker
  for bad_buf in (
    b"",
    b"\xc1",
    b"\xcd\x01",
    b"\xd9",
    b"\xd9\x05ab",
    b"\xdc\x00",
    b"\x91",
    b"\xde\x00",
    b"\x81",
    b"\x81\x01\x01",
    b"\x81\xa1k",
  ):
    assert isinstance(decode_msgpack(bad_buf), Err)

  mp_meta = build_amdhsa_metadata_msgpack(plan, used_vgprs=12, used_sgprs=16, lds_bytes=256)
  parsed_meta = parse_amdhsa_metadata_msgpack(mp_meta)
  assert isinstance(parsed_meta, Ok)
  assert parsed_meta.value[0] == "my_k"
  assert parsed_meta.value[4] == 256

  assert isinstance(parse_amdhsa_metadata_msgpack(b""), Err)
  assert isinstance(parse_amdhsa_metadata_msgpack(encode_msgpack(MsgPackInt(1))), Err)
  assert isinstance(parse_amdhsa_metadata_msgpack(encode_msgpack(MsgPackMap(()))), Err)
  non_map_arg: MsgPackValue = MsgPackMap(
    (("amdhsa.kernels", MsgPackList((MsgPackMap(((".args", MsgPackList((MsgPackInt(0),))),)),))),)
  )
  assert isinstance(parse_amdhsa_metadata_msgpack(encode_msgpack(non_map_arg)), Ok)
  no_args_map: MsgPackValue = MsgPackMap((("amdhsa.kernels", MsgPackList((MsgPackMap(((".name", MsgPackStr("k")),)),))),))
  assert isinstance(parse_amdhsa_metadata_msgpack(encode_msgpack(no_args_map)), Ok)
