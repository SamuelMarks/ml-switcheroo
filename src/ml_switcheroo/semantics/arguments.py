"""Argument packing and unpacking for semantic resolution.

Maps source keyword arguments to abstract standard kwargs and vice versa,
handling variadic arguments and renaming.
"""

import typing

from ml_switcheroo_compiler.contracts.iso import CheckedIso, invert_checked_iso
from ml_switcheroo_compiler.core.errors import CompilerDomainError, InvariantViolationFault, ShapeDTypeFault
from ml_switcheroo_ir import Err, Ok, Result
from pydantic import JsonValue

from ml_switcheroo.core.dsl import FrameworkVariant, OperationDef, ParameterDef

ArgVal: typing.TypeAlias = JsonValue | tuple["ArgVal", ...]
MappingRule: typing.TypeAlias = str | typing.Mapping[str, str] | JsonValue


def _variant_to_mapping_rules(variant: FrameworkVariant) -> dict[str, MappingRule]:
  """Convert a ``FrameworkVariant`` into keyword-to-standard mapping rules.

  Args:
      variant: ``FrameworkVariant`` model defining ``args`` and ``pack_to_tuple``.

  Returns:
      Dictionary mapping framework keyword names to standard names or ``{'pack_to': ...}`` rules.
  """
  rules: dict[str, MappingRule] = {}
  if variant.args:
    for std_name, fw_name in variant.args.items():
      if fw_name is not None:
        fw_key = str(fw_name)
        if variant.pack_to_tuple and std_name == variant.pack_to_tuple:
          rules[fw_key] = {"pack_to": variant.pack_to_tuple}
        else:
          rules[fw_key] = std_name
  return rules


class ArgumentPacker:
  """Packs source kwargs into abstract standard kwargs."""

  def pack(
    self,
    source_kwargs: typing.Mapping[str, ArgVal],
    mapping_rules: FrameworkVariant | typing.Mapping[str, MappingRule],
  ) -> dict[str, ArgVal]:
    """Pack source kwargs according to a ``FrameworkVariant`` or mapping rules.

    Args:
        source_kwargs: Keyword arguments from the source framework.
        mapping_rules: ``FrameworkVariant`` model or rules defining how to map to abstract kwargs.

    Returns:
        Dictionary of packed abstract kwargs.
    """
    resolved_rules: typing.Mapping[str, MappingRule] = (
      _variant_to_mapping_rules(mapping_rules) if isinstance(mapping_rules, FrameworkVariant) else mapping_rules
    )
    abstract_kwargs: dict[str, ArgVal] = {}
    packed_lists: dict[str, list[ArgVal]] = {}
    for source_key, value in source_kwargs.items():
      if source_key in resolved_rules:
        target_rule = resolved_rules[source_key]
        if isinstance(target_rule, str):
          abstract_kwargs[target_rule] = value
        elif isinstance(target_rule, dict) and "pack_to" in target_rule:
          pack_key = str(target_rule["pack_to"])
          if pack_key not in packed_lists:
            packed_lists[pack_key] = []
          packed_lists[pack_key].append(value)

    # Convert packed lists to tuples if needed
    for key, val_list in packed_lists.items():
      abstract_kwargs[key] = tuple(val_list)

    return abstract_kwargs

  def pack_operation(
    self,
    source_kwargs: typing.Mapping[str, ArgVal],
    op_def: OperationDef,
    source_framework: str,
  ) -> dict[str, ArgVal]:
    """Pack ``source_kwargs`` into canonical ``op_def`` standard arguments for ``source_framework``.

    Args:
        source_kwargs: Source framework keyword arguments.
        op_def: Validated ``OperationDef`` defining standard parameters and variants.
        source_framework: Source framework identifier.

    Returns:
        Packed dictionary keyed by canonical ``op_def.std_args`` names.
    """
    variant = op_def.variants.get(source_framework)
    std_names = {p.name if isinstance(p, ParameterDef) else p for p in op_def.std_args}
    if variant is None:
      return {k: v for k, v in source_kwargs.items() if k in std_names}
    packed = self.pack(source_kwargs, variant)
    for k, v in source_kwargs.items():
      if k in std_names and k not in packed:
        packed[k] = v
    return packed


class ArgumentUnpacker:
  """Unpacks abstract standard kwargs into target kwargs."""

  def unpack(
    self,
    abstract_kwargs: typing.Mapping[str, ArgVal],
    mapping_rules: FrameworkVariant | typing.Mapping[str, MappingRule],
  ) -> dict[str, ArgVal]:
    """Unpack abstract kwargs according to a ``FrameworkVariant`` or mapping rules.

    Args:
        abstract_kwargs: Keyword arguments from the abstract operation.
        mapping_rules: ``FrameworkVariant`` model or rules defining how to map from abstract kwargs.

    Returns:
        Dictionary of target kwargs.
    """
    resolved_rules: typing.Mapping[str, MappingRule] = (
      _variant_to_mapping_rules(mapping_rules) if isinstance(mapping_rules, FrameworkVariant) else mapping_rules
    )
    target_kwargs: dict[str, ArgVal] = {}
    # Invert mapping rules for unpacking
    inverse_rules: dict[str, str] = {}
    for src_key, target_rule in resolved_rules.items():
      if isinstance(target_rule, str):
        inverse_rules[target_rule] = src_key
      elif isinstance(target_rule, dict) and "pack_to" in target_rule:
        pack_key = str(target_rule["pack_to"])
        inverse_rules[pack_key] = src_key

    for abs_key, value in abstract_kwargs.items():
      if abs_key in inverse_rules:
        target_key = inverse_rules[abs_key]
        # For variadic unpacked values passed as tuple, simply pass them through
        target_kwargs[target_key] = value

    return target_kwargs

  def unpack_operation(
    self,
    abstract_kwargs: typing.Mapping[str, ArgVal],
    op_def: OperationDef,
    target_framework: str,
  ) -> dict[str, ArgVal]:
    """Unpack canonical ``op_def`` arguments into target keyword arguments for ``target_framework``.

    Args:
        abstract_kwargs: Canonical abstract keyword arguments.
        op_def: Validated ``OperationDef`` defining standard parameters and variants.
        target_framework: Target framework identifier.

    Returns:
        Unpacked keyword dictionary for ``target_framework``.
    """
    variant = op_def.variants.get(target_framework)
    if variant is None or not variant.args:
      return dict(abstract_kwargs)
    return self.unpack(abstract_kwargs, variant)


def build_argument_checked_iso(
  variant: FrameworkVariant,
) -> CheckedIso[dict[str, ArgVal], dict[str, ArgVal]]:
  """Construct a ``CheckedIso[dict[str, ArgVal], dict[str, ArgVal]]`` for parameter name bijection.

  Args:
      variant: ``FrameworkVariant`` defining injective ``args`` parameter mappings.

  Returns:
      ``CheckedIso`` mapping framework kwargs `<->` canonical standard kwargs.
  """
  packer = ArgumentPacker()
  unpacker = ArgumentUnpacker()
  allowed_src = {str(fw_name) for fw_name in (variant.args or {}).values() if fw_name is not None}
  allowed_std = {std_name for std_name, fw_name in (variant.args or {}).items() if fw_name is not None}

  def _to_std(src_kwargs: dict[str, ArgVal]) -> Result[CompilerDomainError, dict[str, ArgVal]]:
    """Pack ``src_kwargs`` into standard kwargs, rejecting unmapped parameter keys.

    Args:
        src_kwargs: Framework-specific keyword arguments.

    Returns:
        ``Ok(abstract_kwargs)`` or ``Err(InvariantViolationFault)``.
    """
    unknown = sorted(set(src_kwargs.keys()) - allowed_src)
    if unknown:
      return Err(
        InvariantViolationFault(
          subsystem="arguments.pack",
          invariant="known_source_keys",
          context=f"Unmapped source parameter keys: {unknown}",
        )
      )
    return Ok(packer.pack(src_kwargs, variant))

  def _from_std(std_kwargs: dict[str, ArgVal]) -> Result[CompilerDomainError, dict[str, ArgVal]]:
    """Unpack ``std_kwargs`` into framework kwargs, rejecting unmapped standard keys.

    Args:
        std_kwargs: Canonical standard keyword arguments.

    Returns:
        ``Ok(target_kwargs)`` or ``Err(InvariantViolationFault)``.
    """
    unknown = sorted(set(std_kwargs.keys()) - allowed_std)
    if unknown:
      return Err(
        InvariantViolationFault(
          subsystem="arguments.unpack",
          invariant="known_std_keys",
          context=f"Unmapped abstract parameter keys: {unknown}",
        )
      )
    return Ok(unpacker.unpack(std_kwargs, variant))

  return CheckedIso(to_target=_to_std, from_target=_from_std)


def build_axis_permutation_iso(perm: tuple[int, ...]) -> CheckedIso[tuple[int, ...], tuple[int, ...]]:
  """Construct a lawful ``CheckedIso[tuple[int, ...], tuple[int, ...]]`` for an axis permutation ``perm``.

  Args:
      perm: Valid permutation of ``tuple(range(len(perm)))``.

  Returns:
      ``CheckedIso`` permuting and un-permuting shape/axis tuples of rank ``len(perm)``.

  Raises:
      ValueError: If ``perm`` is not a bijection of ``range(len(perm))``.
  """
  rank = len(perm)
  if sorted(perm) != list(range(rank)):
    raise ValueError(f"Expected valid axis permutation of range({rank}), got {perm}.")
  inv = [0] * rank
  for out_idx, in_idx in enumerate(perm):
    inv[in_idx] = out_idx
  inv_perm = tuple(inv)

  def _forward(shape: tuple[int, ...]) -> Result[CompilerDomainError, tuple[int, ...]]:
    """Permute ``shape`` by ``perm``.

    Args:
        shape: Input dimension tuple of rank ``rank``.

    Returns:
        ``Ok(permuted_shape)`` or ``Err(ShapeDTypeFault)``.
    """
    if len(shape) != rank:
      return Err(
        ShapeDTypeFault(
          node_id=None,
          op_type=None,
          expected=f"rank-{rank}",
          actual=f"rank-{len(shape)}",
          reason=f"Expected rank {rank} for permutation {perm}, got {shape}.",
        )
      )
    return Ok(tuple(shape[i] for i in perm))

  def _backward(shape: tuple[int, ...]) -> Result[CompilerDomainError, tuple[int, ...]]:
    """Un-permute ``shape`` by ``inv_perm``.

    Args:
        shape: Permuted dimension tuple of rank ``rank``.

    Returns:
        ``Ok(original_shape)`` or ``Err(ShapeDTypeFault)``.
    """
    if len(shape) != rank:
      return Err(
        ShapeDTypeFault(
          node_id=None,
          op_type=None,
          expected=f"rank-{rank}",
          actual=f"rank-{len(shape)}",
          reason=f"Expected rank {rank} for inverse permutation {inv_perm}, got {shape}.",
        )
      )
    return Ok(tuple(shape[i] for i in inv_perm))

  return CheckedIso(to_target=_forward, from_target=_backward)


NCHW_TO_NHWC_SHAPE_ISO: CheckedIso[tuple[int, ...], tuple[int, ...]] = build_axis_permutation_iso((0, 2, 3, 1))
NHWC_TO_NCHW_SHAPE_ISO: CheckedIso[tuple[int, ...], tuple[int, ...]] = invert_checked_iso(NCHW_TO_NHWC_SHAPE_ISO)
OIHW_TO_HWIO_WEIGHT_SHAPE_ISO: CheckedIso[tuple[int, ...], tuple[int, ...]] = build_axis_permutation_iso((2, 3, 1, 0))
HWIO_TO_OIHW_WEIGHT_SHAPE_ISO: CheckedIso[tuple[int, ...], tuple[int, ...]] = invert_checked_iso(
  OIHW_TO_HWIO_WEIGHT_SHAPE_ISO
)
