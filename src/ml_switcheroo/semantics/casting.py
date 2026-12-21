"""Type casting utilities and `CheckedIso` dtype bijections for semantic resolution.

Aligns numeric types and provides lawful `CheckedIso[str, str]` witnesses composed via
`compose_checked_iso` and `invert_checked_iso` across frameworks.
"""

from __future__ import annotations

import typing

from ml_switcheroo_compiler.contracts.iso import (
  CheckedIso,
  compose_checked_iso,
  invert_checked_iso,
)
from ml_switcheroo_compiler.core.errors import CompilerDomainError, ShapeDTypeFault
from ml_switcheroo_ir import Err, Ok, Result

from ml_switcheroo.core.dsl import FrameworkVariant, OperationDef


class TypeCaster:
  """Handles numeric type alignment between frameworks.

  Attributes:
      CAST_ALIASES: Mapping of framework names to canonical numeric type aliases (`typing.ClassVar[dict[str, dict[str, str]]]`).
  """

  CAST_ALIASES: typing.ClassVar[dict[str, dict[str, str]]] = {
    "pytorch": {
      "torch.float64": "float64",
      "torch.float32": "float32",
      "torch.float16": "float16",
      "torch.int64": "int64",
      "torch.int32": "int32",
      "torch.bool": "bool",
    },
    "torch": {
      "torch.float64": "float64",
      "torch.float32": "float32",
      "torch.float16": "float16",
      "torch.int64": "int64",
      "torch.int32": "int32",
      "torch.bool": "bool",
    },
    "jax": {
      "jnp.float64": "float64",
      "jnp.float32": "float32",
      "jnp.float16": "float16",
      "jnp.int64": "int64",
      "jnp.int32": "int32",
      "jnp.bool_": "bool",
    },
    "mlx": {
      "mx.float64": "float64",
      "mx.float32": "float32",
      "mx.float16": "float16",
      "mx.int64": "int64",
      "mx.int32": "int32",
      "mx.bool_": "bool",
    },
    "numpy": {
      "np.float64": "float64",
      "np.float32": "float32",
      "np.float16": "float16",
      "np.int64": "int64",
      "np.int32": "int32",
      "np.bool_": "bool",
    },
  }

  def cast(self, source_type: str, source_framework: str, target_framework: str) -> str:
    """Align numeric types between frameworks.

    Args:
        source_type: The type string from the source framework.
        source_framework: The source framework name.
        target_framework: The target framework name.

    Returns:
        The aligned type string for the target framework.
    """
    normalized_type = source_type
    if source_framework in self.CAST_ALIASES:
      normalized_type = self.CAST_ALIASES[source_framework].get(source_type, source_type)

    if target_framework in self.CAST_ALIASES:
      for tgt_type, norm_type in self.CAST_ALIASES[target_framework].items():
        if norm_type == normalized_type:
          return tgt_type

    return normalized_type

  def cast_for_variant(
    self,
    source_type: str,
    source_framework: str,
    target_framework: str,
    target_variant: FrameworkVariant | None = None,
    op_def: OperationDef | None = None,
    *,
    arg_name: str | None = None,
  ) -> str:
    """Resolve the target numeric type using ``FrameworkVariant`` and ``OperationDef`` cast metadata.

    Args:
        source_type: Source framework dtype string.
        source_framework: Source framework identifier.
        target_framework: Target framework identifier.
        target_variant: Optional target ``FrameworkVariant`` carrying ``type_cast_map`` or ``output_cast``.
        op_def: Optional ``OperationDef`` supplying fallback ``return_type``.
        arg_name: Optional canonical standard parameter name for ``type_cast_map`` lookup.

    Returns:
        Resolved target dtype expression string.
    """
    if target_variant is not None:
      cast_map = target_variant.type_cast_map
      if cast_map is None:
        raw_casts = (target_variant.model_extra or {}).get("casts")
        if isinstance(raw_casts, dict):
          cast_map = {str(k): str(v) for k, v in raw_casts.items() if isinstance(v, str)}
      if arg_name is not None and cast_map and arg_name in cast_map:
        return cast_map[arg_name]
      if target_variant.output_cast:
        return target_variant.output_cast
    aligned = self.cast(source_type, source_framework, target_framework)
    if (
      aligned == source_type and op_def is not None and op_def.return_type and op_def.return_type not in ("Any", "Tensor")
    ):
      return op_def.return_type
    return aligned


def build_framework_to_canonical_dtype_iso(
  framework: str,
  caster: TypeCaster | None = None,
) -> CheckedIso[str, str]:
  """Build a checked bijection ``CheckedIso[str, str]`` between ``framework`` dtypes and canonical dtypes.

  Args:
      framework: Registered framework key in ``TypeCaster.CAST_ALIASES``.
      caster: Optional ``TypeCaster`` instance.

  Returns:
      ``CheckedIso[str, str]`` mapping framework dtype strings `<->` canonical dtype names.
  """
  active_caster = caster or TypeCaster()
  fw_map = active_caster.CAST_ALIASES.get(framework, {})
  inv_map = {canon: fw_dt for fw_dt, canon in fw_map.items()}

  def _to_canonical(fw_dtype: str) -> Result[CompilerDomainError, str]:
    """Map ``fw_dtype`` to canonical dtype name.

    Args:
        fw_dtype: Framework-qualified dtype string.

    Returns:
        ``Ok(canonical_dtype)`` or ``Err(ShapeDTypeFault)``.
    """
    if fw_dtype in fw_map:
      return Ok(fw_map[fw_dtype])
    return Err(
      ShapeDTypeFault(
        node_id=None,
        op_type=None,
        expected=f"known {framework} dtype",
        actual=fw_dtype,
        reason=f"Unknown {framework} dtype '{fw_dtype}'.",
      )
    )

  def _from_canonical(canon_dtype: str) -> Result[CompilerDomainError, str]:
    """Map canonical dtype name back to ``framework`` dtype string.

    Args:
        canon_dtype: Canonical dtype string.

    Returns:
        ``Ok(framework_dtype)`` or ``Err(ShapeDTypeFault)``.
    """
    if canon_dtype in inv_map:
      return Ok(inv_map[canon_dtype])
    return Err(
      ShapeDTypeFault(
        node_id=None,
        op_type=None,
        expected="canonical dtype",
        actual=canon_dtype,
        reason=f"Unknown canonical dtype '{canon_dtype}' for {framework}.",
      )
    )

  return CheckedIso(to_target=_to_canonical, from_target=_from_canonical)


def build_dtype_checked_iso(
  source_framework: str,
  target_framework: str,
  caster: TypeCaster | None = None,
) -> CheckedIso[str, str]:
  """Compose ``source_framework <-> canonical <-> target_framework`` via ``compose_checked_iso``.

  Args:
      source_framework: Source dialect key.
      target_framework: Target dialect key.
      caster: Optional ``TypeCaster`` instance.

  Returns:
      Composed ``CheckedIso[str, str]`` bijection.
  """
  src_iso = build_framework_to_canonical_dtype_iso(source_framework, caster)
  dst_iso = invert_checked_iso(build_framework_to_canonical_dtype_iso(target_framework, caster))
  return compose_checked_iso(src_iso, dst_iso)


TORCH_CANONICAL_DTYPE_ISO: CheckedIso[str, str] = build_framework_to_canonical_dtype_iso("torch")
JAX_CANONICAL_DTYPE_ISO: CheckedIso[str, str] = build_framework_to_canonical_dtype_iso("jax")
TORCH_TO_JAX_DTYPE_ISO: CheckedIso[str, str] = build_dtype_checked_iso("torch", "jax")
JAX_TO_TORCH_DTYPE_ISO: CheckedIso[str, str] = invert_checked_iso(TORCH_TO_JAX_DTYPE_ISO)
