"""Type casting utilities for semantic resolution.

Aligns numeric types and handles casting edge cases across frameworks.
"""

import typing

from ml_switcheroo.core.dsl import FrameworkVariant, OperationDef


class TypeCaster:
  """Handles numeric type alignment between frameworks.

  Attributes:
      CAST_ALIASES: Mapping of framework names to canonical numeric type aliases (`typing.ClassVar[dict[str, dict[str, str]]]`).
  """

  # Simplistic direct cast map
  CAST_ALIASES: typing.ClassVar[dict[str, dict[str, str]]] = {
    "pytorch": {
      "torch.float64": "float64",
      "torch.float32": "float32",
      "torch.float16": "float16",
    },
    "torch": {
      "torch.float64": "float64",
      "torch.float32": "float32",
      "torch.float16": "float16",
    },
    "jax": {
      "jnp.float64": "float64",
      "jnp.float32": "float32",
      "jnp.float16": "float16",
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
      if arg_name is not None and target_variant.casts and arg_name in target_variant.casts:
        return target_variant.casts[arg_name]
      if target_variant.output_cast:
        return target_variant.output_cast
    aligned = self.cast(source_type, source_framework, target_framework)
    if aligned == source_type and op_def is not None and op_def.return_type and op_def.return_type != "Any":
      return op_def.return_type
    return aligned
