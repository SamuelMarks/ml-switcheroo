"""Plugin for translating Device Availability Checks.

This module maps framework-specific availability checks (e.g., ``torch.cuda.is_available()``)
to the target framework's equivalent by querying the active ``FrameworkAdapter``.

Decoupling:
Instead of hardcoding JAX or TensorFlow logic, this plugin delegates syntax generation
to ``adapter.get_device_check_syntax()``.
"""

import libcst as cst

from ml_switcheroo.core.hooks import HookContext, register_hook
from ml_switcheroo.frameworks.base import get_adapter, resolve_dialect_capabilities


@register_hook("cuda_is_available")
def transform_cuda_check(node: cst.Call, ctx: HookContext) -> cst.BaseExpression:
  """Plugin Hook: Transforms CUDA availability check.

  Triggers:
      ``torch.cuda.is_available()`` via 'cuda_is_available' plugin key.

  Transformation:
      Input:  ``torch.cuda.is_available()``
       Output (JAX):   ``len(jax.devices('gpu')) > 0``
       Output (Keras): ``len(keras.config.list_logical_devices('GPU')) > 0``
       Output (NumPy): ``False``

  Args:
      node: The original CST Call node.
      ctx: HookContext for target framework access.

  Returns:
      A CST Expression representing the boolean check.

  """
  # 1. Retrieve Target DevicePlaceable Witness
  target_framework = ctx.target_framework
  try:
    raw_adapter = get_adapter(target_framework)
  except (ImportError, KeyError, ValueError, TypeError, RuntimeError):
    return node

  adapter = resolve_dialect_capabilities(raw_adapter).device if raw_adapter is not None else None
  if adapter is None:
    return node

  # 3. Query Adapter Syntax
  try:
    check_code = adapter.get_device_check_syntax()
  except NotImplementedError:
    return node
  except (ValueError, TypeError, KeyError, RuntimeError):
    # Safety catch for adapter logic errors
    return node

  if not check_code:
    return node

  # 3. Parse into CST
  try:
    return cst.parse_expression(check_code)
  except cst.ParserSyntaxError:
    return node
