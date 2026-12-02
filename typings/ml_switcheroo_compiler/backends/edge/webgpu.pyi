"""Strict type stubs for `ml_switcheroo_compiler.backends.edge.webgpu` (v0.0.4)."""

from ml_switcheroo_compiler.backends.base_generator import BaseGenerator
from ml_switcheroo_compiler.backends.typeclasses import HostOperand
from ml_switcheroo_ir import IRNode

class WebGPUCodeGenerator(BaseGenerator):
  """WebGPU WGSL compute shader code generator."""

  def visit_AvgPool3D(
    self,
    node: IRNode,
    input_vars: list[str],
    **kwargs: HostOperand,
  ) -> tuple[list[str], str, str, str]:
    """Emit WGSL 3D average pooling compute shader bindings and body.

    Args:
        node: `AvgPool3D` `IRNode` to lower.
        input_vars: Bound WGSL input buffer identifiers.
        kwargs: Optional backend lowering options.

    Returns:
        Tuple `(bindings, workgroup_decl, shader_body, dispatch_meta)`.
    """

  def generate_training_step(
    self,
    wrt_inputs: list[str] | None = ...,
    target_output: str | None = ...,
  ) -> str:
    """Emit fused forward + backward WGSL compute shaders for on-device training.

    Args:
        wrt_inputs: Optional list of parameter node IDs to differentiate with respect to.
        target_output: Optional scalar loss output node ID.

    Returns:
        Generated WGSL training pipeline source string.
    """

__all__ = ["WebGPUCodeGenerator"]
