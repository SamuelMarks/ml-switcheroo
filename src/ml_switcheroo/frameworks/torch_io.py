"""PyTorch IO Mixin and serialization helpers."""

import textwrap

from ml_switcheroo.frameworks.dialect_contracts import (
  TORCH_DIALECT_CONTRACT,
  ExecutableDialectContract,
  SpatialLayout,
)


class TorchIOMixin:
  """Mixin class providing PyTorch-specific IO and `FrontendDialectContract` (`NCHW`, `STATEFUL_OOP`)."""

  @property
  def default_spatial_layout(self) -> SpatialLayout:
    """Return PyTorch's default convolution spatial layout (`SpatialLayout.NCHW`).

    Returns:
        `SpatialLayout.NCHW`.
    """
    return SpatialLayout.NCHW

  @property
  def dialect_contract(self) -> ExecutableDialectContract:
    """Return the `FrontendDialectContract` (`SpatialLayout.NCHW`, `StateParadigm.STATEFUL_OOP`) for PyTorch.

    Returns:
        `TORCH_DIALECT_CONTRACT`.
    """
    return TORCH_DIALECT_CONTRACT

  def get_serialization_imports(self) -> list[str]:
    """Return Python import statements required for PyTorch IO operations.

    Returns:
        List[str]: A list of Python import statements needed to serialize or
            deserialize PyTorch objects.
    """
    return ["import torch"]

  def get_serialization_syntax(self, op: str, file_arg: str, object_arg: str | None = None) -> str:
    """Generate PyTorch-specific syntax for save and load operations.

    Args:
        op (str): The operation to perform, either "save" or "load".
        file_arg (str): The name or path of the target file as a string expression.
        object_arg (Optional[str]): The name of the PyTorch object to save.
            Required if op is "save". Defaults to None.

    Returns:
        str: A Python code snippet representing the torch.save or torch.load
            operation, or an empty string if the operation is unsupported.
    """
    if op == "save" and object_arg:
      return f"torch.save({object_arg}, {file_arg})"
    if op == "load":
      return f"torch.load({file_arg})"
    return ""

  def get_weight_conversion_imports(self) -> list[str]:
    """Return Python imports required for weight migration script logic.

    Returns:
        List[str]: A list of PyTorch-related import statements necessary
            for running generated weight migration or conversion scripts.
    """
    return ["import torch", "try:", "    import safetensors.torch", "except ImportError:", "    pass"]

  def get_weight_load_code(self, path_var: str) -> str:
    """Generate PyTorch-specific python code to load checkpoint weights into a dictionary.

    Args:
        path_var (str): The variable name containing the file path of the
            checkpoint (.pth/.pt/.safetensors) file to be loaded.

    Returns:
        str: PyTorch code representing checkpoint loading logic, CPU mapping to avoid
            CUDA dependencies, and common state-dict structure unwrapping.
    """
    return textwrap.dedent(
      f"""
            if str({path_var}).endswith(".safetensors"):
                loaded = safetensors.torch.load_file({path_var})
            else:
                # Load PyTorch checkpoint to CPU to avoid CUDA dependency
                loaded = torch.load({path_var}, map_location='cpu', weights_only=True)

            # Unwrap common checkpoint formats
            if isinstance(loaded, dict) and 'state_dict' in loaded:
                raw_state = loaded['state_dict']
            else:
                raw_state = loaded

            if not isinstance(raw_state, dict):
                raise ValueError(f"Expected dict-like checkpoint, got {{type(loaded)}}")
            """
    )

  def get_tensor_to_numpy_expr(self, tensor_var: str) -> str:
    """Generate the PyTorch expression for converting a tensor to a NumPy array.

    Args:
        tensor_var (str): The name of the PyTorch tensor variable.

    Returns:
        str: A PyTorch code expression that detaches the tensor, moves it to CPU,
            and converts it to a NumPy ndarray.
    """
    return f"{tensor_var}.detach().cpu().numpy()"

  def get_weight_save_code(self, state_var: str, path_var: str) -> str:
    """Generate PyTorch-specific python code to save dictionary weights.

    Args:
        state_var (str): The name of the dictionary variable containing NumPy arrays.
        path_var (str): The file path variable where the PyTorch checkpoint should
            be saved.

    Returns:
        str: Python code that converts each NumPy array in the state dictionary
            to a PyTorch tensor, and saves the resulting dictionary using torch.save or safetensors.
    """
    return textwrap.dedent(
      f"""
            converted_state = {{k: torch.from_numpy(v) for k, v in {state_var}.items()}}
            if str({path_var}).endswith(".safetensors"):
                safetensors.torch.save_file(converted_state, {path_var})
            else:
                torch.save(converted_state, {path_var})
            """
    )
