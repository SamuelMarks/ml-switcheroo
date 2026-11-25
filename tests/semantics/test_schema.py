"""Tests for the Semantic Knowledge Base schema validator."""

import pytest
from pydantic import ValidationError

from ml_switcheroo.core.dsl import DirectCallRewrite, InfixOpRewrite, UnsupportedRewrite
from ml_switcheroo.semantics.schema import (
  FrameworkTraits,
  PluginTraits,
  SemanticsFile,
  StructuralTraits,
  VariantMappingModel,
  validate_yaml_schema,
)


def test_validate_yaml_schema_valid() -> None:
  """Test validating a well-formed YAML string."""
  yaml_str = """
    __frameworks__:
      pytorch:
        extends: "base"
        alias:
          module: "torch"
          name: "th"
    """
  result = validate_yaml_schema(yaml_str)
  assert isinstance(result, SemanticsFile)
  assert result.frameworks is not None
  assert "pytorch" in result.frameworks
  assert result.frameworks["pytorch"].extends == "base"
  assert result.frameworks["pytorch"].alias is not None
  assert result.frameworks["pytorch"].alias.module == "torch"
  assert result.frameworks["pytorch"].alias.name == "th"


def test_validate_yaml_schema_empty() -> None:
  """Test validating an empty YAML string."""
  result = validate_yaml_schema("")
  assert isinstance(result, SemanticsFile)
  assert result.frameworks is None
  assert result.imports is None


def test_validate_yaml_schema_invalid_yaml() -> None:
  """Test validating malformed YAML."""
  bad_yaml = """
    __frameworks__:
      - invalid
     indentation
    """
  with pytest.raises(ValueError, match="Invalid YAML content"):
    validate_yaml_schema(bad_yaml)


def test_validate_yaml_schema_invalid_schema() -> None:
  """Test validating YAML that fails schema rules."""
  bad_schema_yaml = """
    __frameworks__:
      pytorch:
        alias:
          module: "torch"
          # missing name
    """
  with pytest.raises(ValueError, match="Schema validation failed"):
    validate_yaml_schema(bad_schema_yaml)


def test_plugin_traits_default() -> None:
  """Test PluginTraits default instantiation."""
  traits = PluginTraits()
  assert traits.has_numpy_compatible_arrays is False
  assert traits.enforce_purity_analysis is False


def test_structural_traits_default() -> None:
  """Test StructuralTraits default instantiation."""
  traits = StructuralTraits()
  assert traits.requires_super_init is False
  assert traits.auto_strip_magic_args is False


def test_framework_traits_default() -> None:
  """Test FrameworkTraits default instantiation."""
  traits = FrameworkTraits()
  assert traits.extends is None
  assert isinstance(traits.traits, StructuralTraits)
  assert isinstance(traits.plugin_traits, PluginTraits)


def test_variant_mapping_model_rewrite_and_mixed_mode_rejection() -> None:
  """Test ``VariantMappingModel.rewrite`` and ``SemanticsFile`` load-time mixed-mode rejection."""
  vm_direct = VariantMappingModel(
    api="jnp.sum",
    args={"x": "a"},
    arg_values={"axis": {"0": "0"}},
    kwargs_map={"keepdim": "keepdims"},
    inject_args={"dtype": "float32"},
    pack_as="List",
    layout_map={"x": "NCHW->NHWC"},
    imports=["import jax.numpy as jnp", {"module": "jax", "alias": "jx"}],
    rule=[{"if_arg": "axis", "is_val": 0, "use_api": "jnp.sum"}],
  )
  assert isinstance(vm_direct.rewrite, DirectCallRewrite)

  vm_infix = VariantMappingModel(transformation_type="infix", operator="+")
  assert isinstance(vm_infix.rewrite, InfixOpRewrite)

  vm_unsup = VariantMappingModel()
  assert isinstance(vm_unsup.rewrite, UnsupportedRewrite)

  with pytest.raises(ValidationError, match="'operator' must be set"):
    VariantMappingModel(transformation_type="infix")

  sf_ok = SemanticsFile.model_validate(
    {
      "__frameworks__": {},
      "NonDictExtra": "meta",
      "NoVariantsOp": {"description": "pending"},
      "NonDictVariantsOp": {"variants": ["unexpected"]},
      "ValidOp": {
        "variants": {
          "torch": {"api": "torch.abs"},
          "jax": None,
        }
      },
    }
  )
  assert isinstance(sf_ok, SemanticsFile)

  with pytest.raises(ValidationError, match="macro_template"):
    SemanticsFile.model_validate(
      {
        "BrokenOp": {
          "variants": {
            "jax": {
              "macro_template": "{x}",
              "replace_with_graph": [{"id": "n0"}],
            }
          }
        }
      }
    )
