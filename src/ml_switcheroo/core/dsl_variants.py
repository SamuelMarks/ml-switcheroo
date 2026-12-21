"""Closed Algebraic Data Types for ODL Framework Variant Rewrites.

Re-exports the canonical Tier-0 closed ``VariantRewrite`` sum type, its seven
frozen variant dataclasses, ``RawVariantFields``, ``parse_variant_rewrite``, and
``fold_variant_rewrite_to_fields`` directly from ``ml_switcheroo_types.odl_schema``.
"""

from __future__ import annotations

from ml_switcheroo_types.odl_schema import ContainerType as ContainerType
from ml_switcheroo_types.odl_schema import DirectCallRewrite as DirectCallRewrite
from ml_switcheroo_types.odl_schema import ImportReq as ImportReq
from ml_switcheroo_types.odl_schema import InfixOpRewrite as InfixOpRewrite
from ml_switcheroo_types.odl_schema import InlineLambdaRewrite as InlineLambdaRewrite
from ml_switcheroo_types.odl_schema import MacroTemplateRewrite as MacroTemplateRewrite
from ml_switcheroo_types.odl_schema import PluginHookRewrite as PluginHookRewrite
from ml_switcheroo_types.odl_schema import RawVariantFields as RawVariantFields
from ml_switcheroo_types.odl_schema import Rule as Rule
from ml_switcheroo_types.odl_schema import SubgraphMacroRewrite as SubgraphMacroRewrite
from ml_switcheroo_types.odl_schema import UnsupportedRewrite as UnsupportedRewrite
from ml_switcheroo_types.odl_schema import VariantArgMap as VariantArgMap
from ml_switcheroo_types.odl_schema import VariantArgValuesMap as VariantArgValuesMap
from ml_switcheroo_types.odl_schema import VariantImportsTuple as VariantImportsTuple
from ml_switcheroo_types.odl_schema import VariantRewrite as VariantRewrite
from ml_switcheroo_types.odl_schema import fold_variant_rewrite_to_fields as fold_variant_rewrite_to_fields
from ml_switcheroo_types.odl_schema import parse_variant_rewrite as parse_variant_rewrite

__all__ = [
  "ContainerType",
  "DirectCallRewrite",
  "ImportReq",
  "InfixOpRewrite",
  "InlineLambdaRewrite",
  "MacroTemplateRewrite",
  "PluginHookRewrite",
  "RawVariantFields",
  "Rule",
  "SubgraphMacroRewrite",
  "UnsupportedRewrite",
  "VariantArgMap",
  "VariantArgValuesMap",
  "VariantImportsTuple",
  "VariantRewrite",
  "fold_variant_rewrite_to_fields",
  "parse_variant_rewrite",
]
