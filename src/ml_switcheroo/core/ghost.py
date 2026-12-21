"""Ghost Core: Introspection Abstraction Layer.

Provides live-to-snapshot Python introspection (``GhostInspector``) producing
unified Tier-0 ``ml_switcheroo_types.GhostRef`` and ``GhostParam`` records (which
natively normalize legacy ``api`` and ``return_annotation`` fields) so the transpiler
operates in Ghost Mode (WASM/CI) without requiring heavy ML frameworks at runtime.
"""

from __future__ import annotations

import inspect
import types
import typing

from ml_switcheroo_types import GhostParam as GhostParam
from ml_switcheroo_types import GhostRef as GhostRef
from ml_switcheroo_types import ParameterKind as ParameterKind
from pydantic import JsonValue

from ml_switcheroo.enums import RuntimeTensorOrValue

_InspectP = typing.ParamSpec("_InspectP")
_InspectR = typing.TypeVar("_InspectR")

InspectableTarget: typing.TypeAlias = (
  type | types.FunctionType | types.MethodType | types.BuiltinFunctionType | types.ModuleType
)


@typing.runtime_checkable
class _NamedObjectProtocol(typing.Protocol):
  """Protocol for objects exposing ``__name__``.

  Attributes:
      __name__: Canonical callable or class name string.
  """

  __name__: str


class GhostInspector:
  """Facade converting live Python callables and classes into Tier-0 ``GhostRef`` models."""

  @staticmethod
  def inspect(
    obj: InspectableTarget | typing.Callable[_InspectP, _InspectR] | JsonValue,
    api_path: str,
  ) -> GhostRef:
    """Create a ``GhostRef`` from a live Python object.

    Gracefully handles C-Extensions and builtins that resist introspection.

    Args:
        obj: The live class or function to inspect.
        api_path: The canonical string path (e.g. ``'torch.nn.ReLU'``).

    Returns:
        Populated Tier-0 ``GhostRef`` instance.
    """
    name = obj.__name__ if isinstance(obj, _NamedObjectProtocol) else api_path.split(".")[-1]
    kind: typing.Literal["class", "function"] = "class" if inspect.isclass(obj) else "function"
    doc = inspect.getdoc(obj)
    params: list[GhostParam] = []
    has_varargs = False

    try:
      if not callable(obj):
        raise TypeError("Target object is not callable")
      sig = inspect.signature(obj)

      for param in sig.parameters.values():
        if param.name == "self":
          continue

        if param.kind == inspect.Parameter.VAR_POSITIONAL:
          has_varargs = True

        default_val: str | None = None
        if param.default is not inspect.Parameter.empty:
          val = param.default
          if callable(val) or " at 0x" in repr(val):
            default_val = None
          else:
            try:
              default_val = str(val)
              if " at 0x" in default_val:
                default_val = None
            except (ValueError, TypeError, RuntimeError):
              default_val = "<unrepresentable>"

        anno_val = (
          (
            str(param.annotation)
            if typing.get_origin(param.annotation) is not None
            else (param.annotation.__name__ if isinstance(param.annotation, type) else str(param.annotation))
          )
          if param.annotation is not inspect.Parameter.empty
          else None
        )

        params.append(
          GhostParam(
            name=param.name,
            kind=ParameterKind(str(param.kind)),
            default=default_val,
            annotation=anno_val,
          )
        )

    except (ValueError, TypeError, AssertionError):
      if kind == "function":
        has_varargs = True
        params.append(GhostParam(name="args", kind=ParameterKind.VAR_POSITIONAL))
        params.append(GhostParam(name="kwargs", kind=ParameterKind.VAR_KEYWORD))

    return GhostRef(name=name, api_path=api_path, kind=kind, params=params, docstring=doc, has_varargs=has_varargs)

  @staticmethod
  def hydrate(data: typing.Mapping[str, RuntimeTensorOrValue] | GhostRef) -> GhostRef:
    """Create a ``GhostRef`` from a dictionary or existing ``GhostRef``.

    Args:
        data: Snapshot dictionary or ``GhostRef`` instance.

    Returns:
        Hydrated ``GhostRef`` instance.
    """
    if isinstance(data, GhostRef):
      return data
    payload = dict(data)
    payload.setdefault("kind", "function")
    return GhostRef.model_validate(payload)


__all__ = [
  "GhostInspector",
  "GhostParam",
  "GhostRef",
  "InspectableTarget",
  "ParameterKind",
]
