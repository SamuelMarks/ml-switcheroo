"""Test suite for code extractor dedent."""

from unittest.mock import patch

from ml_switcheroo.utils.code_extractor import CodeExtractor


def test_code_extractor_dedent() -> None:
  """Verify `CodeExtractor.extract_class` handles code extractor dedent as expected."""

  class _Foo:
    """Stub class target for `CodeExtractor.extract_class` dedentation test."""

  with patch("inspect.getsource", return_value="    class Foo:\n        pass\n"):
    res: str = CodeExtractor.extract_class(_Foo)
    assert res == "class Foo:\n    pass\n"
