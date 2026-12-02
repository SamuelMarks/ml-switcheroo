"""Test suite for the Result-typed Verified Pipeline module."""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest
from ml_switcheroo_ir import Err, Ok

from ml_switcheroo.ingestion import verified_pipeline
from ml_switcheroo.ingestion.verified_pipeline import (
  VerifiedIngestionError,
  VerifiedIngestionSummary,
  VerifiedPipeline,
)


def test_verified_pipeline_basic_ok() -> None:
  """Verify `VerifiedPipeline.run` returns `Ok(VerifiedIngestionSummary)` on valid Python code."""
  res = VerifiedPipeline.run(
    """x = 1
y = 2
"""
  )
  assert isinstance(res, Ok)
  assert isinstance(res.value, VerifiedIngestionSummary)
  assert res.value.ast_nodes == 2
  assert res.value.structural_normalized is True


def test_verified_pipeline_griffe_available(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify Griffe module inspection populates `griffe_analysis=True` without notes.

  Args:
      monkeypatch: Pytest monkeypatch fixture.
  """

  class MockGriffe:
    """Mock Griffe module implementing `_GriffeModuleProtocol`."""

    @staticmethod
    def parse_module(code: str) -> dict[str, str]:
      """Return parsed dictionary for `code`.

      Args:
          code: Python source string.

      Returns:
          Parsed dictionary.
      """
      return {"parsed": code}

  monkeypatch.setitem(sys.modules, "griffe", MockGriffe())

  res = verified_pipeline.run_verified_pipeline("def foo(): pass")
  assert isinstance(res, Ok)
  assert res.value.ast_nodes == 1
  assert res.value.griffe_analysis is True
  assert res.value.griffe_note is None


def test_verified_pipeline_ast_syntax_error() -> None:
  """Verify `SyntaxError` in `ast.parse` returns `Err(VerifiedIngestionError)`."""

  def _impl(mock_ast_parse: MagicMock) -> None:
    """Verify `SyntaxError` in `ast.parse` returns `Err(VerifiedIngestionError)`.

    Args:
        mock_ast_parse: Mocked `ast.parse` function.
    """
    mock_ast_parse.side_effect = SyntaxError("test syntax error")
    res = verified_pipeline.run_verified_pipeline("invalid code")
    assert isinstance(res, Err)
    assert res.error == VerifiedIngestionError(kind="syntax_error", message="test syntax error")

  (patch("ml_switcheroo.ingestion.verified_pipeline.ast.parse"))(_impl)()


def test_verified_pipeline_griffe_error(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify Griffe runtime errors degrade gracefully into `griffe_note`.

  Args:
      monkeypatch: Pytest monkeypatch fixture.
  """

  class MockGriffe:
    """Mock Griffe module raising `ValueError`."""

    @staticmethod
    def parse_module(code: str) -> dict[str, str]:
      """Raise `ValueError` on `code`.

      Args:
          code: Python source string.

      Returns:
          Never returns; declared as ``dict[str, str]`` for protocol conformance.

      Raises:
          ValueError: Always raised for test verification.
      """
      raise ValueError(f"mock error on {len(code)}")

  monkeypatch.setitem(sys.modules, "griffe", MockGriffe())

  res = verified_pipeline.run_verified_pipeline("def foo(): pass")
  assert isinstance(res, Ok)
  assert res.value.griffe_analysis is False
  assert res.value.griffe_note is not None
  assert "Griffe parsing error:" in res.value.griffe_note


def test_verified_pipeline_griffe_not_available(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify missing `griffe` package records explanatory `griffe_note`.

  Args:
      monkeypatch: Pytest monkeypatch fixture.
  """
  monkeypatch.setitem(sys.modules, "griffe", None)

  res = verified_pipeline.run_verified_pipeline("def foo(): pass")
  assert isinstance(res, Ok)
  assert res.value.griffe_analysis is False
  assert res.value.griffe_note is not None
  assert "Griffe not available" in res.value.griffe_note


def test_verified_pipeline_cdd_missing_returns_err(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify missing `cdd` package returns `Err(VerifiedIngestionError)`.

  Args:
      monkeypatch: Pytest monkeypatch fixture.
  """
  monkeypatch.setitem(sys.modules, "cdd", None)
  res = verified_pipeline.run_verified_pipeline("def foo(): pass")
  assert isinstance(res, Err)
  assert res.error == VerifiedIngestionError(kind="missing_dependency", message="cdd-python not installed")
