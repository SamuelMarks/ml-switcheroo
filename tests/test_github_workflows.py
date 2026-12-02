"""Tests verifying GitHub Actions release and CI workflow configurations."""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, JsonValue

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"


class _PushTrigger(BaseModel):
  """Parsed ``on.push`` workflow trigger configuration.

  Attributes:
      tags: Tag glob patterns triggering the workflow.
      branches: Branch names triggering the workflow.
  """

  model_config = ConfigDict(extra="ignore")

  tags: list[str] = Field(default_factory=list)
  branches: list[str] = Field(default_factory=list)


class _WorkflowTriggers(BaseModel):
  """Parsed ``on`` workflow trigger configuration.

  Attributes:
      push: Optional push trigger block.
  """

  model_config = ConfigDict(extra="ignore")

  push: _PushTrigger | None = None


class _WorkflowStep(BaseModel):
  """Parsed GitHub Actions workflow step.

  Attributes:
      name: Step display name.
      uses: Action reference string when invoking an action.
      run: Shell command string when running a script step.
      step_with: Input mapping supplied via the YAML ``with`` block.
  """

  model_config = ConfigDict(extra="ignore", populate_by_name=True)

  name: str = ""
  uses: str = ""
  run: str = ""
  step_with: dict[str, JsonValue] = Field(default_factory=dict, alias="with")


class _WorkflowJob(BaseModel):
  """Parsed GitHub Actions workflow job.

  Attributes:
      steps: Ordered sequence of steps in the job.
  """

  model_config = ConfigDict(extra="ignore")

  steps: list[_WorkflowStep] = Field(default_factory=list)


class _WorkflowFile(BaseModel):
  """Parsed top-level GitHub Actions workflow document.

  Attributes:
      triggers: Trigger definitions parsed from the YAML ``on`` key.
      jobs: Mapping from job identifier to job configuration.
  """

  model_config = ConfigDict(extra="ignore", populate_by_name=True)

  triggers: _WorkflowTriggers = Field(alias="on")
  jobs: dict[str, _WorkflowJob]


def _load_workflow(filename: str) -> _WorkflowFile:
  """Load and validate a GitHub Actions workflow YAML file.

  Args:
      filename: Workflow filename inside ``.github/workflows``.

  Returns:
      Validated ``_WorkflowFile`` model instance.
  """
  raw = yaml.safe_load((WORKFLOWS_DIR / filename).read_text(encoding="utf-8"))
  assert isinstance(raw, dict)
  # PyYAML 1.1 parses bare key `on` as boolean True; normalize before validation.
  normalized = {("on" if k is True else str(k)): v for k, v in raw.items()}
  return _WorkflowFile.model_validate(normalized)


def test_release_workflow_uses_native_latest_and_uploads_wheel_and_docs() -> None:
  """Verify release.yml avoids literal latest tag, uploads wheel artifact, and releases wheel + docs zip."""
  workflow = _load_workflow("release.yml")

  assert workflow.triggers.push is not None
  assert "v*.*.*" in workflow.triggers.push.tags
  assert "latest" not in workflow.triggers.push.tags

  steps = workflow.jobs["build-and-release"].steps
  run_scripts = [step.run for step in steps if step.run]
  assert any("uv" in script and "build" in script for script in run_scripts)
  assert any("make docs_all" in script for script in run_scripts)
  assert any("ml-switcheroo-docs" in script and "docs/_build/html" in script for script in run_scripts)

  artifact_steps = [step for step in steps if step.uses.startswith("actions/upload-artifact@")]
  assert len(artifact_steps) == 1
  assert artifact_steps[0].step_with["path"] == "dist/*.whl"
  assert artifact_steps[0].step_with["archive"] is False

  release_steps = [step for step in steps if step.uses.startswith("softprops/action-gh-release@")]
  assert len(release_steps) == 1
  release_with = release_steps[0].step_with
  assert "tag_name" not in release_with
  assert release_with["make_latest"] is True
  files_spec = str(release_with["files"])
  assert "dist/*.whl" in files_spec
  assert "dist/ml-switcheroo-docs.zip" in files_spec


def test_ci_workflow_uploads_wheel_artifact() -> None:
  """Verify test_and_release.yml builds the wheel and uploads it as a GitHub Actions artifact."""
  workflow = _load_workflow("test_and_release.yml")
  steps = workflow.jobs["test"].steps

  build_steps = [step for step in steps if "uv build --wheel" in step.run]
  assert len(build_steps) == 1

  artifact_steps = [step for step in steps if step.uses.startswith("actions/upload-artifact@")]
  assert len(artifact_steps) == 1
  assert artifact_steps[0].step_with["path"] == "dist/*.whl"
  assert artifact_steps[0].step_with["archive"] is False
