"""
Typed contract between versioned prompt files and the eval pipeline.

A PromptConfig is the "code under test" - everything the eval engine needs to know
to reproduce a classification run: which prompt text, which few-shot examples, which model.
"""
from __future__ import annotations

import os
import pathlib
from datetime import datetime
from typing import Literal

import yaml
from pydantic import BaseModel, Field

Category = Literal["billing", "technical", "account", "general"]


class FewShotExample(BaseModel):
    input: str
    output: str


class PromptConfig(BaseModel):
    version: str
    created_at: datetime
    description: str
    model: str
    system_prompt: str
    few_shot_examples: list[FewShotExample] = Field(default_factory=list)

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "PromptConfig":
        path = pathlib.Path(path)
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if os.getenv("GEMINI_MODEL"):
            raw["model"] = os.environ["GEMINI_MODEL"]
        return cls(**raw)

    @classmethod
    def load_version(cls, version: str, prompts_dir: str | pathlib.Path = "prompts") -> "PromptConfig":
        """Load a prompt config by version string, e.g. 'v1' -> prompts/email_classifier_v1.yaml"""
        prompts_dir = pathlib.Path(prompts_dir)
        candidate = prompts_dir / f"email_classifier_{version}.yaml"
        if not candidate.exists():
            matches = list(prompts_dir.glob(f"*{version}*.yaml"))
            if not matches:
                raise FileNotFoundError(f"No prompt file found for version '{version}' in {prompts_dir}")
            candidate = matches[0]
        return cls.load(candidate)


class ClassificationResult(BaseModel):
    """Structured output contract the classifier must produce."""
    category: Category
    summary: str


class TestCaseResult(BaseModel):
    """One golden-dataset case run through the classifier, with everything needed to score it."""
    case_id: str
    input: str
    expected_category: Category
    expected_summary: str
    difficulty: str
    actual_category: Category | None
    actual_summary: str | None
    latency_ms: float
    input_tokens: int | None
    output_tokens: int | None
    judge_input_tokens: int | None = None
    judge_output_tokens: int | None = None
    category_match: bool
    judge_score: int | None = None  # 1-5 LLM-as-judge relevance score for the summary
    error: str | None = None
