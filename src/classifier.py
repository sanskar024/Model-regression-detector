"""
The LLM-powered feature under test: a customer support email classifier.

This is deliberately simple - a single function wrapping a configurable prompt - because
the point of this project isn't the feature, it's the eval/regression-detection system
built around it.
"""
from __future__ import annotations

import json
import re

from src.llm_client import call_gemini, LLMResponse
from src.prompt_config import ClassificationResult, PromptConfig

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _build_user_content(prompt_config: PromptConfig, email_text: str) -> str:
    """Fold few-shot examples into the user turn since Gemini's system_instruction
    is best kept to instructions only."""
    parts = []
    for ex in prompt_config.few_shot_examples:
        parts.append(f"Email: {ex.input}\nOutput: {ex.output}")
    parts.append(f"Email: {email_text}\nOutput:")
    return "\n\n".join(parts)


def _parse_classification(raw_text: str) -> ClassificationResult:
    """Extract the JSON object even if the model wraps it in prose or code fences."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(json)?|```$", "", cleaned, flags=re.MULTILINE).strip()
    match = _JSON_BLOCK_RE.search(cleaned)
    if not match:
        raise ValueError(f"No JSON object found in model output: {raw_text[:200]!r}")
    payload = json.loads(match.group(0))
    return ClassificationResult(**payload)


async def classify_email(prompt_config: PromptConfig, email_text: str) -> tuple[ClassificationResult, LLMResponse]:
    """Run one email through the classifier. Returns the parsed result plus raw LLM metadata
    (latency, token counts) needed for scoring."""
    user_content = _build_user_content(prompt_config, email_text)
    llm_response = await call_gemini(prompt_config.model, prompt_config.system_prompt, user_content)
    result = _parse_classification(llm_response.text)
    return result, llm_response
