"""
Thin wrapper around the Gemini API.

Swapped in place of OpenAI: same role in the pipeline (call an LLM, get text back,
report token usage), different provider underneath. If you ever want to swap providers
again, this is the only file that need to change.
"""
from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass

import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential

_CONFIGURED = False


def _ensure_configured() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key, "
            "or export GEMINI_API_KEY in your shell. Never hardcode the key in source."
        )
    genai.configure(api_key=api_key)
    _CONFIGURED = True


@dataclass
class LLMResponse:
    text: str
    latency_ms: float
    input_tokens: int | None
    output_tokens: int | None


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=20))
def _call_gemini_sync(model_name: str, system_prompt: str, user_content: str) -> LLMResponse:
    _ensure_configured()
    model = genai.GenerativeModel(model_name=model_name, system_instruction=system_prompt)

    start = time.perf_counter()
    response = model.generate_content(
        user_content,
        generation_config=genai.types.GenerationConfig(
            temperature=0.0,  # deterministic for eval reproducibility
            max_output_tokens=512,
        ),
    )
    latency_ms = (time.perf_counter() - start) * 1000

    text = response.text if hasattr(response, "text") else str(response)

    input_tokens = None
    output_tokens = None
    usage = getattr(response, "usage_metadata", None)
    if usage is not None:
        input_tokens = getattr(usage, "prompt_token_count", None)
        output_tokens = getattr(usage, "candidates_token_count", None)
        total = getattr(usage, "total_token_count", None)
        if total is not None and input_tokens is not None and total >= input_tokens:
            output_tokens = total - input_tokens

    return LLMResponse(text=text, latency_ms=latency_ms, input_tokens=input_tokens, output_tokens=output_tokens)


async def call_gemini(model_name: str, system_prompt: str, user_content: str) -> LLMResponse:
    """Async wrapper (Gemini's Python SDK is sync) so the eval runner can batch requests."""
    return await asyncio.to_thread(_call_gemini_sync, model_name, system_prompt, user_content)


async def call_gemini_batch(
    model_name: str,
    system_prompt: str,
    user_contents: list[str],
    max_concurrency: int = 5,
) -> list[LLMResponse | Exception]:
    """Run many prompts concurrently with a semaphore, to keep costs/rate limits sane."""
    semaphore = asyncio.Semaphore(max_concurrency)

    async def _bounded_call(content: str) -> LLMResponse | Exception:
        async with semaphore:
            try:
                return await call_gemini(model_name, system_prompt, content)
            except Exception as exc:  # noqa: BLE001 - we want to keep going and record the failure per-case
                return exc

    return await asyncio.gather(*[_bounded_call(c) for c in user_contents])
