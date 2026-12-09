"""
The eval engine: runs the golden dataset through a PromptConfig, scores every dimension,
diffs against the previous run, and flags regressions using configurable thresholds.

This is the piece that turns "we ran some prompts" into "we have CI/CD for model behavior."
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import pathlib
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from src.classifier import classify_email
from src.llm_client import LLMResponse, call_gemini
from src.prompt_config import PromptConfig, TestCaseResult

WARNING_THRESHOLD = float(os.environ.get("WARNING_THRESHOLD", 3.0))
CRITICAL_THRESHOLD = float(os.environ.get("CRITICAL_THRESHOLD", 8.0))
DRIFT_WINDOW = int(os.environ.get("DRIFT_WINDOW", 7))
DRIFT_THRESHOLD = float(os.environ.get("DRIFT_THRESHOLD", 5.0))

JUDGE_MODEL = os.environ.get("GEMINI_JUDGE_MODEL", "gemini-2.5-flash")

_JUDGE_PROMPT = """You are grading the quality of an AI-generated one-sentence email summary.
Score the CANDIDATE summary against the REFERENCE summary on a 1-5 scale for how well it
captures the same core issue, even if wording differs:

5 = captures the same core issue and key details
4 = captures the core issue, missing a minor detail
3 = partially correct, misses something important
2 = mostly off-topic or missing the core issue
1 = wrong or nonsensical

Respond with ONLY a single digit 1-5, nothing else.

REFERENCE: {reference}
CANDIDATE: {candidate}
"""


def load_golden_dataset(path: str | pathlib.Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


async def _judge_summary(reference: str, candidate: str) -> tuple[int | None, LLMResponse | None]:
    """LLM-as-judge relevance scoring. Falls back to None if judging fails - we don't
    want a flaky judge call to sink the whole eval run."""
    try:
        prompt = _JUDGE_PROMPT.format(reference=reference, candidate=candidate)
        response = await call_gemini(JUDGE_MODEL, "You are a strict, consistent grader.", prompt)
        digit = response.text.strip()
        return (int(digit) if digit in {"1", "2", "3", "4", "5"} else None), response
    except Exception:
        return None, None


async def _run_single_case(prompt_config: PromptConfig, case: dict, max_concurrency_sem: asyncio.Semaphore) -> TestCaseResult:
    async with max_concurrency_sem:
        start = time.perf_counter()
        try:
            result, llm_response = await classify_email(prompt_config, case["input"])
            latency_ms = llm_response.latency_ms
            judge_score, judge_response = await _judge_summary(case["expected_summary"], result.summary)

            return TestCaseResult(
                case_id=case["id"],
                input=case["input"],
                expected_category=case["expected_category"],
                expected_summary=case["expected_summary"],
                difficulty=case["expected_difficulty"],
                actual_category=result.category,
                actual_summary=result.summary,
                latency_ms=latency_ms,
                input_tokens=llm_response.input_tokens,
                output_tokens=llm_response.output_tokens,
                category_match=(result.category == case["expected_category"]),
                judge_score=judge_score,
                judge_input_tokens=judge_response.input_tokens if judge_response else None,
                judge_output_tokens=judge_response.output_tokens if judge_response else None,
                error=None,
            )
        except Exception as exc:  # noqa: BLE001 - a failing case should be recorded, not crash the run
            latency_ms = (time.perf_counter() - start) * 1000
            return TestCaseResult(
                case_id=case["id"],
                input=case["input"],
                expected_category=case["expected_category"],
                expected_summary=case["expected_summary"],
                difficulty=case["expected_difficulty"],
                actual_category=None,
                actual_summary=None,
                latency_ms=latency_ms,
                input_tokens=None,
                output_tokens=None,
                category_match=False,
                judge_score=None,
                error=str(exc),
            )


async def run_eval(
    prompt_config: PromptConfig,
    dataset: dict,
    max_concurrency: int = 5,
) -> list[TestCaseResult]:
    """Run every case in the golden dataset through the classifier, concurrently but bounded."""
    sem = asyncio.Semaphore(max_concurrency)
    tasks = [_run_single_case(prompt_config, case, sem) for case in dataset["cases"]]
    return await asyncio.gather(*tasks)


def summarize_run(prompt_config: PromptConfig, dataset: dict, results: list[TestCaseResult]) -> dict:
    total = len(results)
    passed = sum(1 for r in results if r.category_match)
    judge_scores = [r.judge_score for r in results if r.judge_score is not None]
    latencies = [r.latency_ms for r in results]
    input_tokens = sum(r.input_tokens or 0 for r in results)
    output_tokens = sum(r.output_tokens or 0 for r in results)

    judge_input = sum(r.judge_input_tokens or 0 for r in results)
    judge_output = sum(r.judge_output_tokens or 0 for r in results)
    counts = [input_tokens, output_tokens, judge_input, judge_output]
    names = ["CLASSIFIER_INPUT", "CLASSIFIER_OUTPUT", "JUDGE_INPUT", "JUDGE_OUTPUT"]
    rates = [os.getenv(f"{name}_USD_PER_MILLION") for name in names]
    complete = all(None not in (r.input_tokens, r.output_tokens, r.judge_input_tokens,
                                r.judge_output_tokens) for r in results)
    cost = None
    if complete and all(rates):
        prices = [float(rate) for rate in rates]
        if not all(math.isfinite(price) and price >= 0 for price in prices):
            raise ValueError("Token prices must be finite, nonnegative USD amounts")
        cost = sum(count * price for count, price in zip(counts, prices)) / 1_000_000

    return {
        "prompt_version": prompt_config.version,
        "dataset_version": dataset["dataset_version"],
        "model": prompt_config.model,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "pass_rate": round(100.0 * passed / total, 2) if total else 0.0,
        "avg_judge_score": round(sum(judge_scores) / len(judge_scores), 2) if judge_scores else None,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "estimated_cost_usd": cost,
        "total_input_tokens": input_tokens + judge_input,
        "total_output_tokens": output_tokens + judge_output,
        "total_cases": total,
        "passed_cases": passed,
    }


@dataclass
class DiffReport:
    pass_rate_delta: float
    previous_pass_rate: float | None
    current_pass_rate: float
    regressions: list[dict] = field(default_factory=list)   # pass -> fail
    improvements: list[dict] = field(default_factory=list)  # fail -> pass
    per_category_delta: dict[str, float] = field(default_factory=dict)
    status: str = "pass"  # pass | warning | critical
    is_first_run: bool = False


def compute_diff(
    current_results: list[TestCaseResult],
    current_summary: dict,
    previous_case_results: list[dict] | None,
    previous_summary: dict | None,
) -> DiffReport:
    """Compare this run's results to the previous run's, case by case."""
    if previous_case_results is None or previous_summary is None:
        return DiffReport(
            pass_rate_delta=0.0,
            previous_pass_rate=None,
            current_pass_rate=current_summary["pass_rate"],
            status="pass",
            is_first_run=True,
        )

    prev_by_case = {pc["case_id"]: pc for pc in previous_case_results}
    regressions, improvements = [], []

    for r in current_results:
        prev = prev_by_case.get(r.case_id)
        if prev is None:
            continue
        prev_match = bool(prev["category_match"])
        curr_match = r.category_match
        if prev_match and not curr_match:
            regressions.append({
                "case_id": r.case_id,
                "input": r.input,
                "expected_category": r.expected_category,
                "previous_category": prev["actual_category"],
                "current_category": r.actual_category,
                "previous_summary": prev["actual_summary"],
                "current_summary": r.actual_summary,
            })
        elif not prev_match and curr_match:
            improvements.append({
                "case_id": r.case_id,
                "input": r.input,
                "expected_category": r.expected_category,
                "previous_category": prev["actual_category"],
                "current_category": r.actual_category,
            })

    pass_rate_delta = round(current_summary["pass_rate"] - previous_summary["pass_rate"], 2)

    # per-category accuracy delta
    def _category_accuracy(results_like, key_map) -> dict[str, float]:
        buckets: dict[str, list[bool]] = {}
        for item in results_like:
            cat = key_map(item)
            match = item.category_match if hasattr(item, "category_match") else bool(item["category_match"])
            buckets.setdefault(cat, []).append(match)
        return {cat: round(100.0 * sum(v) / len(v), 2) for cat, v in buckets.items()}

    curr_by_cat = _category_accuracy(current_results, lambda r: r.expected_category)
    prev_by_cat = _category_accuracy(previous_case_results, lambda r: r["expected_category"])
    per_category_delta = {
        cat: round(curr_by_cat.get(cat, 0.0) - prev_by_cat.get(cat, 0.0), 2)
        for cat in set(curr_by_cat) | set(prev_by_cat)
    }

    drop = -pass_rate_delta
    if drop >= CRITICAL_THRESHOLD:
        status = "critical"
    elif drop >= WARNING_THRESHOLD:
        status = "warning"
    else:
        status = "pass"

    return DiffReport(
        pass_rate_delta=pass_rate_delta,
        previous_pass_rate=previous_summary["pass_rate"],
        current_pass_rate=current_summary["pass_rate"],
        regressions=regressions,
        improvements=improvements,
        per_category_delta=per_category_delta,
        status=status,
        is_first_run=False,
    )


def check_slow_drift(recent_pass_rates: list[float], window: int = DRIFT_WINDOW, threshold: float = DRIFT_THRESHOLD) -> dict:
    """
    Detect gradual degradation that no single run's diff would trigger.

    Compares the most recent `window`-run moving average to the moving average from the
    window immediately before it. recent_pass_rates should be ordered oldest -> newest.
    """
    if len(recent_pass_rates) < window * 2:
        return {"triggered": False, "reason": "not enough history yet", "current_avg": None, "previous_avg": None}

    current_window = recent_pass_rates[-window:]
    previous_window = recent_pass_rates[-window * 2:-window]

    current_avg = sum(current_window) / window
    previous_avg = sum(previous_window) / window
    drop = previous_avg - current_avg

    return {
        "triggered": drop >= threshold,
        "reason": f"{window}-run moving average dropped {drop:.2f} pts" if drop >= threshold else "within tolerance",
        "current_avg": round(current_avg, 2),
        "previous_avg": round(previous_avg, 2),
        "drop": round(drop, 2),
    }
