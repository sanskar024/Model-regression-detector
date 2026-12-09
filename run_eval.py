#!/usr/bin/env python
"""
CLI entrypoint: run the golden dataset through a prompt version, score it, diff it against
the previous run, generate an HTML report, and fire a Slack alert if thresholds are breached.

Usage:
    python run_eval.py --prompt-version v1
    python run_eval.py --prompt-version v2 --dataset golden_dataset/dataset_v1.json --no-slack
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

from dotenv import load_dotenv

load_dotenv()

from src.eval_engine import check_slow_drift, compute_diff, load_golden_dataset, run_eval, summarize_run
from src.prompt_config import PromptConfig
from src.report_generator import generate_html_report
from src.slack_alerts import send_slack_alert
from src.storage import get_case_results, get_connection, get_previous_run, get_recent_runs, save_run



def _case_result_to_dict(r) -> dict:
    return r.model_dump()


async def main() -> int:
    parser = argparse.ArgumentParser(description="Run the LLM eval / regression-detection pipeline.")
    parser.add_argument("--prompt-version", required=True, help="e.g. v1, v2")
    parser.add_argument("--dataset", default="golden_dataset/dataset_v1.json")
    parser.add_argument("--prompts-dir", default="prompts")
    parser.add_argument("--report-out", default=None, help="Defaults to reports/report_<version>_<timestamp>.html")
    parser.add_argument("--no-slack", action="store_true", help="Skip Slack notification even if webhook is configured")
    parser.add_argument("--max-concurrency", type=int, default=5)
    args = parser.parse_args()

    if args.max_concurrency < 1:
        parser.error("--max-concurrency must be positive")
    if not os.getenv("GEMINI_API_KEY"):
        parser.error("Set GEMINI_API_KEY before running an evaluation")

    prompt_config = PromptConfig.load_version(args.prompt_version, args.prompts_dir)
    dataset = load_golden_dataset(args.dataset)

    print(f"Running {len(dataset['cases'])} golden cases against prompt {prompt_config.version} ({prompt_config.model})...")
    results = await run_eval(prompt_config, dataset, max_concurrency=args.max_concurrency)
    if not results or all(result.error for result in results):
        raise RuntimeError("Evaluation produced no valid classifier results. Check model access and configuration.")
    run_summary = summarize_run(prompt_config, dataset, results)

    conn = get_connection()
    prev_run_row = get_previous_run(conn, before_run_id=10**9)  # latest run overall, before saving this one
    prev_case_rows = None
    prev_summary = None
    if prev_run_row is not None:
        prev_summary = dict(prev_run_row)
        prev_case_rows = [dict(r) for r in get_case_results(conn, prev_run_row["run_id"])]

    diff = compute_diff(results, run_summary, prev_case_rows, prev_summary)

    run_id = save_run(conn, run_summary, [_case_result_to_dict(r) for r in results])
    print(f"Saved run #{run_id}. Pass rate: {run_summary['pass_rate']}% ({run_summary['passed_cases']}/{run_summary['total_cases']})")

    cost = run_summary["estimated_cost_usd"]
    print(f"Estimated token cost: ${cost:.6f}" if cost is not None else "Estimated token cost unavailable")

    recent_runs = [dict(r) for r in reversed(get_recent_runs(conn, limit=20))]
    drift = check_slow_drift([r["pass_rate"] for r in recent_runs])

    report_path = args.report_out or f"reports/report_{prompt_config.version}_run{run_id}.html"
    generate_html_report(run_summary, diff, recent_runs, report_path)
    print(f"Report written to {report_path}")

    if diff.is_first_run:
        print("First run recorded - no baseline to diff against yet.")
    else:
        print(f"Δ pass rate vs previous: {diff.pass_rate_delta:+.2f} pts | status: {diff.status.upper()}")
        print(f"Regressions: {len(diff.regressions)} | Improvements: {len(diff.improvements)}")

    if drift["triggered"]:
        print(f"⚠️  Slow drift detected: {drift['reason']}")

    if not args.no_slack:
        sent = send_slack_alert(run_summary, diff, report_url=None, drift=drift)
        if sent:
            print("Slack alert sent.")

    # Exit non-zero on critical regressions so CI can block the merge.
    if diff.status == "critical":
        print("❌ Critical regression threshold exceeded.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
