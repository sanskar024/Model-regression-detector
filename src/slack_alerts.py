"""
Slack alerting via incoming webhooks - what real teams actually use, no bot/OAuth setup needed.
"""
from __future__ import annotations

import os

import requests

from src.eval_engine import DiffReport

_STATUS_EMOJI = {"pass": "✅", "warning": "⚠️", "critical": "🚨"}


def build_slack_payload(run_summary: dict, diff: DiffReport, report_url: str | None, drift: dict | None = None) -> dict:
    emoji = _STATUS_EMOJI.get(diff.status, "ℹ️")
    delta_str = "first run, no baseline" if diff.is_first_run else f"{diff.pass_rate_delta:+.2f} pts vs previous run"

    headline = (
        f"{emoji} *Eval {diff.status.upper()}* — prompt `{run_summary['prompt_version']}` "
        f"scored *{run_summary['pass_rate']}%* ({delta_str})"
    )

    blocks = [
        {"type": "section", "text": {"type": "mrkdwn", "text": headline}},
        {
            "type": "section",
            "fields": [
                {"type": "mrkdwn", "text": f"*Regressions:*\n{len(diff.regressions)}"},
                {"type": "mrkdwn", "text": f"*Improvements:*\n{len(diff.improvements)}"},
                {"type": "mrkdwn", "text": f"*Avg judge score:*\n{run_summary.get('avg_judge_score', 'n/a')} / 5"},
                {"type": "mrkdwn", "text": f"*Avg latency:*\n{run_summary.get('avg_latency_ms', 0):.0f} ms"},
            ],
        },
    ]

    if diff.regressions:
        top = diff.regressions[:3]
        lines = "\n".join(f"• `{r['case_id']}`: {r['previous_category']} → {r['current_category']}" for r in top)
        more = f"\n… and {len(diff.regressions) - 3} more" if len(diff.regressions) > 3 else ""
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": f"*Top regressions:*\n{lines}{more}"}})

    if drift and drift.get("triggered"):
        blocks.append({
            "type": "section",
            "text": {"type": "mrkdwn", "text": f"🐌 *Slow drift detected*: {drift['reason']} (avg {drift['previous_avg']}% → {drift['current_avg']}%)"},
        })

    if report_url:
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": f"<{report_url}|View full diff report>"}})

    return {"blocks": blocks}


def send_slack_alert(run_summary: dict, diff: DiffReport, report_url: str | None = None, drift: dict | None = None) -> bool:
    """Returns True if the alert was sent (or skipped because pass and no drift), False on failure."""
    webhook_url = os.environ.get("SLACK_WEBHOOK_URL")
    if not webhook_url:
        print("[slack_alerts] SLACK_WEBHOOK_URL not set - skipping Slack notification.")
        return False

    payload = build_slack_payload(run_summary, diff, report_url, drift)
    try:
        resp = requests.post(webhook_url, json=payload, timeout=10)
        resp.raise_for_status()
        return True
    except requests.RequestException as exc:
        print(f"[slack_alerts] Failed to send Slack alert: {exc}")
        return False
