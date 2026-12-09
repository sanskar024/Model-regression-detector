"""
Generates a standalone HTML diff report: scorecard, side-by-side regression table, trend chart.
No JS framework needed - this has to be viewable by opening a file, or attached in Slack/CI.
"""
from __future__ import annotations

import base64
from html import escape
import io
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.eval_engine import DiffReport

_STATUS_COLORS = {"pass": "#63d3a5", "warning": "#e8bc69", "critical": "#ff8e98"}


def _trend_chart_base64(recent_runs: list[dict]) -> str:
    """recent_runs: list of dicts with 'timestamp' and 'pass_rate', oldest -> newest."""
    if len(recent_runs) < 2:
        return ""

    fig, ax = plt.subplots(figsize=(8, 2.5))
    x = list(range(len(recent_runs)))
    y = [r["pass_rate"] for r in recent_runs]
    fig.patch.set_facecolor("#101820")
    ax.set_facecolor("#1d2a36")
    ax.tick_params(colors="#afbdc9")
    ax.yaxis.label.set_color("#afbdc9")
    ax.xaxis.label.set_color("#afbdc9")
    ax.plot(x, y, marker="o", color="#69d6bd", linewidth=2)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Pass rate %")
    ax.set_xticks(x)
    ax.set_xticklabels([r.get("prompt_version", "") for r in recent_runs], rotation=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _regression_rows(regressions: list[dict], empty_message: str = "No regressions") -> str:
    if not regressions:
        return f"<tr><td colspan='5' style='text-align:center;color:#afbdc9;'>{empty_message}</td></tr>"
    rows = []
    for r in regressions:
        rows.append(f"""
        <tr>
          <td><code>{escape(str(r['case_id']))}</code></td>
          <td>{escape(r['input'][:80])}{'…' if len(r['input']) > 80 else ''}</td>
          <td>{escape(str(r['expected_category']))}</td>
          <td style="color:#63d3a5;">{escape(str(r['previous_category']))}</td>
          <td style="color:#ff8e98;">{escape(str(r['current_category']))}</td>
        </tr>""")
    return "".join(rows)


def generate_html_report(
    run_summary: dict,
    diff: DiffReport,
    recent_runs: list[dict],
    output_path: str | pathlib.Path,
) -> pathlib.Path:
    status = diff.status
    color = _STATUS_COLORS[status]
    chart_b64 = _trend_chart_base64(recent_runs)
    chart_html = f'<img src="data:image/png;base64,{chart_b64}" style="max-width:100%;"/>' if chart_b64 else "<p style='color:#afbdc9;'>Not enough runs yet for a trend chart.</p>"

    delta_str = "n/a (first run)" if diff.is_first_run else f"{diff.pass_rate_delta:+.2f} pts"

    per_cat_rows = "".join(
        f"<tr><td>{cat}</td><td style='color:{'#63d3a5' if delta >= 0 else '#ff8e98'};'>{delta:+.2f} pts</td></tr>"
        for cat, delta in sorted(diff.per_category_delta.items())
    ) or "<tr><td colspan='2'>n/a</td></tr>"

    estimate = run_summary.get("estimated_cost_usd")
    cost = f"${estimate:,.6f}" if estimate is not None else "Unavailable"
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Eval Report — {escape(str(run_summary['prompt_version']))}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; max-width: 960px; margin: 40px auto; color: #e7eff5; background: #101820; padding: 0 16px; }}
  h1 {{ font-size: 22px; }}
  .badge {{ display:inline-block; padding: 4px 12px; border-radius: 999px; color: #101820; font-weight: 600; font-size: 13px; background: {color}; }}
  .grid {{ display:grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 20px 0; }}
  .card {{ border: 1px solid #354453; border-radius: 8px; padding: 14px; }}
  .card .label {{ color: #afbdc9; font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .card .value {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0 28px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #eaeef2; font-size: 13.5px; }}
  th {{ background: #1d2a36; font-size: 12px; text-transform: uppercase; color: #afbdc9; }}
  code {{ background: #1d2a36; padding: 1px 5px; border-radius: 4px; }}
  section {{ margin-top: 32px; }}
</style>
</head>
<body>
  <h1>Eval Diff Report <span class="badge">{status.upper()}</span></h1>
  <p style="color:#afbdc9;">
    Prompt <code>{escape(str(run_summary['prompt_version']))}</code> · Model <code>{escape(str(run_summary['model']))}</code> ·
    Dataset <code>{escape(str(run_summary['dataset_version']))}</code> · {escape(str(run_summary['timestamp']))}
  </p>

  <div class="grid">
    <div class="card"><div class="label">Pass rate</div><div class="value">{run_summary['pass_rate']}%</div></div>
    <div class="card"><div class="label">Δ vs previous</div><div class="value" style="color:{'#63d3a5' if (diff.is_first_run or diff.pass_rate_delta >= 0) else '#ff8e98'};">{delta_str}</div></div>
    <div class="card"><div class="label">Avg judge score</div><div class="value">{run_summary['avg_judge_score'] or 'n/a'} / 5</div></div>
    <div class="card"><div class="label">Estimated token cost</div><div class="value">{cost}</div></div>
    <div class="card"><div class="label">Avg latency</div><div class="value">{run_summary['avg_latency_ms']:.0f} ms</div></div>
  </div>

  <section>
    <h2>Trend (last {len(recent_runs)} runs)</h2>
    {chart_html}
  </section>

  <section>
    <h2>Per-category accuracy Δ</h2>
    <table>
      <tr><th>Category</th><th>Delta</th></tr>
      {per_cat_rows}
    </table>
  </section>

  <section>
    <h2>Regressions ({len(diff.regressions)}) — passed before, failing now</h2>
    <table>
      <tr><th>Case</th><th>Input</th><th>Expected</th><th>Was</th><th>Now</th></tr>
      {_regression_rows(diff.regressions)}
    </table>
  </section>

  <section>
    <h2>Improvements ({len(diff.improvements)}) — failed before, passing now</h2>
    <table>
      <tr><th>Case</th><th>Input</th><th>Expected</th><th>Was</th><th>Now</th></tr>
      {_regression_rows(diff.improvements, "No improvements")}
    </table>
  </section>
</body>
</html>"""

    output_path = pathlib.Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path
