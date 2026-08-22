"""
Generates a standalone HTML diff report: scorecard, side-by-side regression table, trend chart.
No JS framework needed - this has to be viewable by opening a file, or attached in Slack/CI.
"""
from __future__ import annotations

import base64
import io
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.eval_engine import DiffReport

_STATUS_COLORS = {"pass": "#1a7f37", "warning": "#9a6700", "critical": "#cf222e"}


def _trend_chart_base64(recent_runs: list[dict]) -> str:
    """recent_runs: list of dicts with 'timestamp' and 'pass_rate', oldest -> newest."""
    if len(recent_runs) < 2:
        return ""

    fig, ax = plt.subplots(figsize=(8, 2.5))
    x = list(range(len(recent_runs)))
    y = [r["pass_rate"] for r in recent_runs]
    ax.plot(x, y, marker="o", color="#4f46e5", linewidth=2)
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


def _regression_rows(regressions: list[dict]) -> str:
    if not regressions:
        return "<tr><td colspan='5' style='text-align:center;color:#57606a;'>No regressions 🎉</td></tr>"
    rows = []
    for r in regressions:
        rows.append(f"""
        <tr>
          <td><code>{r['case_id']}</code></td>
          <td>{r['input'][:80]}{'…' if len(r['input']) > 80 else ''}</td>
          <td>{r['expected_category']}</td>
          <td style="color:#1a7f37;">{r['previous_category']}</td>
          <td style="color:#cf222e;">{r['current_category']}</td>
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
    chart_html = f'<img src="data:image/png;base64,{chart_b64}" style="max-width:100%;"/>' if chart_b64 else "<p style='color:#57606a;'>Not enough runs yet for a trend chart.</p>"

    delta_str = "n/a (first run)" if diff.is_first_run else f"{diff.pass_rate_delta:+.2f} pts"

    per_cat_rows = "".join(
        f"<tr><td>{cat}</td><td style='color:{'#1a7f37' if delta >= 0 else '#cf222e'};'>{delta:+.2f} pts</td></tr>"
        for cat, delta in sorted(diff.per_category_delta.items())
    ) or "<tr><td colspan='2'>n/a</td></tr>"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Eval Report — {run_summary['prompt_version']}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; max-width: 960px; margin: 40px auto; color: #1f2328; padding: 0 16px; }}
  h1 {{ font-size: 22px; }}
  .badge {{ display:inline-block; padding: 4px 12px; border-radius: 999px; color: white; font-weight: 600; font-size: 13px; background: {color}; }}
  .grid {{ display:grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 20px 0; }}
  .card {{ border: 1px solid #d0d7de; border-radius: 8px; padding: 14px; }}
  .card .label {{ color: #57606a; font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .card .value {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0 28px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #eaeef2; font-size: 13.5px; }}
  th {{ background: #f6f8fa; font-size: 12px; text-transform: uppercase; color: #57606a; }}
  code {{ background: #f6f8fa; padding: 1px 5px; border-radius: 4px; }}
  section {{ margin-top: 32px; }}
</style>
</head>
<body>
  <h1>Eval Diff Report <span class="badge">{status.upper()}</span></h1>
  <p style="color:#57606a;">
    Prompt <code>{run_summary['prompt_version']}</code> · Model <code>{run_summary['model']}</code> ·
    Dataset <code>{run_summary['dataset_version']}</code> · {run_summary['timestamp']}
  </p>

  <div class="grid">
    <div class="card"><div class="label">Pass rate</div><div class="value">{run_summary['pass_rate']}%</div></div>
    <div class="card"><div class="label">Δ vs previous</div><div class="value" style="color:{'#1a7f37' if (diff.is_first_run or diff.pass_rate_delta >= 0) else '#cf222e'};">{delta_str}</div></div>
    <div class="card"><div class="label">Avg judge score</div><div class="value">{run_summary['avg_judge_score'] or 'n/a'} / 5</div></div>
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
      {_regression_rows(diff.improvements)}
    </table>
  </section>
</body>
</html>"""

    output_path = pathlib.Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path
