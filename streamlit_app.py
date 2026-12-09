"""
Streamlit dashboard for the Model Regression Detection System.

Lets you: browse run history, inspect a diff report for any run, see the pass-rate trend,
check drift status, and kick off a brand-new eval run against a chosen prompt version -
all without touching the CLI.
"""
from __future__ import annotations

import asyncio
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from src.eval_engine import CRITICAL_THRESHOLD, WARNING_THRESHOLD, check_slow_drift, compute_diff, load_golden_dataset, run_eval, summarize_run
from src.prompt_config import PromptConfig
from src.slack_alerts import build_slack_payload, send_slack_alert
from src.storage import get_case_results, get_connection, get_previous_run, get_recent_runs, save_run


st.set_page_config(page_title="Model Regression Detector", page_icon="🔍", layout="wide")

PROMPTS_DIR = "prompts"
DATASET_PATH = "golden_dataset/dataset_v1.json"

STATUS_COLOR = {"pass": "green", "warning": "orange", "critical": "red"}
STATUS_EMOJI = {"pass": "✅", "warning": "⚠️", "critical": "🚨"}


def _available_prompt_versions() -> list[str]:
    import pathlib
    files = sorted(pathlib.Path(PROMPTS_DIR).glob("email_classifier_*.yaml"))
    return [f.stem.replace("email_classifier_", "") for f in files]


def _case_result_to_dict(r) -> dict:
    return r.model_dump()


def _run_history_df(conn) -> pd.DataFrame:
    rows = [dict(r) for r in get_recent_runs(conn, limit=100)]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).sort_values("run_id")
    return df


# ---------------------------------------------------------------------------
# Sidebar: trigger a new run
# ---------------------------------------------------------------------------
st.sidebar.title("🔍 Regression Detector")
st.sidebar.caption("CI/CD for LLM prompt changes")

if not os.environ.get("GEMINI_API_KEY"):
    st.sidebar.error("GEMINI_API_KEY not set. Add it to your .env file (see .env.example).")

st.sidebar.subheader("Run a new eval")
versions = _available_prompt_versions()
if not versions:
    st.sidebar.warning(f"No prompt files found in {PROMPTS_DIR}/")
selected_version = st.sidebar.selectbox("Prompt version", versions, index=len(versions) - 1 if versions else 0)
max_concurrency = st.sidebar.slider("Max concurrency", 1, 10, 5)
send_slack = st.sidebar.checkbox("Send Slack alert on completion", value=bool(os.environ.get("SLACK_WEBHOOK_URL")))
run_clicked = st.sidebar.button("▶ Run eval", type="primary", use_container_width=True, disabled=not versions or not os.getenv("GEMINI_API_KEY"))

conn = get_connection()

if run_clicked:
    with st.spinner(f"Running golden dataset against prompt {selected_version}..."):
        try:
            prompt_config = PromptConfig.load_version(selected_version, PROMPTS_DIR)
            dataset = load_golden_dataset(DATASET_PATH)

            results = asyncio.run(run_eval(prompt_config, dataset, max_concurrency=max_concurrency))
            if not results or all(result.error for result in results):
                raise RuntimeError("Evaluation produced no valid classifier results. Check model access and configuration.")
            run_summary = summarize_run(prompt_config, dataset, results)

            prev_run_row = get_previous_run(conn, before_run_id=10**9)
            prev_case_rows, prev_summary = None, None
            if prev_run_row is not None:
                prev_summary = dict(prev_run_row)
                prev_case_rows = [dict(r) for r in get_case_results(conn, prev_run_row["run_id"])]

            diff = compute_diff(results, run_summary, prev_case_rows, prev_summary)
            run_id = save_run(conn, run_summary, [_case_result_to_dict(r) for r in results])

            recent = [dict(r) for r in reversed(get_recent_runs(conn, limit=20))]
            drift = check_slow_drift([r["pass_rate"] for r in recent])

            st.session_state["last_run_id"] = run_id
            st.session_state["last_diff_status"] = diff.status

            if send_slack:
                send_slack_alert(run_summary, diff, report_url=None, drift=drift)

            st.sidebar.success(f"Run #{run_id} complete — {run_summary['pass_rate']}% pass rate")
        except Exception as exc:
            st.sidebar.error(f"Eval run failed: {exc}")

# ---------------------------------------------------------------------------
# Main: run history + trend
# ---------------------------------------------------------------------------
st.title("Model Regression Detection Dashboard")

df = _run_history_df(conn)

if df.empty:
    st.info("No eval runs yet. Configure your GEMINI_API_KEY, then use the sidebar to run your first eval.")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
latest = df.iloc[-1]
col1.metric("Latest pass rate", f"{latest['pass_rate']}%")
if len(df) >= 2:
    prev = df.iloc[-2]
    col2.metric("Δ vs previous run", f"{latest['pass_rate'] - prev['pass_rate']:+.2f} pts")
else:
    col2.metric("Δ vs previous run", "n/a")
col3.metric("Avg judge score", f"{latest['avg_judge_score']}/5" if latest['avg_judge_score'] else "n/a")
col4.metric("Avg latency", f"{latest['avg_latency_ms']:.0f} ms" if latest['avg_latency_ms'] else "n/a")

drift = check_slow_drift(df["pass_rate"].tolist())
if drift["triggered"]:
    st.warning(f"🐌 Slow drift detected: {drift['reason']} (moving avg {drift['previous_avg']}% → {drift['current_avg']}%)")

st.subheader("Pass rate trend")
chart_df = df[["run_id", "prompt_version", "pass_rate"]].copy()
chart_df["label"] = chart_df["run_id"].astype(str) + " (" + chart_df["prompt_version"] + ")"
st.line_chart(chart_df.set_index("label")["pass_rate"])

# ---------------------------------------------------------------------------
# Run history table + drill-down
# ---------------------------------------------------------------------------
st.subheader("Run history")
display_df = df[["run_id", "prompt_version", "model", "timestamp", "pass_rate", "avg_judge_score", "avg_latency_ms", "passed_cases", "total_cases", "total_input_tokens", "total_output_tokens", "estimated_cost_usd"]].sort_values("run_id", ascending=False)
st.dataframe(display_df, use_container_width=True, hide_index=True)

st.subheader("Inspect a run")
run_ids = df["run_id"].tolist()[::-1]
default_idx = 0
if "last_run_id" in st.session_state and st.session_state["last_run_id"] in run_ids:
    default_idx = run_ids.index(st.session_state["last_run_id"])
selected_run_id = st.selectbox("Run", run_ids, index=default_idx, format_func=lambda rid: f"Run #{rid}")

selected_run = df[df["run_id"] == selected_run_id].iloc[0]
cost = selected_run["estimated_cost_usd"]
st.metric("Estimated token cost (USD)", f"${cost:,.6f}" if pd.notna(cost) else "Unavailable")
prior_rows = df[df["run_id"] < selected_run_id]
prior_run = prior_rows.iloc[-1] if not prior_rows.empty else None

case_rows = [dict(r) for r in get_case_results(conn, int(selected_run_id))]
cases_df = pd.DataFrame(case_rows)

if prior_run is not None:
    prior_case_rows = [dict(r) for r in get_case_results(conn, int(prior_run["run_id"]))]
    prior_by_case = {r["case_id"]: r for r in prior_case_rows}

    regressions, improvements = [], []
    for r in case_rows:
        prev = prior_by_case.get(r["case_id"])
        if prev is None:
            continue
        prev_match, curr_match = bool(prev["category_match"]), bool(r["category_match"])
        if prev_match and not curr_match:
            regressions.append({**r, "previous_category": prev["actual_category"], "previous_summary": prev["actual_summary"]})
        elif not prev_match and curr_match:
            improvements.append({**r, "previous_category": prev["actual_category"]})

    delta = round(selected_run["pass_rate"] - prior_run["pass_rate"], 2)
    drop = -delta
    status = "critical" if drop >= CRITICAL_THRESHOLD else "warning" if drop >= WARNING_THRESHOLD else "pass"

    st.markdown(f"**Status:** {STATUS_EMOJI[status]} :{STATUS_COLOR[status]}[{status.upper()}]  |  **Δ pass rate:** {delta:+.2f} pts vs run #{int(prior_run['run_id'])}")

    tab1, tab2 = st.tabs([f"🔻 Regressions ({len(regressions)})", f"🔺 Improvements ({len(improvements)})"])
    with tab1:
        if regressions:
            st.dataframe(
                pd.DataFrame(regressions)[["case_id", "expected_category", "previous_category", "actual_category"]]
                .rename(columns={"actual_category": "current_category"}),
                use_container_width=True, hide_index=True,
            )
            for r in regressions:
                with st.expander(f"{r['case_id']}: {r['previous_category']} → {r['actual_category']}"):
                    st.write("**Previous summary:**", r["previous_summary"])
                    st.write("**Current summary:**", r["actual_summary"])
        else:
            st.success("No regressions in this run 🎉")
    with tab2:
        if improvements:
            st.dataframe(pd.DataFrame(improvements)[["case_id", "expected_category", "previous_category", "actual_category"]], use_container_width=True, hide_index=True)
        else:
            st.caption("No newly-fixed cases in this run.")
else:
    st.caption("This is the earliest run on record - nothing to diff against.")

st.subheader("All case results for this run")
if not cases_df.empty:
    st.dataframe(
        cases_df[["case_id", "difficulty", "expected_category", "actual_category", "category_match", "judge_score", "latency_ms", "error"]],
        use_container_width=True, hide_index=True,
    )

with st.expander("📋 Preview Slack alert payload for this run"):
    st.caption("This is exactly what would be posted to Slack for this run vs. its prior baseline.")
    st.json({
        "status": status if prior_run is not None else "first_run",
        "pass_rate": selected_run["pass_rate"],
        "regressions": len(regressions) if prior_run is not None else 0,
        "improvements": len(improvements) if prior_run is not None else 0,
    })
