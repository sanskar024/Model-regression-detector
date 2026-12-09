"""
SQLite storage for eval run history.

Zero infrastructure, portable, easy to inspect with any SQLite browser. This is what
lets the pipeline diff "this run" against "the previous run" and compute rolling
averages for drift detection.
"""
from __future__ import annotations

import json
import pathlib
import sqlite3
from datetime import datetime, timezone

DB_PATH = pathlib.Path("data/eval_history.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt_version TEXT NOT NULL,
    dataset_version TEXT NOT NULL,
    model TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    pass_rate REAL NOT NULL,
    avg_judge_score REAL,
    avg_latency_ms REAL,
    total_input_tokens INTEGER,
    total_output_tokens INTEGER,
    total_cases INTEGER NOT NULL,
    passed_cases INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS case_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(run_id),
    case_id TEXT NOT NULL,
    difficulty TEXT,
    expected_category TEXT,
    actual_category TEXT,
    category_match INTEGER,
    judge_score INTEGER,
    latency_ms REAL,
    actual_summary TEXT,
    error TEXT
);
"""


def get_connection(db_path: str | pathlib.Path = DB_PATH) -> sqlite3.Connection:
    db_path = pathlib.Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        if "estimated_cost_usd" not in {row[1] for row in conn.execute("PRAGMA table_info(runs)")}:
            conn.execute("ALTER TABLE runs ADD COLUMN estimated_cost_usd REAL")
    return conn


def save_run(conn: sqlite3.Connection, run_summary: dict, case_results: list[dict]) -> int:
    cur = conn.execute(
        """
        INSERT INTO runs (prompt_version, dataset_version, model, timestamp, pass_rate,
                           avg_judge_score, avg_latency_ms, total_input_tokens, total_output_tokens,
                           total_cases, passed_cases, estimated_cost_usd)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_summary["prompt_version"],
            run_summary["dataset_version"],
            run_summary["model"],
            run_summary.get("timestamp", datetime.now(timezone.utc).isoformat()),
            run_summary["pass_rate"],
            run_summary.get("avg_judge_score"),
            run_summary.get("avg_latency_ms"),
            run_summary.get("total_input_tokens"),
            run_summary.get("total_output_tokens"),
            run_summary["total_cases"],
            run_summary["passed_cases"],
            run_summary.get("estimated_cost_usd"),
        ),
    )
    run_id = cur.lastrowid

    for cr in case_results:
        conn.execute(
            """
            INSERT INTO case_results (run_id, case_id, difficulty, expected_category, actual_category,
                                       category_match, judge_score, latency_ms, actual_summary, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                cr["case_id"],
                cr.get("difficulty"),
                cr.get("expected_category"),
                cr.get("actual_category"),
                int(cr.get("category_match", False)),
                cr.get("judge_score"),
                cr.get("latency_ms"),
                cr.get("actual_summary"),
                cr.get("error"),
            ),
        )
    conn.commit()
    return run_id


def get_previous_run(conn: sqlite3.Connection, before_run_id: int, prompt_version_filter: str | None = None) -> sqlite3.Row | None:
    query = "SELECT * FROM runs WHERE run_id < ?"
    params: list = [before_run_id]
    if prompt_version_filter:
        query += " AND prompt_version != ?"
        params.append(prompt_version_filter)
    query += " ORDER BY run_id DESC LIMIT 1"
    return conn.execute(query, params).fetchone()


def get_case_results(conn: sqlite3.Connection, run_id: int) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM case_results WHERE run_id = ?", (run_id,)).fetchall()


def get_recent_runs(conn: sqlite3.Connection, limit: int = 20) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM runs ORDER BY run_id DESC LIMIT ?", (limit,)).fetchall()


def get_run(conn: sqlite3.Connection, run_id: int) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
