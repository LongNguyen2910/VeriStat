"""Data loading and summary formatting helpers for the VeriStat Streamlit demo."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pandas as pd

from veristat.data.schema import open_readonly

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = REPO_ROOT / "data/processed/veristat.db"
EVAL_SUMMARY_PATH = REPO_ROOT / "results/eval_final/eval_summary.json"
DEV_CALIBRATION_PATH = REPO_ROOT / "results/eval_dev/dev_calibration.json"
EVAL_TRACES_PATH = REPO_ROOT / "results/eval_final/eval_traces.jsonl"
BENCHMARK_400_PATH = REPO_ROOT / "data/benchmark/benchmark_400.jsonl"
C4_TAXONOMY_PATH = REPO_ROOT / "docs/error_taxonomy_50.csv"
REPORT_FIGURES_DIR = REPO_ROOT / "report/figures"
RESULTS_FIGURES_DIR = REPO_ROOT / "results/figures"

_METHOD_ORDER: tuple[str, ...] = (
    "single_prompt",
    "react_n1",
    "sc_n3",
    "sc_early_n3",
    "bon_argmax_n3",
    "bon_tau_fallback_n3",
    "bon_tau_abstain_n3",
    "sc_n5",
    "sc_early_n5",
    "bon_argmax_n5",
    "bon_tau_fallback_n5",
    "bon_tau_abstain_n5",
    "sc_n8",
    "sc_early_n8",
    "bon_argmax_n8",
    "bon_tau_fallback_n8",
    "bon_tau_abstain_n8",
    "mcts_low",
    "mcts_mid",
    "mcts_high",
)


def _extract_mean_std(value: Any) -> tuple[float, float | None]:
    if isinstance(value, dict) and "mean" in value:
        std_val = value.get("std")
        return float(value["mean"]), (float(std_val) if std_val is not None else None)
    if value is None:
        return 0.0, None
    return float(value), None


def _fmt_pct(value: Any) -> str:
    mean, std = _extract_mean_std(value)
    if std is not None:
        return f"{mean * 100.0:.2f} ± {std * 100.0:.2f}"
    return f"{mean * 100.0:.2f}"


def _fmt_num(value: Any, decimals: int = 0) -> str:
    mean, std = _extract_mean_std(value)
    if decimals == 0:
        if std is not None:
            return f"{mean:,.0f} ± {std:,.0f}"
        return f"{mean:,.0f}"
    if std is not None:
        return f"{mean:.{decimals}f} ± {std:.{decimals}f}"
    return f"{mean:.{decimals}f}"


def load_eval_summary(path: Path = EVAL_SUMMARY_PATH) -> dict[str, Any]:
    """Load `eval_summary.json` if present, otherwise return empty dict."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_dev_calibration(path: Path = DEV_CALIBRATION_PATH) -> dict[str, Any]:
    """Load `dev_calibration.json` if present, otherwise return empty dict."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_benchmark_questions(path: Path = BENCHMARK_400_PATH) -> list[dict[str, Any]]:
    """Load benchmark questions from JSONL."""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_eval_traces_index(
    path: Path = EVAL_TRACES_PATH,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Load traces indexed as `question_id -> method -> first_trace_record`."""
    index: dict[str, dict[str, dict[str, Any]]] = {}
    if not path.exists():
        return index
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            qid = str(rec.get("question_id", ""))
            method = str(rec.get("method", ""))
            if not qid or not method:
                continue
            by_method = index.setdefault(qid, {})
            if method not in by_method:
                by_method[method] = rec
    return index


def load_error_taxonomy_df(path: Path = C4_TAXONOMY_PATH) -> pd.DataFrame:
    """Load `docs/error_taxonomy_50.csv` into a DataFrame."""
    if not path.exists():
        return pd.DataFrame()
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return pd.DataFrame(rows)


def build_methods_table(summary: dict[str, Any]) -> pd.DataFrame:
    """Build a formatted comparison table across all evaluated methods."""
    methods = summary.get("methods") or {}
    if not methods:
        return pd.DataFrame()

    ordered_keys = [m for m in _METHOD_ORDER if m in methods] + [
        m for m in methods if m not in _METHOD_ORDER
    ]
    records: list[dict[str, Any]] = []
    for key in ordered_keys:
        entry = methods[key]
        cnt_m, _ = _extract_mean_std(entry.get("count"))
        acc_m, _ = _extract_mean_std(entry.get("accuracy"))
        tok_m, _ = _extract_mean_std(entry.get("avg_total_tokens"))
        records.append(
            {
                "Phương pháp": key,
                "Số câu": int(round(cnt_m)),
                "Accuracy (%)": _fmt_pct(entry.get("accuracy")),
                "Answered (%)": _fmt_pct(entry.get("answered_rate")),
                "Citation Exact (%)": _fmt_pct(entry.get("citation_exact_rate")),
                "Tổng Token": _fmt_num(entry.get("avg_total_tokens"), 0),
                "Calls Used": _fmt_num(entry.get("avg_calls_used"), 2),
                "Safety (%)": _fmt_pct(entry.get("safety_violation_rate")),
                "accuracy_pct": round(acc_m * 100.0, 2),
                "avg_tokens": round(tok_m, 1),
            }
        )
    return pd.DataFrame(records)


def build_breakdown_table(summary: dict[str, Any], group_key: str) -> pd.DataFrame:
    """Build accuracy breakdown DataFrame for representative methods."""
    methods = summary.get("methods") or {}
    rep = [
        m
        for m in ("single_prompt", "react_n1", "sc_n8", "bon_argmax_n8", "mcts_high")
        if m in methods
    ]
    if not rep:
        return pd.DataFrame()

    buckets: list[str] = []
    for m in rep:
        for b in (methods[m].get(group_key) or {}).keys():
            if b not in buckets:
                buckets.append(b)

    records: list[dict[str, Any]] = []
    for m in rep:
        row: dict[str, Any] = {"Phương pháp": m}
        grp = methods[m].get(group_key) or {}
        for b in buckets:
            b_entry = grp.get(b)
            row[b] = _fmt_pct(b_entry.get("accuracy")) if b_entry else "-"
        records.append(row)
    return pd.DataFrame(records)


def get_figure_paths() -> dict[str, Path]:
    """Return available `.png` paths for report figures (report/ preferred)."""
    stems = ("fig1_compute_curve", "fig2_breakdown", "fig3_theory_vs_empirical")
    found: dict[str, Path] = {}
    for stem in stems:
        for base in (REPORT_FIGURES_DIR, RESULTS_FIGURES_DIR):
            cand = base / f"{stem}.png"
            if cand.exists():
                found[stem] = cand
                break
    return found


def load_tables_catalog(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Load `tables_catalog` metadata from `veristat.db` in read-only mode."""
    if not db_path.exists():
        return pd.DataFrame()
    conn = open_readonly(db_path)
    try:
        rows = conn.execute(
            "SELECT table_id, sql_table, title, domain, unit, reporting_period, scope, source_ref "
            "FROM tables_catalog ORDER BY domain, table_id"
        ).fetchall()
        cols = [
            "table_id",
            "sql_table",
            "title",
            "domain",
            "unit",
            "reporting_period",
            "scope",
            "source_ref",
        ]
        return pd.DataFrame(rows, columns=cols)
    finally:
        conn.close()


def load_admin_mapping_rows(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Load `admin_mapping` (63 <-> 34 provinces & regions) from `veristat.db`."""
    if not db_path.exists():
        return pd.DataFrame()
    conn = open_readonly(db_path)
    try:
        rows = conn.execute(
            "SELECT raw_name, canonical_name, geo_level, region_name, canonical_2026, change_type, note "
            "FROM admin_mapping ORDER BY geo_level, canonical_name, raw_name"
        ).fetchall()
        cols = [
            "raw_name",
            "canonical_name",
            "geo_level",
            "region_name",
            "canonical_2026",
            "change_type",
            "note",
        ]
        return pd.DataFrame(rows, columns=cols)
    finally:
        conn.close()
