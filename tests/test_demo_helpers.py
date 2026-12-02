"""Offline CPU unit tests for the VeriStat Streamlit demo helpers."""

from __future__ import annotations

from pathlib import Path

from demo.data_loader import (
    DEFAULT_DB_PATH,
    build_methods_table,
    get_figure_paths,
    load_admin_mapping_rows,
    load_error_taxonomy_df,
    load_tables_catalog,
)
from demo.live_runner import (
    run_fts_search,
    run_live_query,
    run_readonly_sql,
    run_sandbox_snippet,
)


def test_data_loaders_read_real_artifacts_gracefully() -> None:
    if DEFAULT_DB_PATH.exists():
        cat = load_tables_catalog(DEFAULT_DB_PATH)
        assert not cat.empty
        assert {"table_id", "sql_table", "domain", "unit"}.issubset(cat.columns)

        adm = load_admin_mapping_rows(DEFAULT_DB_PATH)
        assert not adm.empty
        assert {"raw_name", "canonical_name", "canonical_2026"}.issubset(adm.columns)

    figs = get_figure_paths()
    assert "fig1_compute_curve" in figs

    c4 = load_error_taxonomy_df()
    if not c4.empty:
        assert len(c4) == 50

    sample_summary = {
        "methods": {
            "single_prompt": {
                "count": 400,
                "accuracy": 0.0025,
                "answered_rate": 0.9875,
                "citation_exact_rate": 0.68,
                "avg_total_tokens": 2735.26,
                "avg_calls_used": 1.0,
                "safety_violation_rate": 0.0,
            },
            "react_n1": {
                "count": {"mean": 400.0, "std": 0.0},
                "accuracy": {"mean": 0.2215, "std": 0.0093},
                "answered_rate": {"mean": 0.5225, "std": 0.0167},
                "citation_exact_rate": {"mean": 0.4635, "std": 0.0157},
                "avg_total_tokens": {"mean": 12942.6, "std": 220.3},
                "avg_calls_used": {"mean": 1.0, "std": 0.0},
                "safety_violation_rate": {"mean": 0.02, "std": 0.0088},
            },
        }
    }
    df = build_methods_table(sample_summary)
    assert list(df["Phương pháp"]) == ["single_prompt", "react_n1"]
    assert df.loc[0, "Accuracy (%)"] == "0.25"
    assert "±" in df.loc[1, "Accuracy (%)"]


def test_sandbox_and_readonly_sql_security() -> None:
    ok_py = run_sandbox_snippet("v20, v25 = 100.0, 125.0\nround((v25 - v20) / v20 * 100, 2)")
    assert ok_py["ok"] is True
    assert "25.0" in ok_py["output"]
    assert ok_py["safety_violation"] is False

    bad_net = run_sandbox_snippet("import socket\nsocket.socket()")
    assert bad_net["ok"] is False
    assert bad_net["safety_violation"] is True

    bad_os = run_sandbox_snippet("import os\nos.system('echo hi')")
    assert bad_os["ok"] is False
    assert bad_os["safety_violation"] is True

    if DEFAULT_DB_PATH.exists():
        bad_sql = run_readonly_sql("DROP TABLE tables_catalog;", DEFAULT_DB_PATH)
        assert bad_sql["ok"] is False

        ok_sql = run_readonly_sql(
            "SELECT nam, gia_tri FROM stat_ng2025_t017 WHERE geo_level = 'country' ORDER BY nam",
            DEFAULT_DB_PATH,
        )
        assert ok_sql["ok"] is True
        assert "2020" in ok_sql["output"]

        fts = run_fts_search("dân số trung bình", DEFAULT_DB_PATH, top_k=3)
        assert fts["ok"] is True
        assert "NG2025_T017" in fts["output"]


def test_live_runner_mock_mode_end_to_end() -> None:
    if not Path(DEFAULT_DB_PATH).exists():
        return

    q = "Tốc độ tăng trưởng (%) dân số trung bình của Cả nước từ năm 2020 đến năm 2024 là bao nhiêu?"

    res_react = run_live_query(q, method="react", backend_mode="mock", max_steps=6)
    assert abs(float(res_react["answer"]) - 3.854269) < 1e-3
    assert "NG2025_T017" in res_react["cited_tables"]
    assert len(res_react["steps"]) == 4

    res_sc = run_live_query(q, method="sc_early", backend_mode="mock", n=3, max_steps=6)
    assert abs(float(res_sc["answer"]) - 3.854269) < 1e-3
    assert res_sc["early_stopped"] is True
    assert res_sc["calls_used"] == 2
    assert res_sc["calls_saved"] == 1

    res_bon = run_live_query(q, method="bon", backend_mode="mock", n=3, max_steps=6)
    assert abs(float(res_bon["answer"]) - 3.854269) < 1e-3
    assert res_bon["tier1_passed"] is True
    assert res_bon["verifier_score"] == 1.0
