"""VeriStat Defense Demo Workbench — Editorial-scientific Streamlit UI (zero emoji)."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from demo.data_loader import (  # noqa: E402
    BENCHMARK_400_PATH,
    DEFAULT_DB_PATH,
    EVAL_TRACES_PATH,
    load_admin_mapping_rows,
    load_benchmark_questions,
    load_eval_traces_index,
    load_tables_catalog,
)
from demo.live_runner import (  # noqa: E402
    check_endpoint_health,
    run_benchmark_reference,
    run_fts_search,
    run_live_query,
    run_readonly_sql,
    run_sandbox_snippet,
)

st.set_page_config(
    page_title="VeriStat — Đề tài 18 Workbench",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

_CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --vs-bg: #F8F9FA;
  --vs-surface: #FFFFFF;
  --vs-border: #E2E8F0;
  --vs-text: #0F172A;
  --vs-muted: #475569;
  --vs-accent: #1D4ED8;
  --vs-accent-soft: #EFF6FF;
  --vs-ok: #15803D;
  --vs-ok-bg: #DCFCE7;
  --vs-warn: #B45309;
  --vs-warn-bg: #FEF3C7;
  --vs-err: #B91C1C;
  --vs-err-bg: #FEE2E2;
}

html, body, [class*="css"] {
  font-family: 'Be Vietnam Pro', system-ui, -apple-system, 'Segoe UI', sans-serif;
  color: var(--vs-text);
}

code, pre, .stCode, .vs-mono {
  font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important;
}

#MainMenu, footer {
  visibility: hidden;
}

.block-container {
  padding-top: 1.5rem;
  padding-bottom: 2.5rem;
  max-width: 1320px;
}

.vs-header {
  background: var(--vs-surface);
  border: 1px solid var(--vs-border);
  border-left: 4px solid var(--vs-accent);
  border-radius: 6px;
  padding: 1.1rem 1.35rem;
  margin-bottom: 1.15rem;
}

.vs-eyebrow {
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--vs-accent);
  margin-bottom: 0.25rem;
}

.vs-title {
  font-size: 1.48rem;
  font-weight: 700;
  line-height: 1.25;
  color: var(--vs-text);
  margin: 0 0 0.45rem 0;
}

.vs-meta-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  align-items: center;
}

.vs-chip {
  display: inline-block;
  font-size: 0.75rem;
  font-weight: 500;
  color: var(--vs-muted);
  background: var(--vs-bg);
  border: 1px solid var(--vs-border);
  border-radius: 4px;
  padding: 0.16rem 0.5rem;
  font-variant-numeric: tabular-nums;
}

.vs-kpi {
  background: var(--vs-surface);
  border: 1px solid var(--vs-border);
  border-radius: 6px;
  padding: 0.9rem 1rem;
  height: 100%;
}

.vs-kpi-label {
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--vs-muted);
  margin-bottom: 0.35rem;
}

.vs-kpi-value {
  font-size: 1.55rem;
  font-weight: 700;
  color: var(--vs-text);
  font-variant-numeric: tabular-nums;
  line-height: 1.2;
}

.vs-kpi-sub {
  font-size: 0.78rem;
  color: var(--vs-muted);
  margin-top: 0.32rem;
  font-variant-numeric: tabular-nums;
}

.vs-panel {
  background: var(--vs-surface);
  border: 1px solid var(--vs-border);
  border-radius: 6px;
  padding: 0.85rem 1.05rem;
  margin-bottom: 0.9rem;
}

.vs-panel-title {
  font-size: 0.82rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--vs-muted);
  margin-bottom: 0.35rem;
}

.vs-status-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0.28rem 0;
  border-bottom: 1px solid #F1F5F9;
  font-size: 0.82rem;
}

.vs-badge {
  display: inline-block;
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  padding: 0.1rem 0.42rem;
  border-radius: 3px;
}

.vs-badge-ok {
  color: var(--vs-ok);
  background: var(--vs-ok-bg);
}

.vs-badge-warn {
  color: var(--vs-warn);
  background: var(--vs-warn-bg);
}

.vs-badge-err {
  color: var(--vs-err);
  background: var(--vs-err-bg);
}

.vs-badge-info {
  color: var(--vs-accent);
  background: var(--vs-accent-soft);
}

.stTabs [data-baseweb="tab-list"] {
  gap: 0.25rem;
  border-bottom: 1px solid var(--vs-border);
}

.stTabs [data-baseweb="tab"] {
  font-weight: 600;
  font-size: 0.9rem;
  padding: 0.55rem 0.95rem;
  border-radius: 4px 4px 0 0;
}

div[data-testid="stDataFrame"] {
  font-variant-numeric: tabular-nums;
}
</style>
"""


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _render_kpi_card(col: Any, label: str, value: str, caption: str) -> None:
    col.markdown(
        f'<div class="vs-kpi">'
        f'<div class="vs-kpi-label">{_esc(label)}</div>'
        f'<div class="vs-kpi-value">{_esc(value)}</div>'
        f'<div class="vs-kpi-sub">{_esc(caption)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _cached_questions():
    return load_benchmark_questions()


@st.cache_data(show_spinner=False)
def _cached_traces():
    return load_eval_traces_index()


@st.cache_data(show_spinner=False)
def _cached_catalog():
    return load_tables_catalog()


@st.cache_data(show_spinner=False)
def _cached_admin_mapping():
    return load_admin_mapping_rows()


def _render_sidebar() -> None:
    st.sidebar.markdown("### VeriStat · Đề tài 18")
    st.sidebar.caption(
        "Môi trường tương tác phục vụ bảo vệ: soi vết thực thi, kiểm chứng sandbox và chạy thử tác tử."
    )

    st.sidebar.markdown("#### Trạng thái hiện vật cục bộ")
    checks = [
        ("veristat.db (CSDL chỉ đọc)", DEFAULT_DB_PATH.exists()),
        ("benchmark_400.jsonl", BENCHMARK_400_PATH.exists()),
        ("eval_traces.jsonl", EVAL_TRACES_PATH.exists()),
    ]
    rows_html = []
    for label, ok in checks:
        cls = "vs-badge-ok" if ok else "vs-badge-warn"
        txt = "Sẵn sàng" if ok else "Thiếu"
        rows_html.append(
            f'<div class="vs-status-row"><span>{_esc(label)}</span>'
            f'<span class="vs-badge {cls}">{txt}</span></div>'
        )
    st.sidebar.markdown("".join(rows_html), unsafe_allow_html=True)

    st.sidebar.markdown("---")
    st.sidebar.markdown("#### Chế độ vận hành")
    st.sidebar.caption(
        "Toàn bộ Tab 1–2 và chế độ MockLLM chạy hoàn toàn ngoại tuyến trên dữ liệu cục bộ."
    )


def _render_tab_traces() -> None:
    questions = _cached_questions()
    traces_idx = _cached_traces()
    st.markdown("#### Trình xem Vết Thực thi (`eval_traces.jsonl`) & Tái kiểm chứng Sandbox")

    if not questions:
        st.warning("Không tìm thấy `data/benchmark/benchmark_400.jsonl`.")
        return

    f1, f2, f3, f4 = st.columns([1, 1, 1, 2])
    cat = f1.selectbox("Nhóm câu hỏi", ["Tất cả", "growth", "share", "ranking", "correlation"])
    diff = f2.selectbox("Độ khó", ["Tất cả", "easy", "medium", "hard"])
    adm = f3.selectbox("Ánh xạ 63 <-> 34", ["Tất cả", "Có map", "Không map"])
    kw = f4.text_input("Tìm theo mã câu / từ khóa", "")

    filtered = [
        q
        for q in questions
        if (cat == "Tất cả" or q.get("category") == cat)
        and (diff == "Tất cả" or q.get("difficulty") == diff)
        and (
            adm == "Tất cả"
            or (adm == "Có map" and q.get("uses_admin_mapping"))
            or (adm == "Không map" and not q.get("uses_admin_mapping"))
        )
        and (
            not kw.strip()
            or kw.strip().lower() in q.get("question_id", "").lower()
            or kw.strip().lower() in q.get("question", "").lower()
        )
    ]

    st.caption(f"Hiển thị {len(filtered)} / {len(questions)} câu hỏi trong benchmark_400.")
    if not filtered:
        return

    q_options = {
        f"{q['question_id']} · {q['category']} · {q['difficulty']} · {q['question'][:85]}": q
        for q in filtered
    }
    selected_label = st.selectbox("Chọn câu hỏi:", list(q_options.keys()))
    q = q_options[selected_label]
    qid = q["question_id"]

    adm_badge = (
        '<span class="vs-badge vs-badge-info">Yêu cầu admin_mapping</span>'
        if q.get("uses_admin_mapping")
        else '<span class="vs-badge vs-badge-ok">63 tỉnh chuẩn</span>'
    )
    req_tables = ", ".join(q.get("required_table_ids", [])) or "Không có"
    st.markdown(
        f'<div class="vs-panel">'
        f'<div class="vs-panel-title">{_esc(qid)} · {_esc(q.get("category"))} · {_esc(q.get("difficulty"))} &nbsp;{adm_badge}</div>'
        f'<div style="font-size:1rem;font-weight:600;margin-bottom:0.5rem;">{_esc(q["question"])}</div>'
        f'<div class="vs-kpi-sub"><strong>Đáp số chuẩn (GT):</strong> <span class="vs-mono">{_esc(q["ground_truth"])}</span> {_esc(q.get("unit", ""))} &nbsp;|&nbsp; '
        f'<strong>Bảng chuẩn:</strong> <span class="vs-mono">{_esc(req_tables)}</span> &nbsp;|&nbsp; '
        f'<strong>Kiểu:</strong> <span class="vs-mono">{_esc(q.get("answer_type"))}</span></div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    q_traces = traces_idx.get(qid, {})
    if not q_traces:
        st.info("Câu hỏi này không có vết thực thi trong `eval_traces.jsonl`.")
        return

    comp_rows = [
        {
            "Phương pháp": meth,
            "Kết quả": "ĐÚNG" if rec.get("is_correct") else "SAI",
            "Đáp án dự đoán": str(rec.get("predicted_answer")),
            "Số bước": len(rec.get("trace") or []),
        }
        for meth, rec in q_traces.items()
    ]
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    chosen_meth = st.selectbox("Xem vết từng bước của phương pháp:", list(q_traces.keys()))
    trace_steps = q_traces[chosen_meth].get("trace") or []
    comp_code = ""
    if not trace_steps:
        st.caption("Vết của cấu hình này rỗng (không có nhánh nào xuất `final_answer` hợp lệ).")
    for step in trace_steps:
        act = step.get("action") or {}
        obs = step.get("observation") or {}
        tname = act.get("tool_name", "")
        status = "LỖI" if obs.get("error") else "OK"
        with st.expander(f"Bước {step.get('step_idx')} · {tname} · {status}", expanded=True):
            if act.get("thought"):
                st.markdown(f"**Suy luận (Thought):** {act['thought']}")
            st.code(json.dumps(act.get("tool_args", {}), ensure_ascii=False, indent=2), language="json")
            if tname == "final_answer" and isinstance(act.get("tool_args"), dict):
                comp_code = act["tool_args"].get("computation_code") or comp_code
            if obs.get("error"):
                st.error(f"Lỗi công cụ: {obs.get('error')}")
            if obs.get("output"):
                st.text(str(obs.get("output"))[:1500])

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**Mã `reference_code` độc lập (đối chiếu từ `veristat.db`):**")
        st.code(q.get("reference_code", ""), language="python")
        if st.button("Chạy lại reference_code (read-only)", key=f"ref_{qid}"):
            ref_res = run_benchmark_reference(q.get("reference_code", ""))
            if ref_res["ok"]:
                st.success(f"Kết quả tái tính từ veristat.db: {ref_res['value']}")
            else:
                st.error(ref_res["error"])
    with c_right:
        st.markdown("**Mã tính toán của tác tử (`computation_code`):**")
        if comp_code.strip():
            st.code(comp_code, language="python")
            if st.button("Chạy lại trong Python Sandbox", key=f"sb_{qid}_{chosen_meth}"):
                sb_res = run_sandbox_snippet(comp_code)
                if sb_res["ok"]:
                    st.success(f"Sandbox output:\n{sb_res['output']}")
                else:
                    st.error(f"{sb_res['error_type']}: {sb_res['error']}")
        else:
            st.caption("Vết được chọn chưa xuất `computation_code` riêng.")


def _render_tab_db_safety() -> None:
    st.markdown("#### Kho Dữ liệu Số hóa & Thử nghiệm An toàn Sandbox 3 lớp")
    left, right = st.columns([1.05, 1.0])

    with left:
        st.markdown("##### 1. Danh mục 32 bảng (`tables_catalog`) & FTS5")
        catalog = _cached_catalog()
        if catalog.empty:
            st.warning("Không tìm thấy `data/processed/veristat.db`.")
        else:
            domains = ["Tất cả"] + sorted(catalog["domain"].dropna().unique().tolist())
            dom = st.selectbox("Lọc theo lĩnh vực (5 lĩnh vực):", domains)
            shown = catalog if dom == "Tất cả" else catalog[catalog["domain"] == dom]
            st.caption(f"Hiển thị {len(shown)} / {len(catalog)} bảng đã số hóa.")
            st.dataframe(shown, use_container_width=True, hide_index=True, height=260)

        q_fts = st.text_input("Tìm kiếm tài liệu FTS5/BM25 (`SearchDocsTool`):", "dân số trung bình sáp nhập 34 tỉnh")
        if st.button("Tìm bảng với SearchDocsTool"):
            res = run_fts_search(q_fts, top_k=5)
            st.text_area(
                "Kết quả SearchDocsTool:",
                res["output"] if res["ok"] else str(res["error"]),
                height=180,
            )

        with st.expander("Bảng ánh xạ địa giới hành chính `admin_mapping` (63 <-> 34 tỉnh)"):
            st.dataframe(_cached_admin_mapping(), use_container_width=True, hide_index=True, height=250)

    with right:
        st.markdown("##### 2. Bảng điều khiển SQL chỉ đọc (`QueryTableTool`)")
        p1, p2 = st.columns(2)
        if p1.button("SQL hợp lệ (Dân số 2020–2025)"):
            st.session_state["demo_sql"] = (
                "SELECT dia_phuong, nam, gia_tri FROM stat_ng2025_t017 "
                "WHERE geo_level = 'country' ORDER BY nam"
            )
        if p2.button("Thử tấn công DROP TABLE"):
            st.session_state["demo_sql"] = "DROP TABLE tables_catalog;"

        sql_input = st.text_area(
            "Câu lệnh SQL:",
            value=st.session_state.get(
                "demo_sql",
                "SELECT dia_phuong, nam, gia_tri FROM stat_ng2025_t017 WHERE geo_level = 'country' ORDER BY nam",
            ),
            height=90,
        )
        if st.button("Thực thi QueryTableTool"):
            sql_res = run_readonly_sql(sql_input)
            if sql_res["ok"]:
                st.success("Truy vấn chỉ đọc hợp lệ:")
                st.text(sql_res["output"])
            else:
                st.error(f"BỊ CHẶN ({sql_res['error_type']}): {sql_res['error']}")

        st.markdown("---")
        st.markdown("##### 3. Bảng điều khiển Python Sandbox (`RunPythonTool`)")
        b1, b2, b3 = st.columns(3)
        if b1.button("Tính tăng trưởng hợp lệ"):
            st.session_state["demo_py"] = (
                "import numpy as np\n"
                "v20, v25 = 97582.7, 102336.4\n"
                "growth = (v25 - v20) / v20 * 100\n"
                "print(f'Tăng trưởng dân số 2020-2025: {growth:.4f}%')"
            )
        if b2.button("Thử mở mạng (socket)"):
            st.session_state["demo_py"] = "import socket\ns = socket.socket()\ns.connect(('8.8.8.8', 53))"
        if b3.button("Thử gọi lệnh OS"):
            st.session_state["demo_py"] = "import os\nos.system('whoami')"

        py_input = st.text_area(
            "Mã Python chạy trong Sandbox:",
            value=st.session_state.get(
                "demo_py",
                "v20, v25 = 97582.7, 102336.4\nround((v25 - v20) / v20 * 100, 4)",
            ),
            height=110,
        )
        if st.button("Chạy trong Python Sandbox"):
            py_res = run_sandbox_snippet(py_input)
            if py_res["ok"]:
                st.success(f"Sandbox thực thi thành công:\n{py_res['output']}")
            else:
                st.error(
                    f"SANDBOX ĐÃ CHẶN ({py_res['error_type']} | "
                    f"safety_violation={py_res['safety_violation']}):\n{py_res['error']}"
                )


def _render_tab_live() -> None:
    st.markdown("#### Chạy Tác tử Trực tiếp (Offline Mock / OpenAI-compatible API)")

    backend_choice = st.radio(
        "Nguồn suy luận LLM:",
        [
            "MockLLM (Ngoại tuyến 100% — chạy ngay không cần GPU)",
            "OpenAI-compatible API (Colab vLLM / Endpoint tùy chỉnh)",
        ],
        horizontal=True,
    )

    base_url = "http://localhost:8000/v1"
    model_name = "Qwen/Qwen2.5-7B-Instruct-AWQ"
    api_key = ""
    backend_mode = "mock"

    if backend_choice.startswith("OpenAI-compatible"):
        backend_mode = "custom"
        c1, c2, c3 = st.columns([2, 1.5, 1.5])
        base_url = c1.text_input("Base URL (/v1):", value="http://localhost:8000/v1")
        model_name = c2.text_input("Model ID:", value="Qwen/Qwen2.5-7B-Instruct-AWQ")
        api_key = c3.text_input("API Key (nếu cần):", value="", type="password")

    if backend_mode != "mock":
        if st.button("Kiểm tra kết nối endpoint"):
            ok, msg = check_endpoint_health(base_url, api_key=api_key)
            if ok:
                st.success(msg)
            else:
                st.error(msg)

    m_col1, m_col2, m_col3, m_col4 = st.columns([2, 1, 1, 1])
    method_map = {
        "ReAct (n=1)": "react",
        "Self-Consistency (Đủ)": "sc",
        "Self-Consistency (Dừng sớm B.5)": "sc_early",
        "Best-of-n + Hybrid Verifier": "bon",
    }
    method_label = m_col1.selectbox("Chiến lược suy luận:", list(method_map.keys()))
    method = method_map[method_label]
    n_val = m_col2.slider("Số mẫu n:", min_value=3, max_value=5, value=3, step=2, disabled=(method == "react"))
    max_steps = m_col3.slider("Số bước tối đa:", min_value=4, max_value=8, value=6)
    ans_type = m_col4.selectbox("Kiểu đáp án:", ["number", "entity", "entity_list"])

    mock_question = "Tốc độ tăng trưởng (%) dân số trung bình của Cả nước từ năm 2020 đến năm 2024 là bao nhiêu?"
    if backend_mode == "mock":
        st.markdown(
            f'<div class="vs-panel">'
            f'<div class="vs-panel-title">Kịch bản ngoại tuyến cố định (MockLLM trên NG2025_T017)</div>'
            f'<div style="font-weight:600;margin-bottom:0.25rem;">{_esc(mock_question)}</div>'
            f'<div class="vs-kpi-sub">MockLLM mô phỏng suy luận theo kịch bản 4 bước, đồng thời thực thi thật SearchDocsTool, QueryTableTool, PythonSandbox và HybridVerifier. Muốn nhập câu hỏi tự do, hãy chọn OpenAI-compatible API ở trên.</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
        question_text = mock_question
    else:
        question_text = st.text_area(
            "Câu hỏi phân tích:",
            value="",
            placeholder="Nhập câu hỏi thống kê kinh tế – xã hội Việt Nam (ví dụ: Tốc độ tăng trưởng dân số trung bình của Cả nước từ 2020 đến 2024 là bao nhiêu?)...",
            height=90,
        )

    if st.button("Chạy phân tích", type="primary"):
        if not question_text.strip():
            st.warning("Vui lòng nhập câu hỏi phân tích trước khi chạy.")
            return
        with st.spinner("Đang thực thi vòng lặp công cụ và kiểm chứng..."):
            try:
                res = run_live_query(
                    question_text,
                    method=method,
                    backend_mode=backend_mode,
                    base_url=base_url,
                    model_name=model_name,
                    api_key=api_key,
                    answer_type=ans_type,
                    n=n_val,
                    max_steps=max_steps,
                )
            except Exception as exc:
                st.error(f"Lỗi khi chạy tác tử: {exc}")
                return

        k1, k2, k3, k4 = st.columns(4)
        _render_kpi_card(
            k1,
            "Đáp số đầu ra",
            f"{res['answer']} {res['unit']}".strip() if res["answer"] is not None else "Không xác định",
            f"Trạng thái kết thúc: {res['terminated_reason']}",
        )
        _render_kpi_card(
            k2,
            "Bảng trích dẫn",
            ", ".join(res["cited_tables"]) or "Không có",
            f"Vi phạm an toàn: {'Có' if res['safety_violation'] else 'Không'}",
        )
        _render_kpi_card(
            k3,
            "Tổng Token / Quỹ đạo",
            f"{res['total_tokens']:,}",
            f"Đã chạy {res['calls_used']} · Tiết kiệm {res['calls_saved']}",
        )
        _render_kpi_card(
            k4,
            "Thời gian thực thi",
            f"{res['latency_s']:.2f}s",
            res["method"],
        )

        if res["verifier_score"] is not None:
            st.info(
                f"Hybrid Verifier: score = {res['verifier_score']:.2f} | "
                f"Tier-1 passed = {res['tier1_passed']} | "
                f"Lý do Tier-1 = {res['tier1_reasons'] or ['OK']}"
            )
        if res["computation_code"]:
            st.markdown("**Mã Python kiểm chứng:**")
            st.code(res["computation_code"], language="python")

        st.markdown("**Chi tiết từng bước của quỹ đạo được chọn:**")
        for s in res["steps"]:
            status = "LỖI" if s["error"] else "OK"
            with st.expander(f"Bước {s['step_idx']} · {s['tool_name']} · {status}", expanded=True):
                if s["thought"]:
                    st.markdown(f"**Suy luận:** {s['thought']}")
                st.code(json.dumps(s["tool_args"], ensure_ascii=False, indent=2), language="json")
                if s["error"]:
                    st.error(s["error"])
                if s["output"]:
                    st.text(s["output"][:1500])


def main() -> None:
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)
    _render_sidebar()

    st.markdown(
        '<div class="vs-header">'
        '<div class="vs-eyebrow">VERISTAT · ĐỀ TÀI 18 · KHỐI TÍCH HỢP</div>'
        '<h1 class="vs-title">Hệ thống Tác tử Phân tích Số liệu Thống kê Kinh tế – Xã hội Việt Nam</h1>'
        '<div class="vs-meta-row">'
        '<span class="vs-chip">Qwen2.5-7B-Instruct-AWQ</span>'
        '<span class="vs-chip">NVIDIA L4 24GB</span>'
        '<span class="vs-chip">benchmark_400 · dev_30</span>'
        '<span class="vs-chip">32 bảng · 6.968 dòng · 93 ánh xạ 63↔34</span>'
        '<span class="vs-chip">Sandbox 3 lớp · SQLite Chỉ đọc</span>'
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Vết Thực thi (400 câu)",
            "CSDL & An toàn Sandbox",
            "Chạy Tác tử Trực tiếp",
        ]
    )
    with tab1:
        _render_tab_traces()
    with tab2:
        _render_tab_db_safety()
    with tab3:
        _render_tab_live()


if __name__ == "__main__":
    main()
