"""Integration tests for VeriStatStepEnvironment and AdaptiveLLMClient.

Verifies end-to-end integration between Khoa's ToolRegistry/Sandbox and Sơn's
StepEnvironment/Trajectory contracts, as well as HybridVerifier compatibility.
"""

from __future__ import annotations

import json
from pathlib import Path

from veristat.agents.environment import VeriStatStepEnvironment
from veristat.agents.types import StepEnvironment, ToolAction, Trajectory
from veristat.data.schema import BenchmarkQuestion
from veristat.llm.cache import SQLiteLLMCache
from veristat.llm.client_adapter import AdaptiveLLMClient
from veristat.llm.mock_client import MockLLMClient
from veristat.tools.base import ToolRegistry
from veristat.tools.docs_tool import SearchDocsTool
from veristat.tools.python_tool import RunPythonTool
from veristat.tools.table_tool import QueryTableTool
from veristat.verifier.hybrid import HybridVerifier


def _build_test_env(tmp_path: Path, canned_responses: dict[str, str] | None = None) -> tuple[VeriStatStepEnvironment, SQLiteLLMCache]:
    cache_db = tmp_path / "test_cache.db"
    cache = SQLiteLLMCache(db_path=cache_db)
    mock_backend = MockLLMClient(canned_responses=canned_responses)
    adaptive_llm = AdaptiveLLMClient(backend_client=mock_backend, cache=cache)

    registry = ToolRegistry()
    db_path = Path("data/processed/veristat.db")
    if db_path.exists():
        registry.register(QueryTableTool(db_path=db_path))
        registry.register(SearchDocsTool(db_path=db_path))
    registry.register(RunPythonTool(timeout_seconds=5.0))

    env = VeriStatStepEnvironment(llm=adaptive_llm, tools=registry)
    return env, cache


def test_step_environment_protocol_conformance(tmp_path: Path) -> None:
    env, _ = _build_test_env(tmp_path)
    # Check that VeriStatStepEnvironment satisfies StepEnvironment protocol
    assert isinstance(env, StepEnvironment)


def test_adaptive_llm_cache_integration(tmp_path: Path) -> None:
    canned = {"dân số": '{"thought": "test", "action": "search_docs", "action_input": {"query": "dân số"}}'}
    env, cache = _build_test_env(tmp_path, canned_responses=canned)

    messages = [{"role": "user", "content": "Tìm kiếm dân số"}]
    resp1 = env.llm.generate(messages, temperature=0.0, seed=42)
    assert not resp1.cached
    assert "search_docs" in resp1.text

    # Second call with same parameters must hit cache
    resp2 = env.llm.generate(messages, temperature=0.0, seed=42)
    assert resp2.cached
    assert resp2.text == resp1.text


def test_execute_action_python_sandbox_and_computed_values(tmp_path: Path) -> None:
    env, _ = _build_test_env(tmp_path)

    # Valid Python code execution
    valid_action = ToolAction(
        thought="Tính toán tỷ lệ tăng trưởng",
        tool_name="run_python",
        tool_args={"code": "pop_2024 = 100\npop_2025 = 105.5\ngrowth = (pop_2025 - pop_2024) / pop_2024 * 100\nprint(growth)"},
        raw_text="",
        prompt_tokens=10,
        completion_tokens=20,
        latency_s=0.1,
    )

    obs = env.execute_action(valid_action)
    assert obs.ok
    assert not obs.safety_violation
    assert 5.5 in obs.computed_values


def test_execute_action_catches_ast_safety_violation(tmp_path: Path) -> None:
    env, _ = _build_test_env(tmp_path)

    # Forbidden socket import attempting network access
    bad_action = ToolAction(
        thought="Cố gắng kết nối mạng",
        tool_name="run_python",
        tool_args={"code": "import socket\ns = socket.socket()\ns.connect(('8.8.8.8', 53))"},
        raw_text="",
        prompt_tokens=10,
        completion_tokens=20,
        latency_s=0.1,
    )

    obs = env.execute_action(bad_action)
    assert not obs.ok
    assert obs.safety_violation
    assert "AST_FORBIDDEN" in str(obs.output)


def test_execute_action_table_tool_tracks_queried_tables(tmp_path: Path) -> None:
    env, _ = _build_test_env(tmp_path)
    db_path = Path("data/processed/veristat.db")
    if not db_path.exists():
        return

    action = ToolAction(
        thought="Truy vấn bảng dân số",
        tool_name="query_table",
        tool_args={"sql": "SELECT * FROM stat_ng2025_t017 LIMIT 5"},
        raw_text="",
        prompt_tokens=10,
        completion_tokens=20,
        latency_s=0.1,
    )

    obs = env.execute_action(action)
    assert obs.ok
    assert not obs.safety_violation
    assert any("T017" in t for t in obs.queried_tables)
    assert len(obs.computed_values) > 0


def test_run_react_and_hybrid_verifier_compatibility(tmp_path: Path) -> None:
    # Set up canned response for a 2-step ReAct trajectory: search_docs -> finish
    final_payload = {
        "thought": "Đã tính toán xong kết quả",
        "action": "finish",
        "action_input": {
            "answer": 42.5,
            "unit": "%",
            "cited_tables": ["NG2025_T017"],
            "computation_code": "print(42.5)",
        },
    }

    canned = {
        "Câu hỏi:": json.dumps(final_payload, ensure_ascii=False),
    }

    env, _ = _build_test_env(tmp_path, canned_responses=canned)

    q = BenchmarkQuestion(
        question_id="TEST_Q001",
        question="Tốc độ tăng dân số là bao nhiêu?",
        split="test",
        category="growth",
        difficulty="easy",
        answer_type="number",
        ground_truth=42.5,
        unit="%",
        required_table_ids=["NG2025_T017"],
        reference_code="print(42.5)",
        uses_admin_mapping=False,
    )

    traj = env.run_react(q, max_steps=4)
    assert isinstance(traj, Trajectory)
    assert traj.terminated_reason == "final_answer"
    assert traj.final is not None
    assert traj.final.parse_ok
    assert traj.final.answer == 42.5

    # Verify compatibility with HybridVerifier
    db_path = Path("data/processed/veristat.db")
    if db_path.exists():
        verifier = HybridVerifier.from_db(
            llm=env.llm,
            db_path=db_path,
        )
        res = verifier.verify(q, traj)
        # Trajectory has finish without python or sql step, Tier 1 rule 2 requires tool call
        assert isinstance(res.tier1_passed, bool)


def test_propose_actions_preserves_temperature_for_single_branch(tmp_path: Path) -> None:
    env, _ = _build_test_env(tmp_path)
    q = BenchmarkQuestion(
        question_id="TEMP_01",
        question="Dân số năm 2024?",
        split="dev",
        category="growth",
        difficulty="easy",
        answer_type="number",
        ground_truth=1.0,
        unit="%",
        required_table_ids=["NG2025_T017"],
        reference_code="print(1.0)",
        uses_admin_mapping=False,
    )
    env.propose_actions(q, (), k=1, temperature=0.7, seed=42)
    mock_client: MockLLMClient = env.llm.backend  # type: ignore[attr-defined]
    assert mock_client.history[-1]["temperature"] == 0.7

    env.run_react(q, temperature=0.7, seed=42, max_steps=1)
    assert mock_client.history[-1]["temperature"] == 0.7


def test_python_single_quoted_list_grounded_for_tier1_entity_list(tmp_path: Path) -> None:
    from veristat.verifier.tier1_rules import verify_tier1

    env, _ = _build_test_env(tmp_path)
    vals = env._extract_python_values("top=['Hà Nội', 'Hải Phòng']")
    assert ["Hà Nội", "Hải Phòng"] in vals

    step_py = env.execute_action(
        ToolAction(
            thought="In top 2 tỉnh",
            tool_name="run_python",
            tool_args={"code": "print(['Hà Nội', 'Hải Phòng'])"},
            raw_text="",
            prompt_tokens=10,
            completion_tokens=10,
            latency_s=0.01,
        )
    )
    assert step_py.ok
    assert ["Hà Nội", "Hải Phòng"] in step_py.computed_values

    action_sql = ToolAction(
        thought="Query",
        tool_name="query_table",
        tool_args={"sql": "SELECT dia_phuong FROM stat_b1026_s05 LIMIT 2"},
        raw_text="",
        prompt_tokens=5,
        completion_tokens=5,
        latency_s=0.01,
    )
    obs_sql = env.execute_action(action_sql)
    if Path("data/processed/veristat.db").exists():
        assert "B1026_S05" in obs_sql.queried_tables

    from veristat.agents.types import FinalAnswer, ReActStep

    traj = Trajectory(
        question_id="EL_01",
        steps=(
            ReActStep(1, action_sql, obs_sql),
            ReActStep(
                2,
                ToolAction("Py", "run_python", {"code": "print(['Hà Nội', 'Hải Phòng'])"}, "", 5, 5, 0.01),
                step_py,
            ),
        ),
        final=FinalAnswer(
            answer=["Hà Nội", "Hải Phòng"],
            unit="tỉnh/thành",
            cited_tables=("B1026_S05",) if Path("data/processed/veristat.db").exists() else (),
            computation_code="print(['Hà Nội', 'Hải Phòng'])",
            parse_ok=True,
        ),
        terminated_reason="final_answer",
        total_prompt_tokens=20,
        total_completion_tokens=20,
        total_latency_s=0.05,
        seed=42,
    )
    if Path("data/processed/veristat.db").exists():
        from veristat.verifier.tier1_rules import load_valid_table_ids

        t1 = verify_tier1(traj, "entity_list", load_valid_table_ids("data/processed/veristat.db"))
        assert t1.passed, t1.reasons


def test_malformed_output_and_invalid_tool_kwargs_graceful(tmp_path: Path) -> None:
    env, _ = _build_test_env(tmp_path, canned_responses={"Dân số": "Không có JSON gì cả"})
    q = BenchmarkQuestion(
        question_id="ERR_01",
        question="Dân số?",
        split="dev",
        category="growth",
        difficulty="easy",
        answer_type="number",
        ground_truth=1.0,
        unit="%",
        required_table_ids=["NG2025_T017"],
        reference_code="print(1.0)",
        uses_admin_mapping=False,
    )
    actions = env.propose_actions(q, (), k=1, temperature=0.0, seed=42)
    obs_fmt = env.execute_action(actions[0])
    assert not obs_fmt.ok
    assert obs_fmt.error == "FORMAT_ERROR"

    obs_bad_args = env.execute_action(
        ToolAction(
            thought="Sai khóa",
            tool_name="run_python",
            tool_args={"script": "print(12 + 3)", "extra_bad_arg": 99},
            raw_text="",
            prompt_tokens=5,
            completion_tokens=5,
            latency_s=0.01,
        )
    )
    assert obs_bad_args.ok
    assert 15.0 in obs_bad_args.computed_values


def test_build_messages_does_not_leak_format_error_sentinel(tmp_path: Path) -> None:
    from veristat.agents.types import ReActStep

    env, _ = _build_test_env(tmp_path, canned_responses={"Dân số": "Not JSON"})
    q = BenchmarkQuestion(
        question_id="HIST_01",
        question="Dân số?",
        split="dev",
        category="growth",
        difficulty="easy",
        answer_type="number",
        ground_truth=1.0,
        unit="%",
        required_table_ids=["NG2025_T017"],
        reference_code="print(1.0)",
        uses_admin_mapping=False,
    )
    action = env.propose_actions(q, (), k=1, temperature=0.0, seed=42)[0]
    obs = env.execute_action(action)
    msgs = env._build_messages(q, (ReActStep(1, action, obs),))
    assistant_msgs = [m["content"] for m in msgs if m["role"] == "assistant"]
    assert len(assistant_msgs) == 1
    assert "_format_error" not in assistant_msgs[0]
    assert "Not JSON" in assistant_msgs[0]


def test_build_messages_caps_total_prompt_chars(tmp_path: Path) -> None:
    from veristat.agents.environment import _MAX_TOTAL_PROMPT_CHARS
    from veristat.agents.types import ReActStep, StepObservation

    env, _ = _build_test_env(tmp_path)
    q = BenchmarkQuestion(
        question_id="CAP_01",
        question="Tính tăng trưởng dân số cả nước?",
        split="dev",
        category="growth",
        difficulty="easy",
        answer_type="number",
        ground_truth=1.0,
        unit="%",
        required_table_ids=["NG2025_T017"],
        reference_code="print(1.0)",
        uses_admin_mapping=False,
    )
    huge_obs = "Số liệu tỉnh thành Việt Nam năm 2024: " + ("abc " * 1250)
    history = tuple(
        ReActStep(
            i,
            ToolAction(f"Bước {i}", "query_table", {"sql": "SELECT 1"}, "", 10, 10, 0.01),
            StepObservation(output=huge_obs, ok=True),
        )
        for i in range(1, 8)
    )
    msgs = env._build_messages(q, history)
    total_chars = sum(len(m["content"]) for m in msgs)
    assert total_chars <= _MAX_TOTAL_PROMPT_CHARS + 500


def test_run_react_gracefully_stops_on_context_length_400(tmp_path: Path) -> None:
    class _OverflowLLM:
        def generate(self, messages, *, temperature=0.0, max_tokens=512, seed=None, logprobs=False):
            raise RuntimeError("VLLMClient fatal HTTP error 400: maximum context length is 8192")

    registry = ToolRegistry()
    registry.register(RunPythonTool())
    env = VeriStatStepEnvironment(llm=_OverflowLLM(), tools=registry)  # type: ignore[arg-type]
    q = BenchmarkQuestion(
        question_id="OVF_01",
        question="Dân số?",
        split="dev",
        category="growth",
        difficulty="easy",
        answer_type="number",
        ground_truth=1.0,
        unit="%",
        required_table_ids=["NG2025_T017"],
        reference_code="print(1.0)",
        uses_admin_mapping=False,
    )
    traj = env.run_react(q, max_steps=4, seed=42)
    assert traj.terminated_reason == "token_budget"
