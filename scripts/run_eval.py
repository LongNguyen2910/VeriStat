"""Run VeriStat evaluation pipeline (CPU mock-demo or Phase 2 offline pool replay).

Usage:
    # CPU dry-run on dev_30 with deterministic mocks:
    python scripts/run_eval.py --mode mock-demo --db data/processed/veristat.db \
        --questions data/benchmark/dev_30.jsonl --out-dir results/mock_demo

    # Phase 2 offline evaluation from Colab JSONL artifacts:
    python scripts/run_eval.py --mode offline-pool --db data/processed/veristat.db \
        --questions data/benchmark/benchmark_400.jsonl --pool results/pool_12_test.jsonl \
        --out-dir results/final
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from veristat.agents.best_of_n import calibrate_verifier_threshold
from veristat.agents.environment import VeriStatStepEnvironment
from veristat.agents.types import (
    FinalAnswer,
    LLMResponse,
    ReActStep,
    StepObservation,
    ToolAction,
    Trajectory,
)
from veristat.data.schema import BenchmarkQuestion
from veristat.eval.metrics import (
    EvalRecord,
    bootstrap_ci,
    build_eval_record,
    build_stratified_subset,
    summarize_records,
)
from veristat.eval.runner import (
    collect_mcts_runs,
    collect_trajectory_pool,
    evaluate_from_pool,
    export_c4_traces,
    load_pool_file,
    load_questions,
    load_table_domain_map,
    read_jsonl,
)
from veristat.llm.base import LLMClient as BaseLLMClient, LLMResponse as BaseLLMResponse
from veristat.llm.cache import SQLiteLLMCache
from veristat.llm.client_adapter import AdaptiveLLMClient
from veristat.llm.vllm_client import VLLMClient, VLLMConfig
from veristat.tools.base import ToolRegistry
from veristat.tools.docs_tool import SearchDocsTool
from veristat.tools.python_tool import RunPythonTool
from veristat.tools.table_tool import QueryTableTool
from veristat.verifier.hybrid import HybridVerifier
from veristat.verifier.tier1_rules import load_valid_table_ids


class _DemoMockLLM:
    """Deterministic local mock LLM used exclusively by `--mode mock-demo`."""

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        seed: int | None = None,
        logprobs: bool = False,
    ) -> LLMResponse:
        text = (
            '{"table_and_geo": 1.0, "formula": 1.0, "unit_and_type": 1.0, '
            '"verdict": "yes", "reason": "mock_demo"}'
        )
        return LLMResponse(
            text=text,
            prompt_tokens=60,
            completion_tokens=24,
            latency_s=0.01,
        )


class _DemoMockEnv:
    """Deterministic local mock `StepEnvironment` for `--mode mock-demo`."""

    def _wrong_answer(self, q: BenchmarkQuestion) -> float | str | list[str]:
        if q.answer_type == "number":
            return float(q.ground_truth) + 50.0  # type: ignore[arg-type]
        if q.answer_type == "entity":
            return "Không xác định"
        return ["Không xác định"]

    def propose_actions(
        self,
        question: BenchmarkQuestion,
        history: tuple[ReActStep, ...],
        *,
        k: int = 1,
        temperature: float = 0.7,
        seed: int | None = None,
    ) -> list[ToolAction]:
        tid = question.required_table_ids[0] if question.required_table_ids else "NG2025_T017"
        if not history:
            return [
                ToolAction(
                    thought="Truy vấn bảng nguồn",
                    tool_name="query_table",
                    tool_args={"sql": f"SELECT * FROM stat_{tid.lower()}", "table_id": tid},
                    raw_text="query_table",
                    prompt_tokens=50,
                    completion_tokens=20,
                    latency_s=0.01,
                )
                for _ in range(min(1, k))
            ]
        if len(history) == 1:
            return [
                ToolAction(
                    thought="Tính kết quả bằng Python",
                    tool_name="run_python",
                    tool_args={"code": question.reference_code, "branch": b},
                    raw_text="run_python",
                    prompt_tokens=45,
                    completion_tokens=25,
                    latency_s=0.01,
                )
                for b in range(k)
            ]
        # Depth >= 2: propose final_answer
        gt = question.ground_truth
        wrong = self._wrong_answer(question)
        actions: list[ToolAction] = []
        for b in range(k):
            is_good = b == 0 or ((seed or 0) + b) % 3 != 0
            ans = gt if is_good else wrong
            actions.append(
                ToolAction(
                    thought="Tổng hợp đáp án",
                    tool_name="final_answer",
                    tool_args={
                        "answer": ans,
                        "unit": question.unit,
                        "cited_tables": list(question.required_table_ids),
                        "computation_code": question.reference_code,
                        "parse_ok": True,
                    },
                    raw_text=f"final_answer:{ans}",
                    prompt_tokens=40,
                    completion_tokens=18,
                    latency_s=0.01,
                )
            )
        return actions

    def execute_action(
        self,
        action: ToolAction,
        history: tuple[ReActStep, ...] = (),
    ) -> StepObservation:
        if action.tool_name == "query_table":
            tid = str(action.tool_args.get("table_id", "NG2025_T017"))
            return StepObservation(
                output=[{"table_id": tid, "ok": True}],
                ok=True,
                queried_tables=(tid,),
                computed_values=(),
                latency_s=0.005,
            )
        if action.tool_name == "run_python":
            return StepObservation(
                output="computed",
                ok=True,
                computed_values=(),
                latency_s=0.005,
            )
        return StepObservation(output=None, ok=True, latency_s=0.001)

    def extract_final_answer(self, action: ToolAction) -> FinalAnswer:
        args = action.tool_args
        return FinalAnswer(
            answer=args.get("answer"),
            unit=str(args.get("unit", "")),
            cited_tables=tuple(args.get("cited_tables", ())),
            computation_code=str(args.get("computation_code", "")),
            parse_ok=bool(args.get("parse_ok", True)),
        )

    def run_react(
        self,
        question: BenchmarkQuestion,
        *,
        temperature: float = 0.0,
        seed: int | None = None,
        max_steps: int = 8,
        max_seconds: float = 60.0,
        max_tokens: int | None = None,
    ) -> Trajectory:
        # ~70% accurate when temperature > 0
        s_val = 0 if seed is None else int(seed)
        is_correct = (s_val % 10) < 7
        ans = question.ground_truth if is_correct else self._wrong_answer(question)
        tids = tuple(question.required_table_ids)

        s0 = ReActStep(
            step_idx=0,
            action=ToolAction(
                thought="Truy vấn dữ liệu",
                tool_name="query_table",
                tool_args={"sql": "SELECT ..."},
                raw_text="query_table",
                prompt_tokens=60,
                completion_tokens=20,
                latency_s=0.01,
            ),
            observation=StepObservation(
                output=[{"ok": True}],
                ok=True,
                queried_tables=tids,
                computed_values=(),
                latency_s=0.005,
            ),
        )
        s1 = ReActStep(
            step_idx=1,
            action=ToolAction(
                thought="Tính bằng Python",
                tool_name="run_python",
                tool_args={"code": question.reference_code},
                raw_text="run_python",
                prompt_tokens=50,
                completion_tokens=25,
                latency_s=0.01,
            ),
            observation=StepObservation(
                output=str(ans),
                ok=True,
                computed_values=(ans,),
                latency_s=0.005,
            ),
        )
        s2 = ReActStep(
            step_idx=2,
            action=ToolAction(
                thought="Trả lời",
                tool_name="final_answer",
                tool_args={"answer": ans},
                raw_text="final_answer",
                prompt_tokens=40,
                completion_tokens=15,
                latency_s=0.01,
            ),
            observation=None,
        )
        return Trajectory(
            question_id=question.question_id,
            steps=(s0, s1, s2),
            final=FinalAnswer(
                answer=ans,
                unit=question.unit,
                cited_tables=tids,
                computation_code=question.reference_code,
                parse_ok=True,
            ),
            terminated_reason="final_answer",
            total_prompt_tokens=150,
            total_completion_tokens=60,
            total_latency_s=0.04,
            seed=seed,
        )


def _summarize_single_file_method(
    jsonl_path: Path,
    *,
    seed: int = 42,
) -> tuple[dict[str, Any], list[EvalRecord]]:
    rows = read_jsonl(jsonl_path)
    records = [EvalRecord.from_dict(r) for r in rows]
    summary = summarize_records(records)
    acc_vals = [1.0 if r.is_correct else 0.0 for r in records]
    tok_vals = [float(r.total_tokens) for r in records]
    summary["accuracy_ci"] = bootstrap_ci(acc_vals, n_resamples=1000, seed=seed)
    summary["tokens_ci"] = bootstrap_ci(tok_vals, n_resamples=1000, seed=seed)
    return summary, records


def run_mock_demo(
    db_path: Path,
    questions_path: Path,
    out_dir: Path,
    *,
    pool_size: int = 12,
    n_values: Sequence[int] = (3, 5, 8),
    seed: int = 42,
) -> dict[str, Any]:
    """Run an end-to-end deterministic CPU dry-run on `dev_30.jsonl`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = load_questions(questions_path)
    domain_map = load_table_domain_map(db_path)
    valid_tables = load_valid_table_ids(db_path)

    mock_llm = _DemoMockLLM()
    mock_env = _DemoMockEnv()
    verifier = HybridVerifier(mock_llm, valid_tables)

    # 1. Pool collection (checkpointed)
    pool_path = out_dir / "pool_12_dev.jsonl"
    collect_trajectory_pool(
        mock_env, verifier, questions, pool_path, pool_size=pool_size, seed=seed
    )
    trajs_by_q, vers_by_q = load_pool_file(pool_path)
    cal = calibrate_verifier_threshold(
        trajs_by_q, vers_by_q, questions, seed=seed
    )
    tau_star = float(cal["best_tau"])

    # 2. Offline 5-seed evaluation over pool
    pool_eval = evaluate_from_pool(
        pool_path,
        questions,
        domain_map,
        seeds=tuple(seed + i for i in range(5)),
        n_values=n_values,
        tau=tau_star,
    )

    # 3. Single prompt baseline (mocked)
    single_records: list[EvalRecord] = []
    for q_idx, q in enumerate(questions):
        pred = q.ground_truth if (q_idx % 2 == 0) else None
        single_records.append(
            build_eval_record(
                q,
                "single_prompt",
                None,
                pred,
                domain_map,
                prompt_tokens=90,
                completion_tokens=30,
                verifier_tokens=0,
                latency_s=0.02,
            )
        )
    single_summary = summarize_records(single_records)
    single_summary["accuracy_ci"] = bootstrap_ci(
        [1.0 if r.is_correct else 0.0 for r in single_records], seed=seed
    )

    # 4. MCTS mock run (note mock_env keeps run_python computed_values empty,
    #    so adapt run_python observation inside mock_env for clean MCTS demo)
    class _MCTSDemoEnv(_DemoMockEnv):
        def execute_action(self, action: ToolAction, history: tuple[ReActStep, ...] = ()) -> StepObservation:
            obs = super().execute_action(action, history)
            if action.tool_name == "run_python":
                # Expose gt computed value matching reference_code for Tier 1 grounding
                for q in questions:
                    if q.reference_code == action.tool_args.get("code"):
                        return StepObservation(
                            output=str(q.ground_truth),
                            ok=True,
                            computed_values=(q.ground_truth,),
                            latency_s=0.005,
                        )
            return obs

    mcts_env = _MCTSDemoEnv()
    mcts_methods: dict[str, Any] = {}
    mcts_records_for_c4: list[EvalRecord] = []
    for label, budget in (("mcts_low", 300), ("mcts_mid", 600), ("mcts_high", 1000)):
        mcts_path = out_dir / f"{label}_dev.jsonl"
        collect_mcts_runs(
            mcts_env,
            verifier,
            questions,
            domain_map,
            mcts_path,
            method_name=label,
            max_iterations=8,
            max_depth=4,
            branching_factor=2,
            token_budget=budget,
            seed=seed,
        )
        m_sum, m_recs = _summarize_single_file_method(mcts_path, seed=seed)
        mcts_methods[label] = m_sum
        if label == "mcts_high":
            mcts_records_for_c4.extend(m_recs)

    methods: dict[str, Any] = {"single_prompt": single_summary}
    methods.update(pool_eval["methods"])
    methods.update(mcts_methods)

    all_c4_records = list(pool_eval["representative_records"]) + mcts_records_for_c4
    traces_path = out_dir / "eval_traces.jsonl"
    export_c4_traces(all_c4_records, traces_path)

    summary_payload = {
        "mode": "mock-demo",
        "n_questions": len(questions),
        "dev_calibration": cal,
        "verifier_diagnostics": pool_eval["verifier_diagnostics"],
        "methods": methods,
    }
    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary_payload


def run_offline_pool(
    db_path: Path,
    questions_path: Path,
    pool_path: Path,
    out_dir: Path,
    *,
    dev_questions_path: Path | None = None,
    dev_pool_path: Path | None = None,
    single_path: Path | None = None,
    mcts_specs: Sequence[str] = (),
    tau: float = 0.6,
    n_values: Sequence[int] = (3, 5, 8),
    seed: int = 42,
) -> dict[str, Any]:
    """Run Phase 2 offline evaluation over pre-collected Colab JSONL artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = load_questions(questions_path)
    domain_map = load_table_domain_map(db_path)

    dev_cal: dict[str, Any] | None = None
    effective_tau = tau
    if dev_pool_path is not None and dev_questions_path is not None:
        dev_qs = load_questions(dev_questions_path)
        d_trajs, d_vers = load_pool_file(dev_pool_path)
        dev_cal = calibrate_verifier_threshold(d_trajs, d_vers, dev_qs, seed=seed)
        effective_tau = float(dev_cal["best_tau"])

    pool_eval = evaluate_from_pool(
        pool_path,
        questions,
        domain_map,
        seeds=tuple(seed + i for i in range(5)),
        n_values=n_values,
        tau=effective_tau,
    )

    methods: dict[str, Any] = {}
    all_c4_records = list(pool_eval["representative_records"])

    if single_path is not None and single_path.exists():
        s_sum, s_recs = _summarize_single_file_method(single_path, seed=seed)
        methods["single_prompt"] = s_sum
        all_c4_records.extend(s_recs)

    methods.update(pool_eval["methods"])

    for spec in mcts_specs:
        if "=" not in spec:
            raise ValueError(f"Expected --mcts name=path, got {spec!r}")
        name, raw_p = spec.split("=", 1)
        m_sum, m_recs = _summarize_single_file_method(Path(raw_p), seed=seed)
        methods[name.strip()] = m_sum
        all_c4_records.extend(m_recs)

    export_c4_traces(all_c4_records, out_dir / "eval_traces.jsonl")
    summary_payload = {
        "mode": "offline-pool",
        "n_questions": len(questions),
        "tau_used": effective_tau,
        "dev_calibration": dev_cal,
        "verifier_diagnostics": pool_eval["verifier_diagnostics"],
        "methods": methods,
    }
    (out_dir / "eval_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary_payload


class _MockLiveBackend(BaseLLMClient):
    """Deterministic local backend for CPU smoke tests of live collection modes."""

    def generate(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        seed: int | None = None,
        max_tokens: int = 1024,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> BaseLLMResponse:
        full_text = "\n".join(str(m.get("content", "")) for m in messages)
        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = str(m.get("content", ""))
                break

        if "Chấm 3 tiêu chí" in full_text:
            text = (
                '{"table_and_geo": 1.0, "formula": 1.0, "unit_and_type": 1.0, '
                '"verdict": "yes", "reason": "mock_live"}'
            )
        elif "Observation:" not in last_user:
            text = json.dumps(
                {
                    "thought": "Tìm bảng số liệu liên quan.",
                    "action": "search_docs",
                    "action_input": {"query": "dân số trung bình"},
                },
                ensure_ascii=False,
            )
        elif "### 1. Bảng [" in last_user:
            text = json.dumps(
                {
                    "thought": "Truy vấn bảng NG2025_T017.",
                    "action": "query_table",
                    "action_input": {
                        "sql": "SELECT nam, gia_tri FROM stat_ng2025_t017 WHERE geo_level='country' LIMIT 2"
                    },
                },
                ensure_ascii=False,
            )
        elif "Metadata đơn vị:" in last_user:
            text = json.dumps(
                {
                    "thought": "Tính kết quả bằng Python.",
                    "action": "run_python",
                    "action_input": {"code": "print(100.0)"},
                },
                ensure_ascii=False,
            )
        else:
            text = json.dumps(
                {
                    "thought": "Đưa ra đáp án cuối.",
                    "action": "finish",
                    "action_input": {
                        "answer": 100.0,
                        "unit": "%",
                        "cited_tables": ["NG2025_T017"],
                        "computation_code": "print(100.0)",
                    },
                },
                ensure_ascii=False,
            )
        return BaseLLMResponse(
            text=text,
            prompt_tokens=60,
            completion_tokens=24,
            finish_reason="stop",
            model="mock-live-qwen-7b",
            metadata={"latency": 0.01},
        )


def _check_vllm_server(base_url: str, timeout: float = 3.0) -> bool:
    try:
        url = f"{base_url.rstrip('/')}/models"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status in (200, 404, 405)
    except Exception:
        return False


def _build_live_env_and_verifier(
    db_path: Path,
    *,
    vllm_url: str,
    model: str,
    cache_db: str | None,
    mock_live: bool = False,
) -> tuple[VeriStatStepEnvironment, HybridVerifier]:
    registry = ToolRegistry()
    registry.register(QueryTableTool(db_path=db_path))
    registry.register(SearchDocsTool(db_path=db_path))
    registry.register(RunPythonTool())

    if mock_live:
        backend: BaseLLMClient = _MockLiveBackend()
    else:
        if not _check_vllm_server(vllm_url):
            raise RuntimeError(
                f"Cannot reach vLLM server at {vllm_url}. "
                "Start vLLM first or pass --mock-live for a CPU smoke test."
            )
        backend = VLLMClient(config=VLLMConfig(base_url=vllm_url, model=model))

    cache = SQLiteLLMCache(cache_db) if cache_db else None
    adaptive_llm = AdaptiveLLMClient(backend_client=backend, cache=cache, model_name=model)
    env = VeriStatStepEnvironment(llm=adaptive_llm, tools=registry)
    verifier = HybridVerifier.from_db(llm=adaptive_llm, db_path=db_path)
    return env, verifier


def run_collect_pool_mode(
    db_path: Path,
    questions_path: Path,
    pool_out: Path,
    *,
    vllm_url: str,
    model: str,
    cache_db: str | None,
    pool_size: int = 12,
    temperature: float = 0.7,
    max_steps: int = 8,
    max_seconds: float = 60.0,
    max_workers: int = 1,
    seed: int = 42,
    mock_live: bool = False,
) -> dict[str, Any]:
    """Collect real ReAct trajectory + HybridVerifier pool via vLLM (or --mock-live)."""
    questions = load_questions(questions_path)
    env, verifier = _build_live_env_and_verifier(
        db_path,
        vllm_url=vllm_url,
        model=model,
        cache_db=cache_db,
        mock_live=mock_live,
    )
    processed = collect_trajectory_pool(
        env,
        verifier,
        questions,
        pool_out,
        pool_size=pool_size,
        temperature=temperature,
        seed=seed,
        max_steps=max_steps,
        max_seconds=max_seconds,
        max_workers=max_workers,
    )
    return {
        "mode": "collect-pool",
        "n_questions": len(questions),
        "newly_processed": processed,
        "pool_out": str(pool_out),
        "methods": {f"pool_n{pool_size}": {"count": len(questions)}},
    }


def run_calibrate_dev_mode(
    db_path: Path,
    dev_questions_path: Path,
    dev_pool_path: Path,
    out_dir: Path,
    *,
    n_values: Sequence[int] = (3, 5, 8),
    seed: int = 42,
) -> dict[str, Any]:
    """Calibrate HybridVerifier threshold tau and derive matched MCTS token budgets on dev_30."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_qs = load_questions(dev_questions_path)
    domain_map = load_table_domain_map(db_path)
    trajs_by_q, vers_by_q = load_pool_file(dev_pool_path)
    cal = calibrate_verifier_threshold(trajs_by_q, vers_by_q, dev_qs, seed=seed)
    best_tau = float(cal["best_tau"])

    dev_eval = evaluate_from_pool(
        dev_pool_path,
        dev_qs,
        domain_map,
        seeds=tuple(seed + i for i in range(5)),
        n_values=n_values,
        tau=best_tau,
    )
    methods = dev_eval["methods"]

    def _mean_tokens(key: str, fallback: int) -> int:
        m = methods.get(key, {})
        tok_entry = m.get("avg_total_tokens")
        val = float(tok_entry["mean"]) if isinstance(tok_entry, dict) else float(tok_entry or 0.0)
        return max(100, int(round(val))) if val > 0 else fallback

    budgets = {
        "mcts_low": _mean_tokens("bon_argmax_n3", 2500),
        "mcts_mid": _mean_tokens("bon_argmax_n5", 4500),
        "mcts_high": _mean_tokens("bon_argmax_n8", 7500),
    }

    payload = {
        "mode": "calibrate-dev",
        "n_questions": len(dev_qs),
        "best_tau": best_tau,
        "calibration": cal,
        "verifier_diagnostics": dev_eval["verifier_diagnostics"],
        "recommended_mcts_budgets": budgets,
        "methods": methods,
    }
    (out_dir / "dev_calibration.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def run_collect_mcts_mode(
    db_path: Path,
    questions_path: Path,
    out_jsonl: Path,
    *,
    vllm_url: str,
    model: str,
    cache_db: str | None,
    method_name: str = "mcts",
    max_iterations: int = 12,
    max_depth: int = 6,
    branching_factor: int = 2,
    token_budget: int | None = None,
    subset_size: int = 0,
    max_workers: int = 1,
    seed: int = 42,
    mock_live: bool = False,
) -> dict[str, Any]:
    """Run checkpointed MCTS-UCT evaluation via vLLM (or --mock-live)."""
    questions = load_questions(questions_path)
    domain_map = load_table_domain_map(db_path)
    if subset_size > 0 and subset_size < len(questions):
        questions = build_stratified_subset(questions, domain_map, n=subset_size, seed=seed)

    env, verifier = _build_live_env_and_verifier(
        db_path,
        vllm_url=vllm_url,
        model=model,
        cache_db=cache_db,
        mock_live=mock_live,
    )
    processed = collect_mcts_runs(
        env,
        verifier,
        questions,
        domain_map,
        out_jsonl,
        method_name=method_name,
        max_iterations=max_iterations,
        max_depth=max_depth,
        branching_factor=branching_factor,
        token_budget=token_budget,
        seed=seed,
        max_workers=max_workers,
    )
    summary, _ = _summarize_single_file_method(out_jsonl, seed=seed)
    return {
        "mode": "collect-mcts",
        "n_questions": len(questions),
        "newly_processed": processed,
        "out_jsonl": str(out_jsonl),
        "methods": {method_name: summary},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="VeriStat Evaluation Runner (A.4)")
    parser.add_argument(
        "--mode",
        choices=("mock-demo", "offline-pool", "collect-pool", "calibrate-dev", "collect-mcts"),
        required=True,
    )
    parser.add_argument("--db", type=Path, default=Path("data/processed/veristat.db"))
    parser.add_argument(
        "--questions", type=Path, default=Path("data/benchmark/dev_30.jsonl")
    )
    parser.add_argument("--pool", type=Path, default=None)
    parser.add_argument("--dev-questions", type=Path, default=None)
    parser.add_argument("--dev-pool", type=Path, default=None)
    parser.add_argument("--single", type=Path, default=None)
    parser.add_argument(
        "--mcts",
        action="append",
        default=[],
        help="MCTS checkpoint JSONL in name=path format (repeatable)",
    )
    parser.add_argument("--tau", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("results/eval"))
    parser.add_argument("--out-jsonl", type=Path, default=None)
    parser.add_argument("--vllm-url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--cache-db", type=str, default="data/processed/llm_cache.db")
    parser.add_argument("--pool-size", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-seconds", type=float, default=60.0)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--mcts-label", type=str, default="mcts")
    parser.add_argument("--max-iterations", type=int, default=12)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--branching-factor", type=int, default=2)
    parser.add_argument("--token-budget", type=int, default=None)
    parser.add_argument("--subset-size", type=int, default=0)
    parser.add_argument("--mock-live", action="store_true")
    args = parser.parse_args()

    if args.mode == "mock-demo":
        summary = run_mock_demo(
            args.db, args.questions, args.out_dir, seed=args.seed
        )
    elif args.mode == "offline-pool":
        if args.pool is None:
            parser.error("--pool is required in offline-pool mode")
        summary = run_offline_pool(
            args.db,
            args.questions,
            args.pool,
            args.out_dir,
            dev_questions_path=args.dev_questions,
            dev_pool_path=args.dev_pool,
            single_path=args.single,
            mcts_specs=args.mcts,
            tau=args.tau,
            seed=args.seed,
        )
    elif args.mode == "collect-pool":
        pool_out = args.pool or (args.out_dir / "pool.jsonl")
        summary = run_collect_pool_mode(
            args.db,
            args.questions,
            pool_out,
            vllm_url=args.vllm_url,
            model=args.model,
            cache_db=args.cache_db or None,
            pool_size=args.pool_size,
            temperature=args.temperature,
            max_steps=args.max_steps,
            max_seconds=args.max_seconds,
            max_workers=args.max_workers,
            seed=args.seed,
            mock_live=args.mock_live,
        )
    elif args.mode == "calibrate-dev":
        dev_qs = args.dev_questions or args.questions
        dev_pool = args.dev_pool or args.pool
        if dev_pool is None:
            parser.error("--dev-pool or --pool is required in calibrate-dev mode")
        summary = run_calibrate_dev_mode(
            args.db,
            dev_qs,
            dev_pool,
            args.out_dir,
            seed=args.seed,
        )
    else:  # collect-mcts
        out_jsonl = args.out_jsonl or (args.out_dir / f"{args.mcts_label}.jsonl")
        summary = run_collect_mcts_mode(
            args.db,
            args.questions,
            out_jsonl,
            vllm_url=args.vllm_url,
            model=args.model,
            cache_db=args.cache_db or None,
            method_name=args.mcts_label,
            max_iterations=args.max_iterations,
            max_depth=args.max_depth,
            branching_factor=args.branching_factor,
            token_budget=args.token_budget,
            subset_size=args.subset_size,
            max_workers=args.max_workers,
            seed=args.seed,
            mock_live=args.mock_live,
        )
    print(
        json.dumps(
            {
                "mode": summary["mode"],
                "n_questions": summary["n_questions"],
                "methods": sorted(summary["methods"].keys()),
                "out_dir": str(args.out_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
