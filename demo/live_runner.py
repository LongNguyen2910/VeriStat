"""Safe wrappers around VeriStat tools, sandbox, DB, and live/mock agents for the demo UI."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from veristat.agents.best_of_n import run_best_of_n
from veristat.agents.environment import VeriStatStepEnvironment
from veristat.agents.sc import run_self_consistency
from veristat.agents.types import ReActStep, Trajectory
from veristat.data.benchmark_gen import execute_reference_code
from veristat.data.schema import AnswerType, BenchmarkQuestion
from veristat.llm.base import LLMClient as BaseLLMClient
from veristat.llm.base import LLMResponse
from veristat.llm.client_adapter import AdaptiveLLMClient
from veristat.llm.mock_client import MockLLMClient
from veristat.llm.vllm_client import VLLMClient, VLLMConfig
from veristat.tools.base import ToolRegistry
from veristat.tools.docs_tool import SearchDocsTool
from veristat.tools.python_tool import RunPythonTool
from veristat.tools.table_tool import QueryTableTool
from veristat.verifier.hybrid import HybridVerifier

from demo.data_loader import DEFAULT_DB_PATH


class AuthOpenAICompatClient(BaseLLMClient):
    """OpenAI-compatible client supporting optional Bearer auth for external endpoints."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout_seconds: float = 90.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key.strip()
        self.timeout_seconds = timeout_seconds

    def generate(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        seed: int | None = None,
        max_tokens: int = 1024,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        endpoint = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed
        if tools:
            payload["tools"] = tools
        for k, v in kwargs.items():
            if v is not None:
                payload[k] = v

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"HTTP {exc.code}: {body[:300]}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Connection error: {exc.reason}") from exc

        choice = data["choices"][0]
        usage = data.get("usage", {})
        return LLMResponse(
            text=choice["message"].get("content") or "",
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            finish_reason=str(choice.get("finish_reason", "stop")),
            model=str(data.get("model", self.model)),
            request_id=data.get("id"),
            metadata={"latency": time.perf_counter() - t0},
        )


def build_demo_mock_client() -> MockLLMClient:
    """Deterministic 4-step MockLLM running real SearchDocs/QueryTable/RunPython offline."""
    canned = {
        "Chấm 3 tiêu chí": json.dumps(
            {
                "table_and_geo": 1,
                "formula": 1,
                "unit_and_type": 1,
                "verdict": "yes",
                "reason": "Đúng bảng NG2025_T017, đúng công thức tăng trưởng và đơn vị %.",
            },
            ensure_ascii=False,
        ),
        "GROWTH=": json.dumps(
            {
                "thought": "Sandbox tính ra tốc độ tăng trưởng là 3.8543%. Đưa ra đáp số và trích dẫn bảng NG2025_T017.",
                "action": "final_answer",
                "action_input": {
                    "value": 3.854269,
                    "answer_type": "number",
                    "unit": "%",
                    "cited_tables": ["NG2025_T017"],
                    "computation_code": "v20 = 97582.7\nv24 = 101343.8\ngrowth = ((v24 - v20) / v20) * 100\nprint(f'GROWTH={growth:.6f}')\nround(growth, 6)",
                },
            },
            ensure_ascii=False,
        ),
        "101343.8": json.dumps(
            {
                "thought": "Đã có số liệu Cả nước năm 2020 (97582.7) và 2024 (101343.8). Dùng sandbox tính tăng trưởng.",
                "action": "run_python",
                "action_input": {
                    "code": "v20 = 97582.7\nv24 = 101343.8\ngrowth = ((v24 - v20) / v20) * 100\nprint(f'GROWTH={growth:.6f}')\nround(growth, 6)"
                },
            },
            ensure_ascii=False,
        ),
        "NG2025_T017": json.dumps(
            {
                "thought": "Tìm thấy bảng NG2025_T017 (Dân số trung bình). Truy vấn số liệu cả nước năm 2020 và 2024.",
                "action": "query_table",
                "action_input": {
                    "sql": "SELECT nam, gia_tri FROM stat_ng2025_t017 WHERE geo_level = 'country' AND nam IN (2020, 2024) ORDER BY nam ASC"
                },
            },
            ensure_ascii=False,
        ),
        "Câu hỏi:": json.dumps(
            {
                "thought": "Tìm kiếm bảng thống kê phù hợp trong Niên giám thống kê 2025.",
                "action": "search_docs",
                "action_input": {"query": "dân số trung bình", "top_k": 5},
            },
            ensure_ascii=False,
        ),
    }
    return MockLLMClient(canned_responses=canned)


def check_endpoint_health(
    base_url: str,
    api_key: str = "",
    timeout_s: float = 3.0,
) -> tuple[bool, str]:
    """Probe `<base_url>/models` to check if vLLM / OpenAI-compat endpoint is reachable."""
    url = f"{base_url.rstrip('/')}/models"
    headers = {}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            models = [m.get("id", "") for m in data.get("data", []) if isinstance(m, dict)]
            preview = ", ".join(models[:5]) if models else "OK"
            return True, f"Kết nối thành công ({resp.status}): {preview}"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}: {exc.reason}"
    except Exception as exc:
        return False, f"Không kết nối được ({exc})"


def run_sandbox_snippet(code: str) -> dict[str, Any]:
    """Execute Python snippet inside VeriStat's 3-layer isolated sandbox."""
    res = RunPythonTool().execute(code=code)
    return {
        "ok": bool(res.success),
        "output": res.output,
        "error": res.error,
        "error_type": res.error_type,
        "safety_violation": res.error_type in ("AST_FORBIDDEN", "SECURITY_VIOLATION", "RESOURCE_LIMIT"),
    }


def run_readonly_sql(sql: str, db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Execute SQL inside VeriStat's strict read-only QueryTableTool."""
    res = QueryTableTool(db_path=str(db_path)).execute(sql=sql)
    return {
        "ok": bool(res.success),
        "output": res.output,
        "error": res.error,
        "error_type": res.error_type,
        "metadata": res.metadata,
    }


def run_fts_search(
    query: str,
    db_path: Path = DEFAULT_DB_PATH,
    top_k: int = 5,
) -> dict[str, Any]:
    """Run FTS5/BM25 metadata search via SearchDocsTool."""
    res = SearchDocsTool(db_path=str(db_path)).execute(query=query, top_k=top_k)
    return {
        "ok": bool(res.success),
        "output": res.output,
        "error": res.error,
        "metadata": res.metadata,
    }


def run_benchmark_reference(code: str, db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Re-execute a benchmark item's independent `reference_code` against read-only DB."""
    try:
        value = execute_reference_code(db_path, code)
        return {"ok": True, "value": value, "error": None}
    except Exception as exc:
        return {"ok": False, "value": None, "error": str(exc)}


def _serialize_steps(steps: tuple[ReActStep, ...]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for s in steps:
        obs = s.observation
        out.append(
            {
                "step_idx": s.step_idx,
                "thought": s.action.thought,
                "tool_name": s.action.tool_name,
                "tool_args": s.action.tool_args,
                "ok": obs.ok if obs is not None else True,
                "error": obs.error if obs is not None else None,
                "safety_violation": obs.safety_violation if obs is not None else False,
                "output": str(obs.output) if obs is not None and obs.output is not None else "",
                "queried_tables": list(obs.queried_tables) if obs is not None else [],
            }
        )
    return out


def _trajectory_summary(
    traj: Trajectory | None,
    *,
    method_label: str,
    answer_override: Any = None,
    total_tokens_override: int | None = None,
    latency_override: float | None = None,
    calls_used: int = 1,
    calls_saved: int = 0,
    early_stopped: bool = False,
    verifier_score: float | None = None,
    tier1_passed: bool | None = None,
    tier1_reasons: list[str] | None = None,
) -> dict[str, Any]:
    final = traj.final if traj is not None else None
    ans = answer_override if answer_override is not None else (final.answer if final else None)
    return {
        "method": method_label,
        "answer": ans,
        "unit": final.unit if final else "",
        "cited_tables": list(final.cited_tables) if final else [],
        "computation_code": final.computation_code if final else "",
        "terminated_reason": traj.terminated_reason if traj else "error",
        "safety_violation": traj.has_safety_violation if traj else False,
        "total_tokens": total_tokens_override if total_tokens_override is not None else (traj.total_tokens if traj else 0),
        "latency_s": latency_override if latency_override is not None else (traj.total_latency_s if traj else 0.0),
        "calls_used": calls_used,
        "calls_saved": calls_saved,
        "early_stopped": early_stopped,
        "verifier_score": verifier_score,
        "tier1_passed": tier1_passed,
        "tier1_reasons": tier1_reasons or [],
        "steps": _serialize_steps(traj.steps) if traj is not None else [],
    }


def run_live_query(
    question_text: str,
    *,
    method: str = "react",
    backend_mode: str = "mock",
    base_url: str = "http://localhost:8000/v1",
    model_name: str = "Qwen/Qwen2.5-7B-Instruct-AWQ",
    api_key: str = "",
    answer_type: AnswerType = "number",
    n: int = 3,
    max_steps: int = 6,
    temperature: float = 0.0,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Run VeriStat agent live on a custom question using Mock or OpenAI-compatible API."""
    registry = ToolRegistry()
    registry.register(QueryTableTool(db_path=str(db_path)))
    registry.register(SearchDocsTool(db_path=str(db_path)))
    registry.register(RunPythonTool())

    if backend_mode == "mock":
        raw_client: BaseLLMClient = build_demo_mock_client()
        effective_model = "mock-veristat"
    elif api_key.strip():
        raw_client = AuthOpenAICompatClient(
            base_url=base_url,
            model=model_name,
            api_key=api_key,
            timeout_seconds=90.0,
        )
        effective_model = model_name
    else:
        raw_client = VLLMClient(
            VLLMConfig(
                base_url=base_url,
                model=model_name,
                timeout_seconds=90.0,
                max_retries=2,
            )
        )
        effective_model = model_name

    typed_llm = AdaptiveLLMClient(raw_client, cache=None, model_name=effective_model)
    env = VeriStatStepEnvironment(typed_llm, registry)
    question = BenchmarkQuestion(
        question_id="DEMO_LIVE_001",
        question=question_text,
        split="test",
        category="growth",
        difficulty="medium",
        answer_type=answer_type,
        ground_truth=0.0 if answer_type == "number" else "",
        unit="",
        required_table_ids=[],
        reference_code="",
        uses_admin_mapping=False,
    )

    if method == "react":
        traj = env.run_react(
            question,
            temperature=temperature,
            seed=42,
            max_steps=max_steps,
            max_seconds=90.0,
        )
        return _trajectory_summary(traj, method_label="ReAct (n=1)")

    if method in ("sc", "sc_early"):
        early = method == "sc_early"
        eff_temp = temperature if backend_mode == "mock" else max(temperature, 0.7)
        res = run_self_consistency(
            env,
            question,
            n=n,
            temperature=eff_temp,
            early_stop=early,
            seed=42,
            max_steps=max_steps,
            max_seconds=90.0,
        )
        return _trajectory_summary(
            res.selected_trajectory,
            method_label=f"SC{' Dừng sớm B.5' if early else ''} (n={n})",
            answer_override=res.answer,
            total_tokens_override=res.total_tokens,
            latency_override=res.total_latency_s,
            calls_used=res.calls_used,
            calls_saved=res.calls_saved,
            early_stopped=res.early_stopped,
        )

    if method == "bon":
        eff_temp = temperature if backend_mode == "mock" else max(temperature, 0.7)
        verifier = HybridVerifier.from_db(typed_llm, db_path)
        res = run_best_of_n(
            env,
            verifier,
            question,
            n=n,
            temperature=eff_temp,
            tau=0.85,
            seed=42,
            max_steps=max_steps,
            max_seconds=90.0,
        )
        sel_ver = (
            res.verifications[res.selected_index]
            if res.selected_index is not None and res.selected_index < len(res.verifications)
            else None
        )
        return _trajectory_summary(
            res.selected_trajectory,
            method_label=f"Best-of-{n} + Hybrid Verifier",
            answer_override=res.answer,
            total_tokens_override=res.total_tokens,
            latency_override=res.total_latency_s,
            calls_used=n,
            verifier_score=res.best_score,
            tier1_passed=sel_ver.tier1_passed if sel_ver else None,
            tier1_reasons=list(sel_ver.tier1_reasons) if sel_ver else [],
        )

    raise ValueError(f"Unsupported demo method: {method!r}")
