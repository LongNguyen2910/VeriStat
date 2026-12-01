"""Concrete implementation of `StepEnvironment` integrating Khoa's ToolRegistry
and ReAct loop with Sơn's MCTS, Self-Consistency, and Best-of-n contracts.
"""

from __future__ import annotations

import ast
import csv
import io
import json
import re
import time
from typing import Any

from veristat.agents.contracts import AgentAction
from veristat.agents.parser import parse_agent_action
from veristat.agents.prompts import build_system_prompt
from veristat.agents.types import (
    FinalAnswer,
    LLMClient,
    ReActStep,
    StepEnvironment,
    StepObservation,
    TerminatedReason,
    ToolAction,
    ToolName,
    Trajectory,
    _normalize_final_answer_value,
)
from veristat.data.schema import BenchmarkQuestion
from veristat.tools.base import ToolRegistry


_MAX_HISTORY_OBS_CHARS = 2200
_MAX_TOTAL_PROMPT_CHARS = 10500
_TABLE_ID_RE = re.compile(r"\b(NG\d{4}_T\d+|B\d{4}_S\d+|T\d{2}(?:_\d{4}_B\d+)?)\b", re.IGNORECASE)


def _truncate_obs_text(text: str, max_chars: int = _MAX_HISTORY_OBS_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    if max_chars <= 80:
        return text[:max_chars]
    tail = min(180, max(30, max_chars // 4))
    head = max(20, max_chars - tail - 36)
    return text[:head] + "\n... [đã rút gọn quan sát] ...\n" + text[-tail:]


def _extract_tool_kwargs(tool_name: str, raw_args: dict[str, Any]) -> dict[str, Any]:
    """Normalize common LLM parameter-name slips without hiding bad types."""
    args = dict(raw_args) if isinstance(raw_args, dict) else {}
    if tool_name == "run_python":
        if "code" not in args:
            for alias in ("script", "python_code", "python", "raw_input"):
                if alias in args and isinstance(args[alias], str):
                    args["code"] = args.pop(alias)
                    break
        allowed = {"code"}
        return {k: v for k, v in args.items() if k in allowed}
    if tool_name == "query_table":
        if "sql" not in args:
            for alias in ("query", "sql_query", "raw_input"):
                if alias in args and isinstance(args[alias], str):
                    args["sql"] = args.pop(alias)
                    break
        allowed = {"sql"}
        return {k: v for k, v in args.items() if k in allowed}
    if tool_name == "search_docs":
        if "query" not in args:
            for alias in ("keywords", "keyword", "term", "raw_input"):
                if alias in args and isinstance(args[alias], str):
                    args["query"] = args.pop(alias)
                    break
        allowed = {"query", "top_k"}
        return {k: v for k, v in args.items() if k in allowed}
    return args


class VeriStatStepEnvironment:
    """Production StepEnvironment wrapping ToolRegistry (QueryTable, SearchDocs, RunPython)
    and typed LLMClient for ReAct, Self-Consistency, Best-of-n, and MCTS."""

    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry,
        *,
        system_prompt: str | None = None,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.system_prompt = system_prompt or build_system_prompt(self.tools.get_schemas())

    def _build_messages(
        self,
        question: BenchmarkQuestion,
        history: tuple[ReActStep, ...],
    ) -> list[dict[str, str]]:
        messages = [{"role": "system", "content": self.system_prompt}]
        domain_val = getattr(question, "domain", getattr(question, "category", "thống kê"))
        user_msg = (
            f"Câu hỏi: {question.question}\n"
            f"[Siêu dữ liệu: ID={question.question_id}, Lĩnh vực={domain_val}, "
            f"Kiểu đáp số={question.answer_type}, Đơn vị kỳ vọng={question.unit}]"
        )
        messages.append({"role": "user", "content": user_msg})

        for step in history:
            if isinstance(step.action.tool_args, dict) and (
                "_format_error" in step.action.tool_args
                or "_unknown_tool" in step.action.tool_args
            ):
                assistant_content = step.action.raw_text[:800] or step.action.thought
            else:
                assistant_content = json.dumps(
                    {
                        "thought": step.action.thought,
                        "action": step.action.tool_name,
                        "action_input": step.action.tool_args,
                    },
                    ensure_ascii=False,
                )
            messages.append({"role": "assistant", "content": assistant_content})
            obs_raw = step.observation.output if step.observation else ""
            obs_text = _truncate_obs_text(obs_raw if isinstance(obs_raw, str) else str(obs_raw))
            messages.append({"role": "user", "content": f"Observation: {obs_text}"})

        # Enforce total prompt character budget so Vietnamese text stays safely within T4 8192-token limit
        def _total_chars(msgs: list[dict[str, str]]) -> int:
            return sum(len(m.get("content", "")) for m in msgs)

        # Indices of observation messages (user turns at index 3, 5, ..., leaving system[0] and question[1])
        obs_indices = [i for i in range(3, len(messages), 2)]
        asst_indices = [i for i in range(2, len(messages), 2)]

        # Phase 1: compress older observations (preserve most recent obs last)
        for cap in (600, 280):
            if _total_chars(messages) <= _MAX_TOTAL_PROMPT_CHARS:
                break
            for idx in obs_indices[:-1]:
                messages[idx]["content"] = "Observation: " + _truncate_obs_text(
                    messages[idx]["content"].removeprefix("Observation: "), cap
                )
                if _total_chars(messages) <= _MAX_TOTAL_PROMPT_CHARS:
                    break

        # Phase 2: compress older assistant turns if still over budget
        if _total_chars(messages) > _MAX_TOTAL_PROMPT_CHARS:
            for idx in asst_indices[:-1]:
                content = messages[idx]["content"]
                if len(content) > 400:
                    messages[idx]["content"] = content[:360] + "... [rút gọn]"
                if _total_chars(messages) <= _MAX_TOTAL_PROMPT_CHARS:
                    break

        # Phase 3: trim even the latest observation if a giant output pushed total chars over budget
        if _total_chars(messages) > _MAX_TOTAL_PROMPT_CHARS and obs_indices:
            last_idx = obs_indices[-1]
            excess = _total_chars(messages) - _MAX_TOTAL_PROMPT_CHARS
            cur = messages[last_idx]["content"].removeprefix("Observation: ")
            target_len = max(160, len(cur) - excess - 20)
            messages[last_idx]["content"] = "Observation: " + _truncate_obs_text(cur, target_len)

        return messages

    def propose_actions(
        self,
        question: BenchmarkQuestion,
        history: tuple[ReActStep, ...],
        *,
        k: int = 1,
        temperature: float = 0.7,
        seed: int | None = None,
    ) -> list[ToolAction]:
        """Propose k candidate actions from the current trajectory state."""
        messages = self._build_messages(question, history)
        total_chars = sum(len(m.get("content", "")) for m in messages)
        est_tokens = max(1, total_chars // 2)
        req_max_tokens = min(1024, max(256, 7900 - est_tokens))
        actions: list[ToolAction] = []

        for i in range(max(1, k)):
            step_seed = (seed + i * 17) if seed is not None else None
            resp = self.llm.generate(
                messages,
                temperature=temperature,
                seed=step_seed,
                max_tokens=req_max_tokens,
            )

            parsed: AgentAction = parse_agent_action(resp.text)
            if parsed.is_finish:
                tool_name: ToolName = "final_answer"
                tool_args = parsed.final_answer or {}
                thought = "Tổng hợp kết quả và đưa ra đáp số cuối cùng."
            elif parsed.tool_call is not None:
                raw_name = parsed.tool_call.tool_name
                if raw_name in ("search_docs", "query_table", "run_python", "final_answer"):
                    tool_name = raw_name  # type: ignore[assignment]
                    tool_args = {
                        k: v
                        for k, v in parsed.tool_call.tool_input.items()
                        if not str(k).startswith("_")
                    }
                    thought = parsed.tool_call.raw_thought or "Thực thi công cụ phân tích."
                else:
                    tool_name = "search_docs"
                    tool_args = {"_unknown_tool": raw_name}
                    thought = f"Công cụ '{raw_name}' không hợp lệ."
            else:
                tool_name = "search_docs"
                tool_args = {"_format_error": True}
                thought = "Đầu ra không đúng định dạng JSON chuẩn."

            actions.append(
                ToolAction(
                    thought=thought,
                    tool_name=tool_name,
                    tool_args=tool_args,
                    raw_text=resp.text,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    latency_s=resp.latency_s,
                )
            )

        return actions

    def execute_action(
        self,
        action: ToolAction,
        history: tuple[ReActStep, ...] = (),
    ) -> StepObservation:
        """Execute a proposed action in the underlying tools/sandbox and record observations."""
        if action.tool_name == "final_answer":
            return StepObservation(
                output="[FINISH] Hoàn thành phân tích.",
                ok=True,
                error=None,
                safety_violation=False,
                queried_tables=(),
                computed_values=(),
                latency_s=0.0,
            )

        if isinstance(action.tool_args, dict) and action.tool_args.get("_format_error"):
            return StepObservation(
                output=(
                    "[FORMAT_ERROR] Đầu ra không chứa khối JSON hợp lệ. "
                    "Hãy trả về duy nhất 1 JSON gồm 'thought', 'action', 'action_input'."
                ),
                ok=False,
                error="FORMAT_ERROR",
                safety_violation=False,
                queried_tables=(),
                computed_values=(),
                latency_s=0.0,
            )

        if isinstance(action.tool_args, dict) and "_unknown_tool" in action.tool_args:
            bad_name = action.tool_args["_unknown_tool"]
            return StepObservation(
                output=(
                    f"[TOOL_NOT_FOUND] Công cụ '{bad_name}' không tồn tại. "
                    "Chỉ dùng: search_docs, query_table, run_python, hoặc finish."
                ),
                ok=False,
                error="TOOL_NOT_FOUND",
                safety_violation=False,
                queried_tables=(),
                computed_values=(),
                latency_s=0.0,
            )

        tool = self.tools.get(action.tool_name)
        if tool is None:
            return StepObservation(
                output=f"[TOOL_NOT_FOUND] Công cụ '{action.tool_name}' không tồn tại.",
                ok=False,
                error="TOOL_NOT_FOUND",
                safety_violation=False,
                queried_tables=(),
                computed_values=(),
                latency_s=0.0,
            )

        t0 = time.perf_counter()
        try:
            tool_kwargs = _extract_tool_kwargs(action.tool_name, action.tool_args)
            result = tool.execute(**tool_kwargs)
        except Exception as e:
            return StepObservation(
                output=f"[INVALID_ARGS] Tham số cho '{action.tool_name}' không hợp lệ: {e}",
                ok=False,
                error=f"INVALID_ARGS: {e}",
                safety_violation=False,
                queried_tables=(),
                computed_values=(),
                latency_s=time.perf_counter() - t0,
            )
        elapsed = time.perf_counter() - t0

        safety_violation = (
            result.error_type in ("SECURITY_VIOLATION", "AST_FORBIDDEN")
            or bool(result.metadata.get("safety_violation", False))
        )

        queried_tables: list[str] = []
        computed_values: list[Any] = []

        # 1. Enrich queried tables only for successful query_table executions
        if result.success and action.tool_name == "query_table":
            if "tables" in result.metadata:
                queried_tables.extend(result.metadata["tables"])
            elif "verified_tables" in result.metadata:
                queried_tables.extend(result.metadata["verified_tables"])
            # Also extract direct mentions in SQL query
            sql_text = str(tool_kwargs.get("sql", ""))
            tid_matches = _TABLE_ID_RE.findall(sql_text)
            for m in tid_matches:
                m_upper = m.upper()
                if m_upper not in queried_tables:
                    queried_tables.append(m_upper)

        # 2. Enrich computed values (numbers and strings)
        if result.success and result.output:
            if action.tool_name == "run_python":
                computed_values.extend(self._extract_python_values(result.output))
            elif action.tool_name == "query_table":
                computed_values.extend(self._extract_table_values(result.output))

        if result.success:
            if action.tool_name == "run_python" and not str(result.output).strip():
                obs_out = "(Mã chạy thành công nhưng không in gì ra stdout; hãy dùng print(...) để in đáp số.)"
            else:
                obs_out = result.output
        else:
            obs_out = f"[{result.error_type or 'ERROR'}] {result.error}"

        return StepObservation(
            output=obs_out,
            ok=result.success,
            error=result.error if not result.success else None,
            safety_violation=safety_violation,
            queried_tables=tuple(queried_tables),
            computed_values=tuple(computed_values),
            latency_s=elapsed,
        )

    def _extract_python_values(self, stdout: str) -> list[Any]:
        """Extract printed numbers, lists, and string entities from Python sandbox output."""
        values: list[Any] = []
        for line in stdout.splitlines():
            line_str = line.strip()
            if not line_str:
                continue
            parsed_structured = False
            # Try JSON parsing, then ast.literal_eval (handles Python single-quoted lists)
            for candidate in (line_str, line_str.split("=", 1)[-1].strip() if "=" in line_str else ""):
                if not candidate:
                    continue
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, (int, float, str, list)):
                        values.append(parsed)
                        parsed_structured = True
                        break
                except Exception:
                    pass
                try:
                    lit = ast.literal_eval(candidate)
                    if isinstance(lit, (int, float, str, list, tuple)):
                        values.append(list(lit) if isinstance(lit, tuple) else lit)
                        parsed_structured = True
                        break
                except Exception:
                    pass

            # Try float/int directly
            try:
                val = float(line_str)
                values.append(val)
                continue
            except ValueError:
                pass
            # Regex extract numbers
            num_matches = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line_str)
            for nm in num_matches:
                try:
                    values.append(float(nm))
                except ValueError:
                    pass
            # Append stripped line as string candidate if not purely a structured list
            if not parsed_structured:
                values.append(line_str)

        return values

    def _extract_table_values(self, csv_text: str) -> list[Any]:
        """Extract cell values from CSV table output, ignoring comment footer lines."""
        values: list[Any] = []
        try:
            data_lines = [ln for ln in csv_text.splitlines() if not ln.lstrip().startswith("#")]
            reader = csv.reader(io.StringIO("\n".join(data_lines)))
            for row in reader:
                for cell in row:
                    cell_clean = cell.strip()
                    try:
                        values.append(float(cell_clean))
                    except ValueError:
                        if cell_clean:
                            values.append(cell_clean)
        except Exception:
            pass
        return values

    def extract_final_answer(self, action: ToolAction) -> FinalAnswer:
        """Extract structured FinalAnswer from a final_answer action."""
        if action.tool_name == "final_answer":
            args = action.tool_args
            raw_answer = args.get("answer") if "answer" in args else args.get("value")
            unit = str(args.get("unit", ""))
            raw_cited = args.get("cited_tables", [])
            cited_tables = tuple(str(t) for t in raw_cited) if isinstance(raw_cited, list) else ()
            computation_code = str(args.get("computation_code", ""))
            parse_ok = raw_answer is not None
            return FinalAnswer(
                answer=_normalize_final_answer_value(raw_answer),
                unit=unit,
                cited_tables=cited_tables,
                computation_code=computation_code,
                parse_ok=parse_ok,
            )

        # Fallback: attempt to parse action.raw_text
        try:
            parsed = parse_agent_action(action.raw_text)
            if parsed.is_finish and parsed.final_answer:
                return self.extract_final_answer(
                    ToolAction(
                        thought=action.thought,
                        tool_name="final_answer",
                        tool_args=parsed.final_answer,
                        raw_text=action.raw_text,
                        prompt_tokens=action.prompt_tokens,
                        completion_tokens=action.completion_tokens,
                        latency_s=action.latency_s,
                    )
                )
        except Exception:
            pass

        return FinalAnswer(
            answer=None,
            unit="",
            cited_tables=(),
            computation_code="",
            parse_ok=False,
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
        """Run single complete ReAct trajectory conforming to `veristat.agents.types.Trajectory`."""
        history: list[ReActStep] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        start_time = time.perf_counter()

        terminated_reason: TerminatedReason = "max_steps"
        final_answer: FinalAnswer | None = None

        for step_idx in range(1, max_steps + 1):
            elapsed = time.perf_counter() - start_time
            if elapsed >= max_seconds:
                terminated_reason = "timeout"
                break

            total_tokens = total_prompt_tokens + total_completion_tokens
            if max_tokens is not None and total_tokens >= max_tokens:
                terminated_reason = "token_budget"
                break

            # 1. Propose single action with step-indexed seed
            step_seed = (seed + step_idx * 31) if seed is not None else None
            try:
                proposals = self.propose_actions(
                    question,
                    tuple(history),
                    k=1,
                    temperature=temperature,
                    seed=step_seed,
                )
            except RuntimeError as exc:
                msg = str(exc)
                if (
                    "maximum context length" in msg
                    or "input_tokens" in msg
                    or "HTTP error 400" in msg
                ):
                    terminated_reason = "token_budget"
                    break
                raise
            if not proposals:
                terminated_reason = "error"
                break

            action = proposals[0]
            total_prompt_tokens += action.prompt_tokens
            total_completion_tokens += action.completion_tokens

            # 2. Check terminal final_answer
            if action.tool_name == "final_answer":
                final_answer = self.extract_final_answer(action)
                obs = self.execute_action(action, tuple(history))
                history.append(ReActStep(step_idx=step_idx, action=action, observation=obs))
                terminated_reason = "final_answer"
                break

            # 3. Execute action
            obs = self.execute_action(action, tuple(history))
            history.append(ReActStep(step_idx=step_idx, action=action, observation=obs))

            if obs.safety_violation:
                terminated_reason = "safety_violation"
                break

        total_latency = time.perf_counter() - start_time
        return Trajectory(
            question_id=question.question_id,
            steps=tuple(history),
            final=final_answer,
            terminated_reason=terminated_reason,
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
            total_latency_s=total_latency,
            seed=seed,
        )
