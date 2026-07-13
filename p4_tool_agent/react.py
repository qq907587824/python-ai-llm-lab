"""
p4_tool_agent/react.py —— ReAct loop 核心 (D2 Phase 2 交付)

设计:
    Thought → Action → Observation 循环
    - 每轮把 LLM 输出的 message + tool 执行的 observation 加进 messages
    - LLM 直到不再输出 tool_calls (或达到 MAX_ITERATIONS) 才停

不做 (D2 边界):
    - 不做 Thought 显式分离 (glm-4-flash 的 message.content 里天然带思考)
    - 不做失败重试 (D4 Phase 4 做)
    - 不做 memory (D5 Phase 5 做)
    - 不做 token / 时延限制 (Polish Day 补,对齐 C1 学习笔记)

Java 后端类比:
    ReAct loop = while(!done) { thought(); action(); observation(); }
    像一个 event-driven 的 request handler,每轮拿到 LLM 决策 → 派发 → 反馈.
"""
import json
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

from p4_tool_agent import config
from p4_tool_agent.tools.mock import TOOL_DISPATCH
from p4_tool_agent.tools.schemas import ALL_SCHEMAS


@dataclass
class TurnTrace:
    """单轮 loop 的 trace 记录."""

    iteration: int
    thought: str  # LLM 的 message.content (思考)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    observations: list[str] = field(default_factory=list)


@dataclass
class RunResult:
    query: str
    final_answer: str
    turns: list[TurnTrace] = field(default_factory=list)
    hit_max_iterations: bool = False


def _execute_tool_call(name: str, args: dict[str, Any]) -> str:
    """派发 tool 调用. 未知 tool 返回结构化错误 (D20 flag: 错误信息即 prompt)."""
    fn = TOOL_DISPATCH.get(name)
    if fn is None:
        return json.dumps(
            {"error": f"unknown_tool: {name}", "available_tools": list(TOOL_DISPATCH.keys())},
            ensure_ascii=False,
        )
    try:
        result = fn(**args)
    except TypeError as e:
        return json.dumps({"error": f"invalid_args: {e}"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": f"tool_error: {type(e).__name__}: {e}"}, ensure_ascii=False)
    return json.dumps(result, ensure_ascii=False)


def _print_turn(trace: TurnTrace, verbose: bool) -> None:
    if not verbose:
        return
    print(f"\n  --- Turn {trace.iteration} ---")
    if trace.thought.strip():
        preview = trace.thought[:120].replace("\n", " ")
        print(f"  [Thought] {preview}")
    for i, tc in enumerate(trace.tool_calls):
        args_str = json.dumps(tc["arguments"], ensure_ascii=False)
        print(f"  [Action-{i + 1}] {tc['name']}({args_str})")
    for i, obs in enumerate(trace.observations):
        obs_preview = obs[:180].replace("\n", " ")
        print(f"  [Observ-{i + 1}] {obs_preview}...")


def run_agent(
    query: str,
    system_prompt: str | None = None,
    verbose: bool = True,
    max_iterations: int | None = None,
) -> RunResult:
    """
    跑一次 ReAct loop.

    Args:
        query: 用户 query
        system_prompt: 可选覆盖默认 system prompt
        verbose: 是否打印每轮 trace
        max_iterations: 覆盖 config.MAX_ITERATIONS (测试用)
    """
    client = OpenAI(api_key=config.ZHIPU_API_KEY, base_url=config.ZHIPU_BASE_URL)
    max_iter = max_iterations or config.MAX_ITERATIONS

    sys_prompt = system_prompt or (
        "你是一个知识管理助手,可以调用工具帮用户查询 Obsidian 笔记和 GitHub 代码活动。"
        "只在真正需要时才调用工具,能直接回答的问题不要调用工具。"
        "调用工具后如果结果为空或不足以回答,请如实告知用户,不要编造答案。"
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": query},
    ]

    result = RunResult(query=query, final_answer="")

    for iteration in range(1, max_iter + 1):
        response = client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=messages,
            tools=ALL_SCHEMAS,
        )
        msg = response.choices[0].message

        trace = TurnTrace(
            iteration=iteration,
            thought=msg.content or "",
        )

        if not msg.tool_calls:
            # 终止条件: LLM 直接答, 没再调 tool
            result.final_answer = msg.content or ""
            result.turns.append(trace)
            _print_turn(trace, verbose)
            return result

        # 有 tool_calls: 执行并把结果塞回 messages
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ],
        }
        messages.append(assistant_msg)

        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            trace.tool_calls.append({"name": tc.function.name, "arguments": args})
            obs = _execute_tool_call(tc.function.name, args)
            trace.observations.append(obs)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": obs,
                }
            )

        result.turns.append(trace)
        _print_turn(trace, verbose)

    # 到这里说明超了 max_iterations
    result.hit_max_iterations = True
    result.final_answer = f"[HIT MAX ITERATIONS = {max_iter}]"
    return result
