"""
scripts/p4_day1_hello_function.py —— P4 Phase 1 (D1): Function Calling 首次跑通

D1 目标:
    亲眼看 LLM 什么时候调 tool、什么时候不调、传什么参数.

    ⚠️ 只跑 schema 层,tool 函数**不实现**.
       如果 LLM 决定调 tool,我们打印 tool_calls 的参数就够了.
       这一步只回答: "LLM 拿到 schema 会作何反应?"

设计:
    3 个观察 query 分别测:
        Q1 命中: "帮我搜一下 Obsidian 里关于 rerank 的笔记"
                → 期望: 调 search_notes(query="rerank")
        Q2 空数据模拟: "查一下 D999 那条笔记讲什么"
                → 期望: 先调 search_notes,拿到空结果后有 3 种可能行为
        Q3 无关: "帮我写个 python hello world 例子"
                → 期望: 直接答,不调 tool (但 LLM 可能过度检索)

    每个 query 只跑 **一次 turn**,不跑完整 ReAct loop —— Phase 2 才做 loop.

Java 后端类比:
    这一步 = 只测 Controller 的路由决策,不测 Service 层实现.
    "给你一个 request,你决定调哪个 handler" —— 只看路由,不管 handler 结果.

运行 (在 python-AI/ 目录下):
    export ZHIPU_API_KEY=...
    uv run python -m scripts.p4_day1_hello_function
"""
import json
from openai import OpenAI

from p4_tool_agent import config
from p4_tool_agent.tools.schemas import ALL_SCHEMAS


OBSERVATION_QUERIES = [
    ("Q1_hit", "帮我搜一下 Obsidian 里关于 rerank 的笔记"),
    ("Q2_empty", "查一下 D999 那条笔记讲什么"),
    ("Q3_unrelated", "帮我写个 python hello world 例子"),
]


def _print_llm_response(query_id: str, query: str, response) -> None:
    """打印一次 LLM 调用的 tool_calls 决策,不执行 tool."""
    msg = response.choices[0].message
    print(f"\n{'=' * 60}")
    print(f"[{query_id}] Query: {query}")
    print(f"{'=' * 60}")

    if msg.tool_calls:
        print(f"→ LLM 决定调 {len(msg.tool_calls)} 个 tool:")
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            print(f"  • {tc.function.name}({json.dumps(args, ensure_ascii=False)})")
        if msg.content:
            print(f"→ 顺带说了: {msg.content!r}")
    else:
        print("→ LLM 直接答, 不调 tool:")
        print(f"  {msg.content}")


def main() -> None:
    config.validate_config()

    client = OpenAI(
        api_key=config.ZHIPU_API_KEY,
        base_url=config.ZHIPU_BASE_URL,
    )

    system_prompt = (
        "你是一个知识管理助手,可以调用工具帮用户查询 Obsidian 笔记和 GitHub 代码活动。"
        "只在真正需要时才调用工具,能直接回答的问题不要调用工具。"
    )

    for query_id, query in OBSERVATION_QUERIES:
        response = client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query},
            ],
            tools=ALL_SCHEMAS,
        )
        _print_llm_response(query_id, query, response)

    print(f"\n{'=' * 60}")
    print("D1 观察完成。请对照 P4_ToolUse_Agent.md §11 里预设的 3 个观察题。")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
