"""
scripts/p4_day3_golden_case.py —— D3 Golden Case: git 复盘 (EDD 首跑)

对齐 P4_ToolUse_Agent.md §3.2 (D3 修订版):
    Query = "帮我做 P4 项目本周 git 复盘,写到 Obsidian weekly-review 目录下"

预测 (跑之前先立 flag, 跑完对照):
    - Tool 序列: list_local_repos → list_local_commits(days=7) → create_note
      可能中间穿插 1-2 次 read_commit_diff (LLM 觉得 message 不够详细时)
    - Obs 3 观察点: 第 1 轮 tool_calls 数组长度
        * 1 = 串行 (先拿 repo 再拿 commits)  —— 更可能, 因为 commits 依赖 repo_path
        * 2 = 并行 (同时发起) —— 只有 LLM 自己知道 repo_path 才有可能
      注: Golden Case 里 list_local_commits 必须依赖 list_local_repos 的返回,
      **天然串行**, 想看真并行得改成 list_recent_notes ‖ list_local_commits 两个无依赖 tool.

跑法:
    cd python-AI/
    .venv/bin/python -m scripts.p4_day3_golden_case
"""
from __future__ import annotations

import json

from p4_tool_agent import config
from p4_tool_agent.react import run_agent


GOLDEN_QUERY = "帮我做 P4 项目本周的 git 复盘,写到 Obsidian 的 weekly-review 目录下,文件名 2026-W28.md"


SYSTEM_PROMPT = (
    "你是一个知识管理助手, 帮用户复盘代码工作流和整理 Obsidian 笔记。"
    "\n\n工作流程:"
    "\n1. 需要 git 数据时, 先调 list_local_repos 拿仓库路径, 再调 list_local_commits(days=7) 拿 commit 列表。"
    "\n2. commit message 不够详细时, 可以对关键 commit 调 read_commit_diff 看改动详情。"
    "\n3. 复盘内容用中文 markdown 生成, 结构清晰(按时间线或主题分组)。"
    "\n4. 最后调 create_note 保存复盘, path 用 'weekly-review/YYYY-Wxx.md' 格式, 加 #weekly tag。"
    "\n\n重要约束:"
    "\n- 只在真正需要时调用工具, 不要凭空猜 repo_path 或 commit_hash。"
    "\n- 工具报错时 (ok=false), 读 hint 字段指导下一步, 不要重复相同的错误调用。"
)


def _pp(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


def main() -> None:
    print("=" * 78)
    print("D3 Golden Case: git 复盘首跑")
    print("=" * 78)
    print(f"\nQuery: {GOLDEN_QUERY}\n")

    result = run_agent(
        query=GOLDEN_QUERY,
        system_prompt=SYSTEM_PROMPT,
        verbose=True,
        max_iterations=config.MAX_ITERATIONS,
    )

    print("\n" + "=" * 78)
    print("=== Final Answer ===")
    print("=" * 78)
    print(result.final_answer or "(空)")

    print("\n" + "=" * 78)
    print("=== Tool 调用序列 (Obs 3 观察点) ===")
    print("=" * 78)
    for turn in result.turns:
        calls = turn.tool_calls
        n = len(calls)
        parallel_hint = "(并行!)" if n > 1 else "(串行)"
        print(f"  Turn {turn.iteration}: {n} tool_call {parallel_hint}")
        for i, tc in enumerate(calls):
            args_preview = _pp(tc["arguments"])[:120].replace("\n", " ")
            print(f"    {i + 1}. {tc['name']}({args_preview})")

    print("\n" + "=" * 78)
    print("=== 统计 ===")
    print("=" * 78)
    total_calls = sum(len(t.tool_calls) for t in result.turns)
    max_parallel = max((len(t.tool_calls) for t in result.turns), default=0)
    print(f"  总 tool 调用数: {total_calls}")
    print(f"  单轮最大并行数: {max_parallel}  ← Obs 3 答案")
    print(f"  总轮数: {len(result.turns)}")
    print(f"  hit_max_iterations: {result.hit_max_iterations}")


if __name__ == "__main__":
    main()
