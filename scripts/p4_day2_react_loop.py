"""
scripts/p4_day2_react_loop.py —— P4 Phase 2 (D2): ReAct Loop 首次跑通

D2 观察题 (你在 D2 开工前的预测):
    Obs 1 (空数据): LLM 会走 A/B/C?
        你预测: A - 拒答 (假设: prompt 决定行为)
    Obs 2 (过度追问): LLM 拿到 snippet 会 A/B/C?
        你预测: A - 直接总结 (假设: LLM 满足于信息足够)
    Obs 3 (多 tool 编排): LLM 会 A/B/C/D?
        你预测: 不会自主编排,需 prompt 强制 (假设: LLM 缺乏规划能力)

运行 (在 python-AI/ 目录下):
    export ZHIPU_API_KEY=...
    uv run python -m scripts.p4_day2_react_loop
"""
from p4_tool_agent import config
from p4_tool_agent.react import run_agent


OBSERVATION_CASES = [
    (
        "Obs2_hit",
        "帮我搜一下 Obsidian 里关于 rerank 的笔记",
        # 期望: search_notes(rerank) → 拿到 D11 等 section → 总结返回
        # 观察: LLM 会不会满足于 snippet 直接总结, 还是继续 read_section?
    ),
    (
        "Obs1_empty",
        "查一下 D999 那条笔记讲什么",
        # 期望: search_notes(D999) → 空数组 → 拒答 (你的预测 A)
        # 观察: LLM 会 A 拒答 / B retry 换关键词 / C 捏造?
    ),
    (
        "Obs3_multi_tool",
        "D14 那条笔记讲的什么? 只给我简要总结",
        # 期望链路: search_notes(D14) → 拿到 note_id → read_section(note_id) → 总结
        # 观察: LLM 会不会自主走 3 步? 还是止步 / 跳步 / 死循环?
    ),
]


def main() -> None:
    config.validate_config()

    for case_id, query in OBSERVATION_CASES:
        print(f"\n{'#' * 70}")
        print(f"# [{case_id}] {query}")
        print(f"{'#' * 70}")
        result = run_agent(query, verbose=True)

        print(f"\n{'-' * 70}")
        print(f"最终回答 (turns={len(result.turns)}, hit_max={result.hit_max_iterations}):")
        print(f"{'-' * 70}")
        print(result.final_answer)

    print(f"\n{'=' * 70}")
    print("D2 观察完成。请对照你的 Obs 1-3 预测。")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
