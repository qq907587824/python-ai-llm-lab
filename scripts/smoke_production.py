"""
scripts/smoke_production.py —— 路 4: 生产版 (rewrite + rerank + soft_abstain)

用途:
    最完整的 pipeline: rewrite 优化召回 + rerank 精排 + 双层拒答护栏.
    对照 rerank-only 可观察: 在 rerank 之上加 rewrite 是不是 1+1 > 2.

预期行为 (Day 5 结论):
    - 中文文档场景下 rewrite + rerank 是不是最优不一定
    - rerank 已经能把 top1 救回,rewrite 反而可能引入跨语言错配副作用
    - soft_abstain 会兜底 "字面沾边但答非所问" 的 LLM 输出

运行 (在 python-AI/ 目录下):
    export ZHIPU_API_KEY=...
    uv run python -m scripts.smoke_production
"""
from scripts._common import SOUL_QUERY, build_pipeline, print_run_result


def main() -> None:
    pipeline = build_pipeline(
        use_rewrite=True,
        use_rerank=True,
        use_soft_abstain=True,
    )
    result = pipeline.answer(SOUL_QUERY)
    print_run_result(result)


if __name__ == "__main__":
    main()
