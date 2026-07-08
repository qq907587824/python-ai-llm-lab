"""
scripts/smoke_baseline.py —— 路 1: baseline (无 rewrite / 无 rerank)

用途:
    对应 Day 3 起点 pipeline. 只有 embedding + LLM,验证最小闭环能跑通.
    也是 4 路对照的锚点 —— 后续 rewrite/rerank 的贡献都要减去 baseline 才有意义.

预期行为 (灵魂 case "Rust 项目想接入这个服务"):
    embedding cos 会被 "服务/接入" 字面词吸到 "服务的调用方" 章节,
    top1 大概率不是真答案 (跨语言接入支持). LLM 有概率照字面陷阱硬答.

运行 (在 python-AI/ 目录下):
    export ZHIPU_API_KEY=...
    uv run python -m scripts.smoke_baseline
"""
from scripts._common import SOUL_QUERY, build_pipeline, print_run_result


def main() -> None:
    pipeline = build_pipeline(use_rewrite=False, use_rerank=False)
    result = pipeline.answer(SOUL_QUERY)
    print_run_result(result)


if __name__ == "__main__":
    main()
