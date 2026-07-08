"""
scripts/smoke_rewrite_only.py —— 路 2: rewrite-only (有 rewrite / 无 rerank)

用途:
    在 baseline 基础上加一层 LLM 改写 (中文 query → 英文关键词).
    对照 baseline 可观察: rewrite 单独的净贡献.

预期行为 (Day 4.5 结论 + 中文文档 Day 5 复现):
    - 中文文档场景下 rewrite 反而降 embedding 分数 (跨语言错配)
    - top1 chunk 不一定换,但分数会漂移
    - rewrite 可能丢关键词 (如 "Rust"),让答案更偏

运行 (在 python-AI/ 目录下):
    export ZHIPU_API_KEY=...
    uv run python -m scripts.smoke_rewrite_only
"""
from scripts._common import SOUL_QUERY, build_pipeline, print_run_result


def main() -> None:
    pipeline = build_pipeline(use_rewrite=True, use_rerank=False)
    result = pipeline.answer(SOUL_QUERY)
    print_run_result(result)


if __name__ == "__main__":
    main()
