"""
scripts/smoke_rerank_only.py —— 路 3: rerank-only (无 rewrite / 有 rerank BGE)

用途:
    在 baseline 基础上加一层 BGE 精排. 对照 baseline 可观察: rerank 单独的净贡献.

预期行为 (Day 5 早期 smoke 结论):
    - BGE 会把 top1 从字面陷阱救回真答案
    - rerank 分数尺度和 embedding cos 完全不同 (BGE sigmoid [0, 1]),
      不能直接和 baseline 的 top1 分数比大小,要看 rerank 后**换了什么 chunk**

首次运行提醒:
    BGE-reranker-v2-m3 首次加载会下载 ~568MB 模型到 ~/.cache/huggingface/,
    耗时 30s-3min. 之后走本地缓存,秒过.

运行 (在 python-AI/ 目录下):
    export ZHIPU_API_KEY=...
    export HF_ENDPOINT=https://hf-mirror.com  # 国内加速可选
    uv run python -m scripts.smoke_rerank_only
"""
from scripts._common import SOUL_QUERY, build_pipeline, print_run_result


def main() -> None:
    pipeline = build_pipeline(use_rewrite=False, use_rerank=True)
    result = pipeline.answer(SOUL_QUERY)
    print_run_result(result)


if __name__ == "__main__":
    main()
