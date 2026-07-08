"""
scripts/compare_four_paths.py —— 4 路对照 runner (Day 5 灵魂实验重跑)

用途:
    一次跑 4 路 pipeline (baseline / rewrite-only / rerank-only / rewrite+rerank),
    产出对照汇总表. 归因逻辑:
        (rewrite-only vs baseline) → rewrite 净贡献
        (rerank-only vs baseline)  → rerank 净贡献
        (rewrite+rerank vs 前两个) → 协同 or 抵消

优化点 (对比原 Day 5):
    - 不再需要 chunks_texts / chunk_vecs / use_rewrite / use_rerank 4 个参数
    - 用 RAGPipeline 构造 4 个实例,pipeline_name 自动推断
    - trace dataclass 化后,归因分析可直接读 result.trace.reranked / .top1_score

运行 (在 python-AI/ 目录下):
    export ZHIPU_API_KEY=...
    uv run python -m scripts.compare_four_paths
"""
from scripts._common import (
    SOUL_QUERY,
    build_common_deps,
    print_run_result,
    print_summary_row,
)
from rag.abstain import SoftAbstain
from rag.pipeline import RAGPipeline
from rag.reranker import BgeLocalReranker
from rag.rewriter import Rewriter


def main() -> None:
    # 只 build 一次公共依赖,4 路 pipeline 共用 (embedding cache 只加载一次).
    retriever, generator, hard_abstain = build_common_deps()
    rewriter = Rewriter(prompt_version="v1")
    reranker = BgeLocalReranker()
    soft_abstain = SoftAbstain()

    # 4 路 pipeline. rewrite+rerank 顺便挂 soft_abstain 作为生产版参考.
    pipelines = [
        RAGPipeline(retriever, generator, hard_abstain, verbose=True),
        RAGPipeline(retriever, generator, hard_abstain, rewriter=rewriter, verbose=True),
        RAGPipeline(retriever, generator, hard_abstain, reranker=reranker, verbose=True),
        RAGPipeline(
            retriever, generator, hard_abstain,
            rewriter=rewriter, reranker=reranker, soft_abstain=soft_abstain,
            verbose=True,
        ),
    ]

    print(f"\n{'#' * 70}")
    print(f"# 4 路 pipeline 对照 (query={SOUL_QUERY!r})")
    print(f"{'#' * 70}")

    results = []
    for p in pipelines:
        result = p.answer(SOUL_QUERY)
        print_run_result(result)
        results.append(result)

    print(f"\n{'=' * 100}")
    print("[4 路对照汇总]")
    print(f"{'=' * 100}")
    print(f"{'Pipeline':<18} | {'top1':<8} | {'abstain':<8} | Answer (前 60 字)")
    print("-" * 100)
    for r in results:
        print_summary_row(r)

    print(f"\n{'=' * 100}")
    print("[观察题 —— 跑完回来填]")
    print(f"{'=' * 100}")
    print("1. 4 路 top1 各自选中了哪个 chunk? (rerank 后分数尺度不同,要看 chunk 不是分数)")
    print("2. rewrite-only vs baseline: 换 top1 了吗? (Day 4.5 结论: 换分不换 top1)")
    print("3. rerank-only vs baseline: BGE 有没有救回 top1?")
    print("4. rewrite+rerank vs rerank-only: rewrite 叠加是加分还是减分?")
    print("5. 4 路 answer 差异明显吗? 若几乎一样 → LLM 兜住了,优化空间在检索层.")


if __name__ == "__main__":
    main()
