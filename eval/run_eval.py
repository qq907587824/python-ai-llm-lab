"""
eval/run_eval.py —— 4 路 × 3 case eval runner

用途:
    对 3 个 eval case 分别跑 4 路 pipeline, 用 keyword judge 打分, 汇总成矩阵.
    这是 Day 5 4 路对照的**量化版**: 从"眼看差别"升级到"分数打分".

产出:
    - 每 case 每 pipeline 的 hit_rate / abstain / final_score
    - 4 路 pipeline 的平均分对比 (哪条 pipeline 最好)

运行 (在 python-AI/ 目录下):
    export ZHIPU_API_KEY=...
    export HF_ENDPOINT=https://hf-mirror.com  # 首次跑 BGE 建议加
    uv run python -m eval.run_eval
"""
from __future__ import annotations

from eval.cases import CASES
from eval.judge import JudgeVerdict, judge
from rag.abstain import SoftAbstain
from rag.pipeline import RAGPipeline
from rag.reranker import BgeLocalReranker
from rag.rewriter import Rewriter
from scripts._common import build_common_deps


def build_four_pipelines() -> list[RAGPipeline]:
    """构造 4 路 pipeline. 公共依赖只 build 一次."""
    retriever, generator, hard_abstain = build_common_deps()
    rewriter = Rewriter(prompt_version="v1")
    reranker = BgeLocalReranker()
    soft_abstain = SoftAbstain()

    return [
        RAGPipeline(retriever, generator, hard_abstain, verbose=False),
        RAGPipeline(retriever, generator, hard_abstain, rewriter=rewriter, verbose=False),
        RAGPipeline(retriever, generator, hard_abstain, reranker=reranker, verbose=False),
        RAGPipeline(
            retriever, generator, hard_abstain,
            rewriter=rewriter, reranker=reranker, soft_abstain=soft_abstain,
            verbose=False,
        ),
    ]


def print_matrix(verdicts: list[JudgeVerdict], case_ids: list[str], pipeline_names: list[str]) -> None:
    """打印 pipeline × case 的分数矩阵."""
    verdicts_by_pipe_case = {(v.pipeline_name, v.case_id): v for v in verdicts}

    print(f"\n{'=' * 100}")
    print("[分数矩阵] 每格 = final_score (0-1, 越高越好)")
    print(f"{'=' * 100}")

    # 表头
    header = f"{'pipeline':<18} |"
    for cid in case_ids:
        header += f" {cid:<28} |"
    header += " AVG"
    print(header)
    print("-" * len(header))

    for pname in pipeline_names:
        row = f"{pname:<18} |"
        scores = []
        for cid in case_ids:
            v = verdicts_by_pipe_case.get((pname, cid))
            score = v.final_score if v else 0.0
            scores.append(score)
            row += f" {score:<28.2f} |"
        avg = sum(scores) / len(scores) if scores else 0.0
        row += f" {avg:.2f}"
        print(row)


def print_detail(verdicts: list[JudgeVerdict]) -> None:
    """按 (pipeline, case) 顺序打详情."""
    print(f"\n{'=' * 100}")
    print("[详细评审]")
    print(f"{'=' * 100}")
    for v in verdicts:
        print(v.summary())
        if v.miss_keywords:
            print(f"    miss: {v.miss_keywords}")


def main() -> None:
    pipelines = build_four_pipelines()
    print(f"[Eval] 4 路 pipeline × {len(CASES)} case = {4 * len(CASES)} 次运行")

    verdicts: list[JudgeVerdict] = []
    for p in pipelines:
        print(f"\n>>> Running pipeline: {p.pipeline_name}")
        for case in CASES:
            print(f"    - case {case.id}: {case.query}")
            result = p.answer(case.query)
            v = judge(case, result, p.pipeline_name)
            verdicts.append(v)

    case_ids = [c.id for c in CASES]
    pipeline_names = [p.pipeline_name for p in pipelines]

    print_matrix(verdicts, case_ids, pipeline_names)
    print_detail(verdicts)

    # 最优 pipeline
    from collections import defaultdict
    pipe_avg: dict[str, list[float]] = defaultdict(list)
    for v in verdicts:
        pipe_avg[v.pipeline_name].append(v.final_score)
    ranked = sorted(pipe_avg.items(), key=lambda kv: -sum(kv[1]) / len(kv[1]))

    print(f"\n{'=' * 100}")
    print("[Pipeline 排名]")
    print(f"{'=' * 100}")
    for i, (name, scores) in enumerate(ranked, start=1):
        print(f"  {i}. {name:<20} 平均 {sum(scores) / len(scores):.2f}  (逐 case: {[f'{s:.2f}' for s in scores]})")


if __name__ == "__main__":
    main()
