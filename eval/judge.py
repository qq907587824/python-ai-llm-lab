"""
eval/judge.py —— Judge 层 (关键词覆盖 + 拒答正确性)

设计选型:
    生产级 RAG eval 分两派:
        1. LLM-as-judge (调 GPT-4/Claude 打 1-5 分): 灵活但贵 + 依赖外部模型
        2. Keyword coverage (关键词命中率): 便宜 + 完全离线, 但只测粗粒度

    Phase 7 用**关键词版**为主, 保留 llm_judge_score() 接口占位.
    理由: 我们要的是 eval 骨架, 不是 SOTA 打分. 关键词版够看 4 路 pipeline 之间的差距.

Java 类比:
    class Judge {
        boolean keywordCoverage(String answer, List<String> keywords);
        double llmScore(String query, String answer, String context);  // 未来
    }

评估指标:
    - keyword_hit_rate: 命中关键词数 / 总关键词数, ∈ [0, 1]
    - abstain_correct: 是否**该拒**就拒 / 该答就答
    - final_score: hit_rate (答对时) 或 1.0 (该拒也拒) 或 0.0 (漏拒/误拒)
"""
from __future__ import annotations

from dataclasses import dataclass

from eval.cases import EvalCase
from rag.trace import RunResult


@dataclass
class JudgeVerdict:
    """单个 case 的评审结果."""

    case_id: str
    pipeline_name: str
    hit_rate: float          # 关键词命中率 (0 也可能是应拒答场景 or 全 miss)
    hit_keywords: list[str]
    miss_keywords: list[str]
    should_abstain: bool     # gold: 该 case 是否应该拒答
    did_abstain: bool        # actual: pipeline 是否拒答了
    abstain_correct: bool    # gold == actual
    final_score: float       # 综合 0-1 分, 越高越好

    def summary(self) -> str:
        return (
            f"[{self.case_id:<28} @ {self.pipeline_name:<18}] "
            f"hit_rate={self.hit_rate:.2f} "
            f"abstain(g/a)={self.should_abstain}/{self.did_abstain} "
            f"final={self.final_score:.2f}"
        )


def keyword_hit_rate(answer: str, keywords: list[str]) -> tuple[float, list[str], list[str]]:
    """
    统计 keywords 在 answer 里命中的比例. 大小写不敏感.

    Java 类比: Set<String> keywordSet.stream().filter(answer::contains).count() / total.
    """
    if not keywords:
        return 0.0, [], []
    answer_lower = answer.lower()
    hit = [kw for kw in keywords if kw.lower() in answer_lower]
    miss = [kw for kw in keywords if kw.lower() not in answer_lower]
    return len(hit) / len(keywords), hit, miss


def judge(case: EvalCase, result: RunResult, pipeline_name: str) -> JudgeVerdict:
    """
    对单个 (case, result) 打分.

    评分规则:
        - case.should_abstain=True 且 result.abstained=True → final=1.0 (该拒也拒)
        - case.should_abstain=True 且 result.abstained=False → final=0.0 (该拒未拒, 幻觉风险)
        - case.should_abstain=False 且 result.abstained=True → final=0.0 (该答未答, 过度保守)
        - case.should_abstain=False 且 result.abstained=False → final=hit_rate (关键词覆盖)
    """
    hit_rate, hit_kw, miss_kw = keyword_hit_rate(result.answer, case.gold_answer_keywords)
    abstain_correct = case.should_abstain == result.abstained

    if case.should_abstain:
        final = 1.0 if result.abstained else 0.0
    else:
        final = 0.0 if result.abstained else hit_rate

    return JudgeVerdict(
        case_id=case.id,
        pipeline_name=pipeline_name,
        hit_rate=hit_rate,
        hit_keywords=hit_kw,
        miss_keywords=miss_kw,
        should_abstain=case.should_abstain,
        did_abstain=result.abstained,
        abstain_correct=abstain_correct,
        final_score=final,
    )


# ==== 未来扩展占位 ==========================================================
def llm_judge_score(query: str, answer: str, context: str) -> float:
    """
    LLM-as-judge 接口 (Phase 8+ 落地). 生产可换 GPT-4 打 1-5 分.
    Phase 7 保持骨架, 不实现避免依赖外部 API.
    """
    raise NotImplementedError("Phase 8+ 落地. 关键词版 Judge 已够用于 4 路对照.")
