"""
rag/abstain.py —— 拒答双层护栏

从 Day 3 迁移而来. 分离 Hard / Soft 两层护栏,让 Pipeline 可以按需组合.

设计原则:
    - Hard 层: 检索分数阈值,零 LLM 成本 (省钱 + 挡明显无关 query)
    - Soft 层: LLM 输出关键词检测,兜底 "字面沾边但答非所问" 的幻觉
    - 两层独立组合,单开 hard 也行,双开更稳

Java 后端类比:
    @Component class HardAbstain { boolean check(double topScore); }
    @Component class SoftAbstain { boolean check(String answer); }

    Pipeline 层用两个都注入,像 Servlet Filter 一样串起来.

Earned Secret (来自 D4 / D5):
    Hard 阈值必须**实测校准**,不能照搬行业参考值 (0.7 高相关).
    跨语言 / 换 embedding 模型 / 换语料 都要重新跑分布调阈值 (项目经验教训 #3).
"""
from __future__ import annotations

from rag import config


# ==== Hard 层: 基于分数阈值 ============================================
class HardAbstain:
    """
    基于检索层 top1 分数的硬拒答. 分数低于阈值直接拒答,连 LLM 都不调.

    价值:
        + 省 token (最贵那一步不发生)
        + 挡明显无关 query (天气 / 无关技术等)

    局限:
        - 挡不住"字面沾边但语义偏"的 query —— 靠 SoftAbstain 兜底
    """

    def __init__(self, threshold: float = config.HARD_ABSTAIN_THRESHOLD) -> None:
        if not 0 <= threshold <= 1:
            raise ValueError(f"threshold 必须在 [0, 1],当前 {threshold}")
        self.threshold = threshold

    def should_abstain(self, top1_score: float) -> tuple[bool, str]:
        """
        返回 (should_abstain, reason).
        top1_score < threshold 时 abstain.
        """
        if top1_score < self.threshold:
            return True, f"top1 分数 {top1_score:.4f} 低于阈值 {self.threshold}"
        return False, ""

    def __repr__(self) -> str:
        return f"HardAbstain(threshold={self.threshold})"


# ==== Soft 层: 基于 LLM 输出关键词 ======================================
class SoftAbstain:
    """
    基于 LLM 生成的 answer 文本判断是否拒答.
    如果 answer 里出现拒答关键词 (如"文档里没有提到"),则视为 soft 拒答.

    价值:
        + 挡"分数够高但语义偏"的 case (硬阈值挡不住的部分)
        + 复用了 LLM 自己的语义判断能力,不用另外加一次调用

    局限:
        - 依赖 LLM 遵守 system prompt 里的拒答指令,概率性 (D5 里同 prompt 两次结果不同)
        - 生产级可升级为 structured output (让 LLM 输出 JSON 含 can_answer 字段)
    """

    def __init__(self, keywords: tuple[str, ...] = config.SOFT_ABSTAIN_KEYWORDS) -> None:
        self.keywords = keywords

    def check(self, answer: str) -> tuple[bool, str]:
        """
        返回 (is_soft_abstain, matched_keyword).
        """
        if not answer:
            return True, "(empty answer)"
        for kw in self.keywords:
            if kw in answer:
                return True, kw
        return False, ""

    def __repr__(self) -> str:
        return f"SoftAbstain(keywords={self.keywords})"
