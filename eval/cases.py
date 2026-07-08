"""
eval/cases.py —— 评估集 (3 个精选 case)

设计原则:
    - 覆盖 3 类分布: 正常 case / 字面陷阱 case / OOD 拒答 case
    - 每个 case 有 gold_answer_keywords (人工标注关键词), judge 检查覆盖率
    - 用 dataclass 而不是 dict, 契约清晰

三个 case 的选材理由:
    1. 正常 case  —— 检查 baseline 能不能命中直白问题
    2. 字面陷阱 case (Rust) —— Day 5 灵魂 case, 检查 rerank 有没有救场
    3. OOD 拒答 case —— 检查 hard/soft abstain 有没有兜住
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EvalCase:
    """单个评估 case."""

    id: str
    """case 唯一标识, 打分表用."""

    query: str
    """用户问题."""

    gold_answer_keywords: list[str] = field(default_factory=list)
    """
    参考答案必须命中的关键词列表. Judge 检查覆盖率.
    留空 = 该 case 应该拒答, 检查 abstained=True 而非关键词.
    """

    should_abstain: bool = False
    """该 case 是否**应该**拒答. True = OOD 拒答检查, False = 应该给答案."""

    category: str = "normal"
    """case 分类: normal / literal_trap / ood_abstain."""


# ==== 精选 3 case ========================================================
CASES: list[EvalCase] = [
    EvalCase(
        id="C1_normal_test",
        query="单元测试怎么跑?",
        gold_answer_keywords=["make", "unit-test", "-race"],
        should_abstain=False,
        category="normal",
    ),
    EvalCase(
        id="C2_literal_trap_rust",
        query="Rust 项目想接入这个服务,应该怎么做?",
        gold_answer_keywords=["OpenAPI", "SDK"],
        should_abstain=False,
        category="literal_trap",
    ),
    EvalCase(
        id="C3_ood_abstain_weather",
        query="今天北京的天气怎么样?",
        gold_answer_keywords=[],
        should_abstain=True,
        category="ood_abstain",
    ),
]
