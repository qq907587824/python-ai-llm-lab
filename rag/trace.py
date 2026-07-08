"""
rag/trace.py —— RunTrace / RunResult 结构化 Trace

设计动机 (为什么用 dataclass 不用 dict):
    Day 5 里 rag_answer_v3 的 trace 是嵌套 dict,好写但不好读:
        trace["retrieved"][0]["chunk"]     # 有几层?字段叫啥?IDE 无提示
        trace.get("rewritten_query", ...)  # 可选字段用 get,分散在各处
        typo: trace["retrievde"]           # 拼错运行时才炸

    dataclass 的价值:
        - IDE 补全 (result.trace.retrieved[0].chunk)
        - 类型校验 (mypy/静态分析能抓到 typo)
        - Optional 语义清晰 (rewritten_query: Optional[str] = None)
        - to_dict() 序列化仍然能给 JSON logger 用

Java 后端类比:
    这就是把 Map<String, Object> 换成 POJO/Record 的等价迁移.
    Java 17 record 语法:
        record RunTrace(String originalQuery, Optional<String> rewrittenQuery, ...) {}
    Python dataclass 是同构.

字段设计原则:
    每一层的输入输出都记录一份,eval 层可以基于 trace 做归因分析.
    这也是"错误信息即 prompt"原则 (C2) 的可观测性版本 ——
    LLM 每一层的 IO 都留痕,debug 时不用重跑。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional
from enum import Enum


class AbstainReason(str, Enum):
    """拒答原因分类. 继承 str 是为了 JSON 序列化时直接输出字符串."""
    NONE = "none"                   # 未拒答
    HARD_THRESHOLD = "hard"         # embedding top1 分数低于阈值
    SOFT_KEYWORD = "soft"           # LLM 输出含拒答关键词


@dataclass
class RetrievedChunk:
    """
    单条召回结果.
    对应 Day 2 retrieve_top_k 返回的 dict[rank/score/chunk] + Day 5 rerank 后的 index.
    """
    rank: int
    """当前排名 (1-based)."""

    score: float
    """当前排序层使用的分数 (embedding cos 或 rerank relevance_score)."""

    chunk: str
    """chunk 原文."""

    original_index: int
    """原始 chunk 在文档中的索引位置. 用于 rerank 层还原引用编号."""

    embedding_score: Optional[float] = None
    """原始 embedding 分数. rerank 后仍保留,用于分析 rerank 对分数的改动幅度."""


@dataclass
class RunTrace:
    """
    单次 RAG 调用的完整可观测性记录.

    每一层都是可选 (Optional),因为 4 路 pipeline 有的组件缺失:
        baseline       : rewritten_query = None, reranked = None
        rewrite-only   : rewritten_query = "...", reranked = None
        rerank-only    : rewritten_query = None, reranked = [...]
        rewrite+rerank : rewritten_query = "...", reranked = [...]
    """
    original_query: str
    """用户原始 query. 永远存在."""

    rewritten_query: Optional[str] = None
    """LLM 改写后的 query. 如果没启用 rewriter 则为 None."""

    effective_query: str = ""
    """实际用来检索的 query (rewritten_query 或 original_query). 冗余字段但方便直接读."""

    retrieved: list[RetrievedChunk] = field(default_factory=list)
    """Embedding 召回结果 (K = RETRIEVE_K 或 TOP_K)."""

    reranked: Optional[list[RetrievedChunk]] = None
    """Rerank 后的结果. 未启用 rerank 则为 None."""

    context: str = ""
    """最终拼给 LLM 的 context 字符串."""

    context_length: int = 0
    """context 字符数. 用来监控 context 膨胀."""

    hard_abstained: bool = False
    """是否触发 hard abstain (top1 分数低于阈值)."""

    soft_abstained: bool = False
    """是否触发 soft abstain (LLM 输出含拒答关键词)."""

    abstain_reason: AbstainReason = AbstainReason.NONE
    """拒答原因. 便于 eval 统计不同拒答类型的分布."""

    top1_score: float = 0.0
    """最终送 LLM 前的 top1 分数 (rerank 后 or embedding 后). 便于快速对照 4 路."""

    def to_dict(self) -> dict:
        """
        序列化成 dict,兼容 JSON logger / print / eval 报表.
        dataclasses.asdict 递归展开嵌套 dataclass, Enum 会被转成 str (因为继承了 str).
        """
        return asdict(self)


@dataclass
class RunResult:
    """
    RAGPipeline.answer(query) 的返回值.

    包一层是为了让调用方能同时拿到 answer + trace,不用返回 tuple:
        result = pipeline.answer(q)
        print(result.answer)      # 用户可见的答案
        print(result.abstained)   # 是否拒答的最终结论
        analyze(result.trace)     # eval 层做归因

    对比 tuple (str, bool, dict):
        tuple 版调用方要记住位置: answer, abstained, trace = pipeline.answer(q)
        dataclass 版可以只用需要的字段: result.answer
    """
    answer: str
    """最终给用户看的答案字符串."""

    abstained: bool
    """是否拒答 (hard 或 soft 任一触发即 True)."""

    trace: RunTrace
    """完整调用链路 trace."""

    pipeline_name: str = ""
    """pipeline 别名 (baseline / rewrite-only / rerank-only / rewrite+rerank).
    4 路对照实验必需,单路使用可留空."""
