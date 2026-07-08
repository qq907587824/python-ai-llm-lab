"""
scripts/_common.py —— smoke 脚本共用工具

为什么抽这一层:
    4 个 smoke 脚本都要做同一件事: 读文档 → 切 chunk → 建 Retriever + Generator + HardAbstain.
    如果不抽,4 个脚本会有 20+ 行完全重复,改一个字段要改 4 处.

设计原则:
    - build_common_deps() 返回三个必需组件 (retriever + generator + hard_abstain),
      各脚本只需在此基础上按需注入 rewriter / reranker / soft_abstain
    - print_run_result() 统一输出格式,4 路对照更好看
    - 灵魂 case 常量化,便于统一切换测试问题

Java 类比:
    相当于 Spring 的 @Configuration + @Bean 提供公共依赖,
    各 controller (smoke 脚本) 只声明自己额外要注入的组件.
"""
from __future__ import annotations

from typing import Optional

from rag import config
from rag.abstain import HardAbstain, SoftAbstain
from rag.chunker import (
    chunk_by_markdown_heading,
    load_document,
    markdown_chunks_to_texts,
)
from rag.generator import Generator
from rag.pipeline import RAGPipeline
from rag.reranker import BgeLocalReranker, Reranker
from rag.retriever import Retriever
from rag.rewriter import Rewriter
from rag.trace import RunResult


# ==== Day 5 灵魂 case ====
# 字面陷阱强 + 语义唯一 (Rust 属于 SDK 没覆盖的语言).
# 4 路对照的观察焦点: baseline 会不会被 "服务/接入" 字面陷阱吸到 "服务的调用方" 章节.
SOUL_QUERY: str = "Rust 项目想接入这个服务,应该怎么做?"


def build_common_deps() -> tuple[Retriever, Generator, HardAbstain]:
    """
    构造 3 个必需组件. 所有 smoke 脚本共用.

    流程:
        1. validate_config() fail-fast (缺 API key / 缺文档立即报错)
        2. 读 doc → 按 ## 切 → 拍平成 str list
        3. Retriever(chunks) 内部懒加载 embedding cache (命中就秒过, miss 就调 API)
    """
    config.validate_config()

    text = load_document(config.DOC_PATH)
    chunks_raw = chunk_by_markdown_heading(text)
    chunks_texts = markdown_chunks_to_texts(chunks_raw)

    retriever = Retriever(chunks_texts)
    generator = Generator()
    hard_abstain = HardAbstain()

    return retriever, generator, hard_abstain


def build_pipeline(
    use_rewrite: bool = False,
    use_rerank: bool = False,
    use_soft_abstain: bool = False,
    verbose: bool = True,
) -> RAGPipeline:
    """
    按 3 个 bool 开关构造 pipeline. 供 compare_four_paths 遍历 4 路使用.

    Java 类比: Builder 模式或 @ConditionalOnProperty —— 按配置装配组件.
    """
    retriever, generator, hard_abstain = build_common_deps()

    rewriter: Optional[Rewriter] = Rewriter(prompt_version="v1") if use_rewrite else None
    reranker: Optional[Reranker] = BgeLocalReranker() if use_rerank else None
    soft_abstain: Optional[SoftAbstain] = SoftAbstain() if use_soft_abstain else None

    return RAGPipeline(
        retriever=retriever,
        generator=generator,
        hard_abstain=hard_abstain,
        rewriter=rewriter,
        reranker=reranker,
        soft_abstain=soft_abstain,
        verbose=verbose,
    )


def print_run_result(result: RunResult, show_context: bool = False) -> None:
    """
    统一格式打印 RunResult. show_context=True 时打完整 context (debug 用).
    """
    trace = result.trace
    print(f"\n{'=' * 70}")
    print(f"[Pipeline]         {result.pipeline_name}")
    print(f"[Original Query]   {trace.original_query}")
    if trace.rewritten_query:
        print(f"[Rewritten Query]  {trace.rewritten_query}")
    print(f"[Retrieved Top-K]  {len(trace.retrieved)} chunks")
    for r in trace.retrieved:
        heading = r.chunk.split("\n")[0][:50]
        print(f"    rank={r.rank}  cos={r.score:.4f}  {heading}")
    if trace.reranked is not None:
        print(f"[Reranked Top-N]   {len(trace.reranked)} chunks")
        for r in trace.reranked:
            heading = r.chunk.split("\n")[0][:50]
            emb = f"emb={r.embedding_score:.4f}" if r.embedding_score is not None else "emb=N/A"
            print(f"    rank={r.rank}  rerank={r.score:.4f}  {emb}  {heading}")
    print(f"[Top1 Score]       {trace.top1_score:.4f}")
    print(f"[Abstained]        {result.abstained}  (reason={trace.abstain_reason.value})")
    print(f"[Answer]           {result.answer}")
    if show_context:
        print(f"[Context]\n{trace.context}")
    print(f"{'=' * 70}\n")


def print_summary_row(result: RunResult) -> None:
    """4 路对照表用的单行摘要. 列: pipeline | top1 | abstain | answer(截断)."""
    answer_short = (result.answer or "").replace("\n", " ")[:60]
    abstain_mark = "YES" if result.abstained else "no"
    print(
        f"{result.pipeline_name:<18} | "
        f"{result.trace.top1_score:<8.4f} | "
        f"{abstain_mark:<8} | "
        f"{answer_short}"
    )
