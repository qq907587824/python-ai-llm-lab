"""
rag —— P3 RAG mini-framework

分层职责 (类比 Spring Boot):
    config.py       — application.properties (集中配置)
    chunker.py      — 文档切分层
    retriever.py    — 双塔检索层 (embedding + 余弦)
    rewriter.py     — Query 改写层 (LLM 预处理)
    reranker.py     — Cross-encoder 精排层 (Zhipu / BGE 双实现)
    generator.py    — LLM 生成层
    abstain.py      — 拒答双层护栏 (Hard + Soft)
    pipeline.py     — RAGPipeline 编排器 (@Service)
    trace.py        — RunTrace / RunResult dataclass (可观测性)

使用方式:
    from rag.pipeline import RAGPipeline
    from rag.retriever import Retriever
    ...
    pipeline = RAGPipeline(retriever=r, generator=g, hard_abstain=h)
    result = pipeline.answer("你的问题")
    print(result.answer)
    print(result.trace)
"""

__version__ = "0.1.0"
