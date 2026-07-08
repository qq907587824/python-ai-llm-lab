"""
tests/conftest.py —— pytest 共用 fixture

设计原则:
    - 单测**不调**真实 OpenAI/Zhipu/BGE API,靠 mock 隔离
    - 用 fixture 提供 Fake 组件 (FakeRetriever / FakeGenerator / FakeRerank...),
      让 pipeline 测试聚焦编排逻辑,不测组件内部实现
    - 每个测试文件按需 import fixture

Java 类比:
    conftest.py ≈ TestConfig.java + @MockBean
    Spring 测试里常见的 "只测 controller 不测 service" 模式,靠 @MockBean 把下游打桩.
    pytest 通过 fixture 达到同样目的.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import pytest

# 确保测试能 import 到 rag/ (pytest 从项目根运行时不需要,但显式加保险)
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# 单测不依赖真实 API key,给个占位避免 validate_config raise.
os.environ.setdefault("ZHIPU_API_KEY", "test_placeholder_key")

from rag.trace import RetrievedChunk  # noqa: E402


# ==== Fake 组件 (mock 掉外部 API 依赖) ==================================
class FakeRetriever:
    """假 Retriever. 按 k 造 k 个 RetrievedChunk,score 从 0.9 递减 0.1."""

    def __init__(self, base_score: float = 0.9) -> None:
        self.base_score = base_score
        self.last_query: Optional[str] = None
        self.last_k: Optional[int] = None

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        self.last_query = query
        self.last_k = k
        return [
            RetrievedChunk(
                rank=i + 1,
                score=self.base_score - i * 0.1,
                chunk=f"chunk_content_{i}",
                original_index=i,
                embedding_score=self.base_score - i * 0.1,
            )
            for i in range(k)
        ]


class LowScoreRetriever:
    """所有分数都低于 hard threshold, 用来测 hard abstain."""

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                rank=1,
                score=0.05,
                chunk="irrelevant",
                original_index=0,
                embedding_score=0.05,
            )
        ]


class FakeGenerator:
    """假 Generator. 回音 query, 便于断言 LLM 收到的是原 query 不是 rewritten."""

    def __init__(self, canned_answer: Optional[str] = None) -> None:
        self.canned_answer = canned_answer
        self.last_query: Optional[str] = None
        self.last_context: Optional[str] = None

    def generate(self, query: str, context: str) -> str:
        self.last_query = query
        self.last_context = context
        return self.canned_answer if self.canned_answer is not None else f"echo:{query}"


class FakeRewriter:
    """假 Rewriter. 前缀加 '[EN] '."""

    def rewrite(self, query: str) -> str:
        return f"[EN] {query}"


class FakeReranker:
    """假 Reranker. 倒序返回 top_n (第 top_n-1 变第一)."""

    def rerank(self, query: str, documents: list[str], top_n: int = 3):
        top_n = min(top_n, len(documents))
        return [
            {"index": top_n - 1 - i, "relevance_score": 8.0 - i}
            for i in range(top_n)
        ]


# ==== pytest fixtures ==================================================
@pytest.fixture
def fake_retriever() -> FakeRetriever:
    return FakeRetriever()


@pytest.fixture
def low_score_retriever() -> LowScoreRetriever:
    return LowScoreRetriever()


@pytest.fixture
def fake_generator() -> FakeGenerator:
    return FakeGenerator()


@pytest.fixture
def fake_rewriter() -> FakeRewriter:
    return FakeRewriter()


@pytest.fixture
def fake_reranker() -> FakeReranker:
    return FakeReranker()
