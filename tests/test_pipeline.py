"""tests/test_pipeline.py —— RAGPipeline 编排逻辑单测 (核心)."""
from __future__ import annotations

import pytest

from rag.abstain import HardAbstain, SoftAbstain
from rag.pipeline import RAGPipeline, _PIPELINE_NAMES
from rag.trace import AbstainReason, RetrievedChunk, RunResult


# ==== pipeline_name 分派 =================================================
class TestPipelineName:
    def test_baseline(self, fake_retriever, fake_generator):
        p = RAGPipeline(fake_retriever, fake_generator, HardAbstain())
        assert p.pipeline_name == "baseline"

    def test_rewrite_only(self, fake_retriever, fake_generator, fake_rewriter):
        p = RAGPipeline(fake_retriever, fake_generator, HardAbstain(), rewriter=fake_rewriter)
        assert p.pipeline_name == "rewrite-only"

    def test_rerank_only(self, fake_retriever, fake_generator, fake_reranker):
        p = RAGPipeline(fake_retriever, fake_generator, HardAbstain(), reranker=fake_reranker)
        assert p.pipeline_name == "rerank-only"

    def test_full(self, fake_retriever, fake_generator, fake_rewriter, fake_reranker):
        p = RAGPipeline(
            fake_retriever, fake_generator, HardAbstain(),
            rewriter=fake_rewriter, reranker=fake_reranker,
        )
        assert p.pipeline_name == "rewrite+rerank"

    def test_registry_completeness(self):
        # 4 种组合必须都有映射
        assert set(_PIPELINE_NAMES.keys()) == {(False, False), (True, False), (False, True), (True, True)}


# ==== baseline 主流程 ====================================================
class TestBaselineFlow:
    def test_return_type(self, fake_retriever, fake_generator):
        p = RAGPipeline(fake_retriever, fake_generator, HardAbstain())
        r = p.answer("Q")
        assert isinstance(r, RunResult)

    def test_baseline_k_equals_top_k(self, fake_retriever, fake_generator):
        from rag import config
        p = RAGPipeline(fake_retriever, fake_generator, HardAbstain())
        p.answer("Q")
        assert fake_retriever.last_k == config.TOP_K

    def test_baseline_trace_no_rewrite_no_rerank(self, fake_retriever, fake_generator):
        p = RAGPipeline(fake_retriever, fake_generator, HardAbstain())
        r = p.answer("Q")
        assert r.trace.rewritten_query is None
        assert r.trace.reranked is None
        assert r.trace.effective_query == "Q"
        assert r.trace.original_query == "Q"

    def test_baseline_top1_is_embedding_score(self, fake_retriever, fake_generator):
        p = RAGPipeline(fake_retriever, fake_generator, HardAbstain())
        r = p.answer("Q")
        assert r.trace.top1_score == 0.9   # FakeRetriever base_score


# ==== rewrite 流程 =======================================================
class TestRewriteFlow:
    def test_rewriter_called_with_original_query(self, fake_retriever, fake_generator, fake_rewriter):
        p = RAGPipeline(fake_retriever, fake_generator, HardAbstain(), rewriter=fake_rewriter)
        r = p.answer("原始问题")
        assert r.trace.rewritten_query == "[EN] 原始问题"

    def test_retriever_uses_effective_query(self, fake_retriever, fake_generator, fake_rewriter):
        p = RAGPipeline(fake_retriever, fake_generator, HardAbstain(), rewriter=fake_rewriter)
        p.answer("原始问题")
        # Retriever 拿到的是 rewritten 后的 query, 不是原 query
        assert fake_retriever.last_query == "[EN] 原始问题"

    def test_generator_uses_original_query(self, fake_retriever, fake_generator, fake_rewriter):
        """Earned Secret: LLM 用原 query, rewrite 只服务检索层."""
        p = RAGPipeline(fake_retriever, fake_generator, HardAbstain(), rewriter=fake_rewriter)
        p.answer("原始问题")
        assert fake_generator.last_query == "原始问题"


# ==== rerank 流程 ========================================================
class TestRerankFlow:
    def test_rerank_k_equals_retrieve_k(self, fake_retriever, fake_generator, fake_reranker):
        from rag import config
        p = RAGPipeline(fake_retriever, fake_generator, HardAbstain(), reranker=fake_reranker)
        p.answer("Q")
        # 有 reranker 应该召回 RETRIEVE_K, 不是 TOP_K
        assert fake_retriever.last_k == config.RETRIEVE_K

    def test_rerank_populates_trace_reranked(self, fake_retriever, fake_generator, fake_reranker):
        from rag import config
        p = RAGPipeline(fake_retriever, fake_generator, HardAbstain(), reranker=fake_reranker)
        r = p.answer("Q")
        assert r.trace.reranked is not None
        assert len(r.trace.reranked) == config.RERANK_TOP_N

    def test_rerank_top1_uses_rerank_score(self, fake_retriever, fake_generator, fake_reranker):
        """FakeReranker 倒序返回, top1 relevance_score = 8.0."""
        p = RAGPipeline(fake_retriever, fake_generator, HardAbstain(), reranker=fake_reranker)
        r = p.answer("Q")
        assert r.trace.reranked[0].score == 8.0
        assert r.trace.top1_score == 8.0

    def test_rerank_preserves_embedding_score(self, fake_retriever, fake_generator, fake_reranker):
        """rerank 后仍能读到原 embedding_score, 用于 debug."""
        p = RAGPipeline(fake_retriever, fake_generator, HardAbstain(), reranker=fake_reranker)
        r = p.answer("Q")
        for hit in r.trace.reranked:
            assert hit.embedding_score is not None


# ==== abstain 流程 =======================================================
class TestHardAbstainFlow:
    def test_hard_abstain_short_circuits(self, low_score_retriever, fake_generator):
        p = RAGPipeline(low_score_retriever, fake_generator, HardAbstain())
        r = p.answer("无关问题")
        assert r.abstained is True
        assert r.trace.hard_abstained is True
        assert r.trace.abstain_reason == AbstainReason.HARD_THRESHOLD
        assert "文档里没有提到" in r.answer

    def test_hard_abstain_skips_llm(self, low_score_retriever, fake_generator):
        """hard abstain 后不该调 LLM (省 token)."""
        p = RAGPipeline(low_score_retriever, fake_generator, HardAbstain())
        p.answer("Q")
        assert fake_generator.last_query is None   # generate() 从未被调用

    def test_hard_abstain_before_rerank(self, low_score_retriever, fake_generator, fake_reranker):
        """
        hard_abstain 判断 embedding top1, 不判断 rerank 后.
        embedding 分数低 → 直接拒答, rerank 不被调用.
        """
        p = RAGPipeline(low_score_retriever, fake_generator, HardAbstain(), reranker=fake_reranker)
        r = p.answer("Q")
        assert r.abstained is True
        assert r.trace.reranked is None   # rerank 没跑


class TestSoftAbstainFlow:
    def test_soft_abstain_triggered(self, fake_retriever):
        from tests.conftest import FakeGenerator
        gen = FakeGenerator(canned_answer="文档里没有提到相关信息")
        p = RAGPipeline(fake_retriever, gen, HardAbstain(), soft_abstain=SoftAbstain())
        r = p.answer("Q")
        assert r.abstained is True
        assert r.trace.soft_abstained is True
        assert r.trace.abstain_reason == AbstainReason.SOFT_KEYWORD

    def test_soft_abstain_lets_normal_answer_through(self, fake_retriever, fake_generator):
        p = RAGPipeline(fake_retriever, fake_generator, HardAbstain(), soft_abstain=SoftAbstain())
        r = p.answer("Q")
        assert r.abstained is False
        assert r.trace.soft_abstained is False


# ==== merge_embed_and_rerank ============================================
class TestMergeEmbedAndRerank:
    def test_rerank_overrides_score_and_rank(self):
        retrieved = [
            RetrievedChunk(rank=1, score=0.9, chunk="A", original_index=10, embedding_score=0.9),
            RetrievedChunk(rank=2, score=0.8, chunk="B", original_index=20, embedding_score=0.8),
            RetrievedChunk(rank=3, score=0.7, chunk="C", original_index=30, embedding_score=0.7),
        ]
        hits = [{"index": 2, "relevance_score": 7.5}, {"index": 0, "relevance_score": 3.2}]
        merged = RAGPipeline._merge_embed_and_rerank(retrieved, hits)

        assert len(merged) == 2
        # rank 用 rerank 后的新 rank
        assert merged[0].rank == 1
        assert merged[1].rank == 2
        # score 覆盖成 rerank 打的
        assert merged[0].score == 7.5
        assert merged[1].score == 3.2
        # chunk / original_index 从 retrieved[hit.index] 带出
        assert merged[0].chunk == "C" and merged[0].original_index == 30
        assert merged[1].chunk == "A" and merged[1].original_index == 10
        # embedding_score 保留原始值
        assert merged[0].embedding_score == 0.7
        assert merged[1].embedding_score == 0.9
