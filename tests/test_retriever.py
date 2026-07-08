"""tests/test_retriever.py —— Retriever 单测 (mock embedding API)."""
from __future__ import annotations

import numpy as np
import pytest

from rag.retriever import Retriever, _cosine_similarity


class TestCosineSimilarity:
    def test_identical_vectors(self):
        v = np.array([1.0, 0.0, 0.0])
        docs = np.array([[1.0, 0.0, 0.0]])
        result = _cosine_similarity(v, docs)
        assert np.isclose(result[0], 1.0)

    def test_orthogonal_vectors(self):
        v = np.array([1.0, 0.0])
        docs = np.array([[0.0, 1.0]])
        result = _cosine_similarity(v, docs)
        assert np.isclose(result[0], 0.0)

    def test_opposite_vectors(self):
        v = np.array([1.0, 0.0])
        docs = np.array([[-1.0, 0.0]])
        result = _cosine_similarity(v, docs)
        assert np.isclose(result[0], -1.0)


class TestRetrieverCacheKey:
    """
    测试 _auto_cache_key 的内容 hash 机制 (对应项目经验教训 #4).
    不同 chunks 内容必须产生不同的 cache_key,同样内容必须产生同样的 key.
    """

    def _build_no_index(self, chunks: list[str]):
        """跳过真实 embedding, 只测 cache_key 逻辑."""
        # 用 __new__ 绕过 __init__ 里的真实 API 调用
        r = object.__new__(Retriever)
        r.chunks = chunks
        return r

    def test_same_chunks_same_key(self):
        r1 = self._build_no_index(["a", "b", "c"])
        r2 = self._build_no_index(["a", "b", "c"])
        assert r1._auto_cache_key(r1.chunks) == r2._auto_cache_key(r2.chunks)

    def test_different_chunks_different_key(self):
        r1 = self._build_no_index(["a", "b", "c"])
        r2 = self._build_no_index(["a", "b", "d"])
        k1 = r1._auto_cache_key(r1.chunks)
        k2 = r2._auto_cache_key(r2.chunks)
        assert k1 != k2

    def test_key_format(self):
        r = self._build_no_index(["x"])
        k = r._auto_cache_key(r.chunks)
        assert k.startswith("auto_")
        # md5 前 12 位 hex
        assert len(k) == len("auto_") + 12


class TestRetrieverInputValidation:
    def test_empty_chunks_raises(self):
        with pytest.raises(ValueError, match="chunks 不能为空"):
            Retriever([])


class TestRetrieverSearch:
    """
    Retriever.search() 的行为测试. 用 monkeypatch 打桩 _embed_texts,
    绕开真实 API 调用,专测排序 + top_k 逻辑.
    """

    def _make_retriever(self, monkeypatch, chunks: list[str], chunk_vecs: np.ndarray):
        """构造一个 Retriever, chunks 和向量直接注入."""
        # patch 掉 embedding API, 让 __init__ 里的 _build_index 不真调 API
        from rag import retriever as retriever_module

        def fake_embed(texts):
            # 简化: 每个 text 分配一个和 chunk_vecs 中对应位置一样的向量
            # (对于 __init__ 阶段, texts == chunks, 直接返回预设向量)
            return chunk_vecs

        monkeypatch.setattr(retriever_module, "_embed_texts", fake_embed)

        # 传 cache_key = "test_" + 唯一名,避免命中真实缓存文件
        import uuid
        return Retriever(chunks, cache_key=f"test_{uuid.uuid4().hex[:8]}")

    def test_search_returns_top_k(self, monkeypatch, tmp_path):
        # 用 tmp_path 隔离 cache 目录,避免污染真实 .embed_cache/
        from rag import config
        monkeypatch.setattr(config, "EMBED_CACHE_DIR", tmp_path)

        chunk_vecs = np.array([
            [1.0, 0.0],   # 和 query [1, 0] 完全对齐 → cos=1
            [0.0, 1.0],   # 和 query 正交 → cos=0
            [0.7, 0.7],   # 和 query 45 度 → cos≈0.7
        ])
        chunks = ["A", "B", "C"]
        retriever = self._make_retriever(monkeypatch, chunks, chunk_vecs)

        # patch _embed_texts for search 阶段 (query embedding)
        from rag import retriever as retriever_module
        monkeypatch.setattr(retriever_module, "_embed_texts", lambda texts: np.array([[1.0, 0.0]]))

        hits = retriever.search("query", k=2)
        assert len(hits) == 2
        assert hits[0].chunk == "A"   # cos=1 排第一
        assert hits[1].chunk == "C"   # cos≈0.7 第二
        assert hits[0].rank == 1
        assert hits[1].rank == 2
        assert hits[0].score > hits[1].score
        assert hits[0].embedding_score == hits[0].score

    def test_search_truncates_when_k_larger_than_chunks(self, monkeypatch, tmp_path):
        from rag import config
        monkeypatch.setattr(config, "EMBED_CACHE_DIR", tmp_path)

        chunk_vecs = np.array([[1.0, 0.0], [0.0, 1.0]])
        retriever = self._make_retriever(monkeypatch, ["A", "B"], chunk_vecs)

        from rag import retriever as retriever_module
        monkeypatch.setattr(retriever_module, "_embed_texts", lambda texts: np.array([[1.0, 0.0]]))

        hits = retriever.search("query", k=10)
        assert len(hits) == 2   # 静默截断到 chunks 长度

    def test_search_zero_k_raises(self, monkeypatch, tmp_path):
        from rag import config
        monkeypatch.setattr(config, "EMBED_CACHE_DIR", tmp_path)
        chunk_vecs = np.array([[1.0, 0.0]])
        retriever = self._make_retriever(monkeypatch, ["A"], chunk_vecs)

        with pytest.raises(ValueError, match="k 必须"):
            retriever.search("query", k=0)
