"""
rag/retriever.py —— 双塔检索层 (Embedding + 余弦相似度)

从 Day 2 迁移而来. 演进为 class 版本 (Retriever),让上游 Pipeline 可以依赖注入.

核心设计: 索引在 __init__ 时一次性构建 (embed 全部 chunk),
        search() 每次只 embed query + 算余弦. 类比 Java 的:
            @Service
            class Retriever {
                private final float[][] chunkVecs;  // 启动时预算
                public List<Hit> search(String q, int k) {...}
            }

Trade-off: 启动慢 (首次要跑一遍 embedding API 或 hit cache),但查询快 (毫秒级).
适合文档静态、query 动态的场景 (RAG 的典型形态).

对比 Retriever vs. 每次调 retrieve_top_k():
    函数版: 参数暴露 chunks / chunk_vecs / cache_key,调用方要记 4 个东西
    Class 版: Retriever(chunks) 一次构造,pipeline.retriever.search(q) 一行调用
"""
from __future__ import annotations

import os
import hashlib
import numpy as np
from openai import OpenAI

from rag import config
from rag.trace import RetrievedChunk


# ==== 模块级 OpenAI client (无状态,单例) ==================================
# 类比 Spring 的 @Bean OpenAI client() { return new OpenAI(...); }
# Python 里模块级变量天然单例,不用额外框架.
_client: OpenAI | None = None


def _get_client() -> OpenAI:
    """懒加载 OpenAI client. 首次调用才实例化,避免 import 时就要求 API key."""
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=config.ZHIPU_API_KEY,
            base_url=config.ZHIPU_BASE_URL + "/",
        )
    return _client


def _embed_texts(texts: list[str]) -> np.ndarray:
    """
    调 Zhipu embedding-2 API,返回 (N, 1024) 矩阵.
    内部工具函数,不对外暴露 —— 上游用 Retriever 类.
    """
    resp = _get_client().embeddings.create(model=config.EMBED_MODEL, input=texts)
    vectors = [item.embedding for item in resp.data]
    return np.array(vectors)


def _cosine_similarity(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    """
    query_vec: (1024,)   doc_vecs: (N, 1024)   →  (N,)  ∈ [-1, 1]

    公式: cos(a, b) = dot(a, b) / (||a|| * ||b||)
    numpy 向量化: 一次算 N 个点积,比 for 循环快 100 倍.
    """
    dot = query_vec @ doc_vecs.T                        # (N,)
    q_norm = np.linalg.norm(query_vec)                  # scalar
    d_norms = np.linalg.norm(doc_vecs, axis=1)          # (N,)
    return dot / (q_norm * d_norms)


class Retriever:
    """
    双塔检索器. 启动时对全部 chunk 建 embedding 索引,search() 时用余弦排序.

    调用示例:
        chunks = chunk_by_markdown_heading(load_document(config.DOC_PATH))
        texts = markdown_chunks_to_texts(chunks)
        retriever = Retriever(texts, cache_key="backend_guide_c")
        hits = retriever.search("怎么部署?", k=5)
        for h in hits:
            print(h.rank, h.score, h.chunk)
    """

    def __init__(self, chunks: list[str], cache_key: str | None = None) -> None:
        """
        chunks: chunk 文本列表 (纯 str,不接受 dict).
                策略 C 需先用 markdown_chunks_to_texts() 拍平.
        cache_key: embed 缓存文件名. None 时用 chunks 内容 hash 自动生成.
                   换文档必须换 cache_key,否则命中旧索引 (项目经验教训 #4).
        """
        if not chunks:
            raise ValueError("chunks 不能为空")
        self.chunks: list[str] = chunks
        self.cache_key: str = cache_key or self._auto_cache_key(chunks)
        self.chunk_vecs: np.ndarray = self._build_index()

    def _auto_cache_key(self, chunks: list[str]) -> str:
        """
        用 chunks 内容 hash 自动生成 cache key. 内容变了自动换缓存.
        避免手动传 cache_key 拼错导致命中旧索引.
        """
        joined = "\n---\n".join(chunks).encode("utf-8")
        digest = hashlib.md5(joined).hexdigest()[:12]
        return f"auto_{digest}"

    def _build_index(self) -> np.ndarray:
        """
        构建索引: 优先读缓存,miss 时调 API + 存缓存.
        缓存目录来自 config.EMBED_CACHE_DIR,不允许业务代码另指目录.
        """
        cache_file = config.EMBED_CACHE_DIR / f"{self.cache_key}.npy"
        if cache_file.exists():
            print(f"  [Retriever] Cache Hit: {self.cache_key}")
            return np.load(cache_file)

        print(f"  [Retriever] Cache Miss: {self.cache_key} ({len(self.chunks)} chunks) 调 API...")
        vecs = _embed_texts(self.chunks)
        np.save(cache_file, vecs)
        return vecs

    def search(self, query: str, k: int = config.TOP_K) -> list[RetrievedChunk]:
        """
        对 query 做 embedding,和索引里的 chunk 算余弦,返回 top-k.

        返回 RetrievedChunk dataclass 列表 (不再是 dict),
        字段: rank / score / chunk / original_index / embedding_score
        """
        if k <= 0:
            raise ValueError(f"k 必须 > 0,当前 k={k}")
        if k > len(self.chunks):
            k = len(self.chunks)  # 静默截断,不 raise —— 短文档小 chunk 集是正常情况

        query_vec = _embed_texts([query])[0]
        scores = _cosine_similarity(query_vec, self.chunk_vecs)
        top_indices = np.argsort(-scores)[:k]

        return [
            RetrievedChunk(
                rank=rank + 1,
                score=float(scores[idx]),
                chunk=self.chunks[idx],
                original_index=int(idx),
                embedding_score=float(scores[idx]),  # 冗余但语义清晰: rerank 层会覆盖 score,保留原始 embedding_score
            )
            for rank, idx in enumerate(top_indices)
        ]

    def __repr__(self) -> str:
        return (
            f"Retriever(chunks={len(self.chunks)}, "
            f"cache_key={self.cache_key!r}, "
            f"vec_shape={self.chunk_vecs.shape})"
        )
