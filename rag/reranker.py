"""
rag/reranker.py —— Cross-encoder 精排层

从 Day 5 迁移而来. 核心设计: **抽象基类 + 多实现** —— Pipeline 只依赖 Reranker
接口,具体用 ZhipuReranker 还是 BgeLocalReranker 由配置决定.

Java 后端类比:
    interface Reranker {
        List<RerankHit> rerank(String query, List<String> docs, int topN);
    }
    @Service class BgeLocalReranker implements Reranker { ... }
    @Service class ZhipuReranker    implements Reranker { ... }

    Spring 里通过 @Qualifier 或 @Primary 选实现,Python 通过构造函数注入.
    这就是**依赖倒置原则** (DIP) —— 高层模块 (Pipeline) 不依赖低层实现 (BGE/Zhipu),
    双方都依赖抽象 (Reranker).

Earned Secret (来自 D11 / D12):
    - Rerank 的价值只在 embedding 召回不准时才体现. baseline recall@3 > 80% 就不用上.
    - BGE 绝对分数和相对排序是两个独立信号. 分数低但排序对是常态,别用硬阈值 abstain.
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import TypedDict, Optional
import numpy as np
import requests

from rag import config


# ==== 数据契约 (跨实现共享) ==============================================
class RerankHit(TypedDict):
    """
    Rerank 单条结果.
    用 TypedDict 而不是 dataclass —— API 直接返回这个结构,
    避免每次调用都要一次 dict→dataclass 转换. 契约层用 TypedDict 最合适.

    Java 类比: 相当于 DTO,只做数据传输不做行为.
    """
    index: int              # 该文档在**输入 documents 列表**里的位置
    relevance_score: float  # rerank 打的分


# ==== 抽象基类 (interface Reranker) ======================================
class Reranker(ABC):
    """
    Reranker 抽象基类. 所有 rerank 实现的统一契约.

    Python 里 ABC (Abstract Base Class) 相当于 Java 的 interface + abstract class:
        - @abstractmethod 装饰的方法子类必须实现,否则实例化时 raise TypeError
        - 可以有默认实现的方法 (非 @abstractmethod)
    """

    @abstractmethod
    def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int = config.RERANK_TOP_N,
    ) -> list[RerankHit]:
        """
        对 (query, documents) 做精排,返回 top_n 结果.

        约定:
            - 返回按 relevance_score 降序
            - 每条含原 documents 里的 index,方便调用方 join 回原数据
            - top_n 大于 len(documents) 时静默截断
        """
        ...

    @property
    def name(self) -> str:
        """实现的可读名字,用于日志和 trace."""
        return self.__class__.__name__


# ==== 实现 A: Zhipu Rerank API ===========================================
class ZhipuReranker(Reranker):
    """
    Zhipu GLM-rerank API 客户端.

    Day 5 实测发现:
        - 必须传 return_raw_scores=True,否则分数被 sigmoid 压到 0.99+ 全贴顶,失去区分度
        - 拿到的是 raw logits,范围一般 [-5, 15],不是 [0, 1] 概率
    """

    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int = config.RERANK_TOP_N,
    ) -> list[RerankHit]:
        top_n = min(top_n, len(documents))
        body = {
            "model": config.ZHIPU_RERANK_MODEL,
            "query": query,
            "documents": documents,
            "top_n": top_n,
            "return_documents": False,
            "return_raw_scores": True,   # 关键: 拿 raw logits 才有区分度
        }
        headers = {
            "Authorization": f"Bearer {config.ZHIPU_API_KEY}",
            "Content-Type": "application/json",
        }
        resp = requests.post(
            config.ZHIPU_RERANK_ENDPOINT,
            json=body,
            headers=headers,
            timeout=config.DEFAULT_TIMEOUT,
        )
        resp.raise_for_status()
        results: list[RerankHit] = resp.json()["results"]

        # Sanity check: 分数区分度
        if self.verbose or results:
            scores = [r["relevance_score"] for r in results]
            score_range = max(scores) - min(scores) if scores else 0
            if score_range < 0.1:
                print(
                    f"  [WARN][Zhipu] Rerank 分数区分度过低 range={score_range:.4f}, "
                    f"检查是否传了 return_raw_scores=True"
                )

        if self.verbose:
            print(f"  [ZhipuReranker] q={query[:40]!r} → {len(results)} hits")
            for r in results:
                print(f"    idx={r['index']:>2}  score={r['relevance_score']:.4f}")

        return results


# ==== 实现 B: BGE 本地 rerank (生产标配) ==================================
# 模块级模型缓存 —— 懒加载单例,类比 Spring 的 @Bean @Lazy.
# 首次加载 ~568MB 到 MPS,耗时 3-5 秒;后续调用秒过.
_bge_model_cache: dict[str, "CrossEncoder"] = {}  # type: ignore  # noqa: F821


def _get_bge_model(model_name: str, device: str):
    """懒加载 + 全局缓存 BGE CrossEncoder."""
    from sentence_transformers import CrossEncoder  # 局部 import,避免装了 rag 但没装 sentence-transformers 时 crash

    cache_key = f"{model_name}|{device}"
    if cache_key not in _bge_model_cache:
        print(f"  [BGE] 首次加载 {model_name} 到 {device} (可能要 30s-3min)...")
        _bge_model_cache[cache_key] = CrossEncoder(model_name, device=device, max_length=512)
        print(f"  [BGE] 模型加载完毕")
    return _bge_model_cache[cache_key]


class BgeLocalReranker(Reranker):
    """
    BGE-reranker-v2-m3 本地推理版.

    对比 ZhipuReranker:
        + 零 API 成本,本地跑
        + 多语言原生支持
        - 首次加载慢 (30s-3min 下载 + 加载)
        - 需要 sentence-transformers + torch 依赖 (mps/cuda/cpu)
    """

    def __init__(
        self,
        model_name: str = config.BGE_RERANK_MODEL,
        device: str = config.BGE_DEVICE,
        verbose: bool = False,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.verbose = verbose

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int = config.RERANK_TOP_N,
    ) -> list[RerankHit]:
        model = _get_bge_model(self.model_name, self.device)

        # Step 1: 构造 (query, doc) pair 列表
        pairs = [(query, doc) for doc in documents]

        # Step 2: CrossEncoder.predict() 返回 numpy array,和 pairs 一一对应
        scores = model.predict(pairs)

        # Step 3: 降序取 top_n
        top_n = min(top_n, len(documents))
        top_indices = np.argsort(-scores)[:top_n]

        results: list[RerankHit] = [
            {"index": int(idx), "relevance_score": float(scores[idx])}
            for idx in top_indices
        ]

        if self.verbose:
            all_scores = [float(s) for s in scores]
            score_range = max(all_scores) - min(all_scores)
            print(
                f"  [BgeLocalReranker] q={query[:40]!r} → {len(results)} hits, "
                f"range={score_range:.4f} (max={max(all_scores):.4f} min={min(all_scores):.4f})"
            )
            for r in results:
                print(f"    idx={r['index']:>2}  score={r['relevance_score']:.4f}")

        return results
