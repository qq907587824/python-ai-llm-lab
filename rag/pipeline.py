"""
rag/pipeline.py —— RAGPipeline 编排类 (Phase 4 灵魂)

设计动机 (为什么现在需要一个类):
    Day 5 的 rag_answer_v3 是**函数式**编排,7 个参数,4 路开关用 (use_rewrite, use_rerank) 
    两个 bool 组合. 组件越加越多时,参数会爆炸 (加个 hybrid search 就要多个开关).

    面向对象化后:
        pipeline = RAGPipeline(
            retriever=retriever,
            generator=generator,
            hard_abstain=HardAbstain(),
            rewriter=None,           # 不传 = 不启用
            reranker=None,           # 不传 = 不启用
            soft_abstain=None,       # 不传 = 不启用
        )
        result = pipeline.answer("Rust 项目想接入这个服务?")
        print(result.answer)
        print(result.trace.retrieved[0].chunk)

    加新组件只需在构造函数里加参数,4 路对照实验通过构造不同实例实现,
    不用改 pipeline 内部代码 (开闭原则).

Java 后端类比:
    @Service
    class RAGPipeline {
        private final Retriever retriever;                 // 必需 (final)
        private final Generator generator;                  // 必需
        private final HardAbstain hardAbstain;             // 必需
        private final Optional<Rewriter> rewriter;         // 可选
        private final Optional<Reranker> reranker;         // 可选
        private final Optional<SoftAbstain> softAbstain;   // 可选

        // Spring 构造注入,不写 setter,组件依赖不可变
        public RAGPipeline(...) { ... }

        public RunResult answer(String query) { ... }
    }

    对比 4 路对照:
        RAGPipeline baseline = new RAGPipeline(retriever, gen, hard, null, null, null);
        RAGPipeline production = new RAGPipeline(retriever, gen, hard, rewriter, reranker, soft);

主编排流程 (6 步):
    Step 1: rewrite  (可选)     → effective_query
    Step 2: retrieve            → RetrievedChunk[]
    Step 3: hard_abstain 判断   → 走 embedding 层 top1 (rerank 尺度不同,不能套 embedding 阈值)
    Step 4: rerank   (可选)     → 覆盖 retrieved 排序,merge 保留 embedding_score
    Step 5: build_context → LLM
    Step 6: soft_abstain (可选) → 检测 LLM 输出关键词

Earned Secret (Day 5 灵魂):
    - hard_abstain 只判断 **embedding 层的 top1**,不判断 rerank 后的 top1.
      因为 rerank 分数尺度 (BGE sigmoid / Zhipu logits) 和 embedding cos 完全不同,
      套 embedding 阈值 (0.30) 会全部误拒或全部漏拒.
    - LLM 生成时用**原 query**,不用 rewritten_query. rewrite 只服务于 embedding 检索,
      让 LLM 看原始表述才符合用户意图.
"""
from __future__ import annotations

from typing import Optional

from rag import config
from rag.abstain import HardAbstain, SoftAbstain
from rag.generator import Generator, build_context
from rag.reranker import Reranker, RerankHit
from rag.retriever import Retriever
from rag.rewriter import Rewriter
from rag.trace import AbstainReason, RetrievedChunk, RunResult, RunTrace


# ==== pipeline 别名分派 ==================================================
# 用 dict 显式列出 4 种组合,比 f"{'rewrite+' if ... else ''}..." 花式表达式清晰.
# Java 类比: Strategy 模式的 registry map, 加新组合就加一行,不改分派逻辑.
_PIPELINE_NAMES: dict[tuple[bool, bool], str] = {
    (False, False): "baseline",
    (True,  False): "rewrite-only",
    (False, True):  "rerank-only",
    (True,  True):  "rewrite+rerank",
}


class RAGPipeline:
    """
    RAG 主编排类. 通过构造注入 6 个组件 (3 必需 + 3 可选),answer(query) 一次调用返回完整结果.

    调用示例 (4 路对照):
        retriever = Retriever(chunks)
        generator = Generator()
        hard = HardAbstain()

        # 路 1: baseline
        p1 = RAGPipeline(retriever, generator, hard)

        # 路 2: rewrite-only
        p2 = RAGPipeline(retriever, generator, hard, rewriter=Rewriter())

        # 路 3: rerank-only
        p3 = RAGPipeline(retriever, generator, hard, reranker=BgeLocalReranker())

        # 路 4: 生产版
        p4 = RAGPipeline(
            retriever, generator, hard,
            rewriter=Rewriter(prompt_version="v1"),
            reranker=BgeLocalReranker(),
            soft_abstain=SoftAbstain(),
        )

        for p in [p1, p2, p3, p4]:
            result = p.answer("Rust 项目想接入这个服务?")
            print(p.pipeline_name, result.trace.top1_score, result.abstained)
    """

    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        hard_abstain: HardAbstain,
        rewriter: Optional[Rewriter] = None,
        reranker: Optional[Reranker] = None,
        soft_abstain: Optional[SoftAbstain] = None,
        verbose: bool = False,
    ) -> None:
        """
        构造注入依赖. 必需组件用位置参数强制传,可选组件用 keyword-only.

        Java 类比: 相当于 Spring 的 @Autowired 构造函数, 必需依赖不能 null,
                  可选依赖用 Optional<T> 包装.
        """
        self.retriever = retriever
        self.generator = generator
        self.hard_abstain = hard_abstain
        self.rewriter = rewriter
        self.reranker = reranker
        self.soft_abstain = soft_abstain
        self.verbose = verbose

    @property
    def pipeline_name(self) -> str:
        """
        自动推断 pipeline 别名,4 路对照实验时不用手动传标签.
        用 (has_rewriter, has_reranker) tuple 分派 dict,加新维度只需扩 tuple.
        """
        key = (self.rewriter is not None, self.reranker is not None)
        return _PIPELINE_NAMES[key]

    # ==== 主编排入口 =====================================================
    def answer(self, query: str) -> RunResult:
        """
        跑一次完整 RAG pipeline,返回 (answer, abstained, trace) 三合一.

        流程见模块顶注释. trace 每一层都填,便于 eval 层归因分析.
        """
        trace = RunTrace(original_query=query)

        if self.verbose:
            print(f"\n{'='*70}\n[Pipeline] {self.pipeline_name}\n[Query]    {query}\n{'='*70}")

        # ---- Step 1: Rewrite (可选) ----
        effective_query = query
        if self.rewriter is not None:
            effective_query = self.rewriter.rewrite(query)
            trace.rewritten_query = effective_query
        trace.effective_query = effective_query

        # ---- Step 2: Retrieve (K 值根据是否 rerank 动态) ----
        # 有 reranker → K = RETRIEVE_K (=5),多召回给 rerank 挑
        # 无 reranker → K = TOP_K (=3),直接送 LLM
        k = config.RETRIEVE_K if self.reranker is not None else config.TOP_K
        retrieved = self.retriever.search(effective_query, k=k)
        trace.retrieved = retrieved

        if self.verbose:
            print(f"\n[Embedding Top-{k}]")
            for r in retrieved:
                heading = r.chunk.split("\n")[0][:50]
                print(f"  rank={r.rank}  cos={r.score:.4f}  {heading}")

        # ---- Step 3: Hard abstain (只判断 embedding 层 top1,不判断 rerank 后的) ----
        # 理由: hard_abstain.threshold 是按 embedding cos 校准的,rerank 分数尺度不同,
        #       在 rerank 之前判断可以保证阈值语义一致.
        embedding_top1 = retrieved[0].score if retrieved else 0.0
        should_hard_abstain, hard_reason = self.hard_abstain.should_abstain(embedding_top1)
        if should_hard_abstain:
            trace.hard_abstained = True
            trace.abstain_reason = AbstainReason.HARD_THRESHOLD
            trace.top1_score = embedding_top1
            if self.verbose:
                print(f"\n[Hard Abstain] {hard_reason}")
            return RunResult(
                answer=f"文档里没有提到这个信息。({hard_reason})",
                abstained=True,
                trace=trace,
                pipeline_name=self.pipeline_name,
            )

        # ---- Step 4: Rerank (可选) ----
        # 有 reranker: 让 rerank 覆盖排序,merge 保留 embedding_score 供 debug
        # 无 reranker: 直接砍到 TOP_K
        if self.reranker is not None:
            docs = [r.chunk for r in retrieved]
            hits = self.reranker.rerank(effective_query, docs, top_n=config.RERANK_TOP_N)
            final = self._merge_embed_and_rerank(retrieved, hits)
            trace.reranked = final
        else:
            final = retrieved[:config.TOP_K]

        trace.top1_score = final[0].score if final else 0.0

        # ---- Step 5: Build context + LLM 生成 ----
        # 注意: LLM 用原 query,rewrite 只服务检索层
        context = build_context(final)
        trace.context = context
        trace.context_length = len(context)

        if self.verbose:
            print(f"\n[Context] {len(context)} chars, top1_score={trace.top1_score:.4f}")

        answer = self.generator.generate(query, context)

        # ---- Step 6: Soft abstain (可选) ----
        if self.soft_abstain is not None:
            is_soft, matched_kw = self.soft_abstain.check(answer)
            if is_soft:
                trace.soft_abstained = True
                trace.abstain_reason = AbstainReason.SOFT_KEYWORD
                if self.verbose:
                    print(f"\n[Soft Abstain] matched keyword: {matched_kw!r}")
                return RunResult(
                    answer=answer,
                    abstained=True,
                    trace=trace,
                    pipeline_name=self.pipeline_name,
                )

        return RunResult(
            answer=answer,
            abstained=False,
            trace=trace,
            pipeline_name=self.pipeline_name,
        )

    # ==== 辅助方法 ========================================================
    @staticmethod
    def _merge_embed_and_rerank(
        retrieved: list[RetrievedChunk],
        hits: list[RerankHit],
    ) -> list[RetrievedChunk]:
        """
        把 embedding 召回和 rerank 结果 join 起来,产出统一的 RetrievedChunk 列表.

        字段变化:
            rank            → 用 rerank 后的新 rank (1-based)
            score           → 用 rerank 打的 relevance_score (覆盖 embedding cos)
            chunk           → 从 retrieved[hit.index] 带出原文
            original_index  → 从 retrieved[hit.index] 带出原始 chunk 索引
            embedding_score → 保留 retrieved 里的 embedding cos,供 debug/eval 观察改动幅度

        Java 类比: 相当于把 List<EmbedHit> 和 List<RerankHit> 按 index join,
                  产出 List<FinalHit> —— 就是 stream.map(collect) 的 Python 版.
        """
        merged: list[RetrievedChunk] = []
        for new_rank, hit in enumerate(hits, start=1):
            original = retrieved[hit["index"]]
            merged.append(RetrievedChunk(
                rank=new_rank,
                score=hit["relevance_score"],       # 主 score 换成 rerank 打的
                chunk=original.chunk,                # chunk 原样带出
                original_index=original.original_index,
                embedding_score=original.embedding_score,  # 保留原始 embedding 分
            ))
        return merged

    def __repr__(self) -> str:
        return (
            f"RAGPipeline(name={self.pipeline_name!r}, "
            f"rewriter={self.rewriter!r}, "
            f"reranker={self.reranker!r}, "
            f"soft_abstain={self.soft_abstain is not None})"
        )
