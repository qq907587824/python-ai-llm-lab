"""
rag/chunker.py —— 文档切分层

从 Day 1 迁移而来. 保留 3 种策略,让 Retriever 能选:
    A. 固定长度         —— 简单基线,破坏语义边界
    B. 固定长度 + overlap —— 缓解边界问题,索引膨胀
    C. 按 Markdown 标题  —— 尊重作者手工切分,生产首选

工业级 RAG 通常是 "structural then recursive":先按结构切,超长再固定长度切.
本模块目前只提供纯策略,组合逻辑留给未来 Phase.

设计原则:
    - 纯函数模块,无状态,方便测试
    - 三个策略签名一致: (text: str, **kwargs) -> list[str]
      策略 C 内部拼 heading+content 成 str 再返回,让下游 embedding/retriever 不用关心结构差异
"""
from __future__ import annotations

from pathlib import Path


def load_document(path: str | Path) -> str:
    """读整个文档到一个字符串. 显式指定 utf-8 避免跨平台编码问题."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def chunk_by_fixed_size(text: str, chunk_size: int = 500) -> list[str]:
    """
    策略 A: 每 chunk_size 字符切一刀. 不管语义边界.

    Trade-off:
        + 实现最简单
        - 破坏两类边界: 句子中间 / 语义单元 (代码块/表格)
    """
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def chunk_by_fixed_size_with_overlap(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[str]:
    """
    策略 B: 固定长度 + overlap. 相邻片共享 overlap 字符.

    步长公式: step = chunk_size - overlap
        chunk_size=500, overlap=100 → step=400
        chunk 0: text[0:500]
        chunk 1: text[400:900]
        ...

    Trade-off:
        + 缓解句子被切断的问题 (下一片能补上)
        - 索引膨胀 ~33% (overlap 部分被存两次)
    """
    if overlap >= chunk_size:
        raise ValueError(f"overlap ({overlap}) 必须 < chunk_size ({chunk_size})")
    step = chunk_size - overlap
    return [text[i : i + chunk_size] for i in range(0, len(text), step)]


def chunk_by_markdown_heading(text: str) -> list[dict]:
    """
    策略 C: 按 ## 标题切. 返回结构化 [{heading, content}, ...].

    简化版: 直接按 '## ' 切,只处理 ## 级标题.
    生产版应该用 re.split 处理 #/##/### 混合层级 (Phase 2 保持简化,后续可扩).

    边界处理: 如果 text 以 '## ' 开头,split 会产生一个空首片,
             要跳过. 反之若 text 以 '# 一级标题' 开头,前置内容当作
             无 heading 的 chunk 丢弃 (符合 Day 5 语料结构).

    Trade-off:
        + 语义最干净 (作者手工切分)
        - chunk 大小不可控 (取决于文档标题分布)
    """
    chunks: list[dict] = []
    # 用 '## ' (含空格) 作为分隔符, 避免首片带 '## ' 前缀
    # 相当于把 text 想象成: [preamble] ## [heading1]\n[content1] ## [heading2]\n[content2]
    parts = text.split("## ")
    # parts[0] 是前置内容 (## 之前的部分), 通常是 # 一级标题, 跳过
    for raw in parts[1:]:
        stripped = raw.strip()
        if not stripped:
            continue
        # 只切 1 次,得到 [标题行, 剩余全部]
        lines = stripped.split("\n", 1)
        heading = lines[0].strip()
        content = lines[1].strip() if len(lines) > 1 else ""
        chunks.append({"heading": heading, "content": content})
    return chunks


def markdown_chunks_to_texts(chunks: list[dict]) -> list[str]:
    """
    把策略 C 的 [{heading, content}] 拼成 [str],让下游 embedding 用.

    格式: '{heading}\\n{content}'  —— heading 参与 embedding 有助于语义 anchor,
    是 Day 2 实测策略 C 分数最高的关键因素之一.
    """
    return [f"{c.get('heading', '')}\n{c.get('content', '')}" for c in chunks]
