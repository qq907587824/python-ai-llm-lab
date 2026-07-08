"""
rag/generator.py —— LLM 生成层

从 Day 3 迁移而来. 职责单一: 拿到 (query, context) 生成最终答案.

设计原则:
    - 只负责生成,不负责拒答判断 (abstain 在独立模块)
    - system prompt 里明确 abstain 指令,让 LLM 自己有 soft abstain 能力
    - build_context / build_messages / generate 三个方法各司其职,方便测试

Java 后端类比:
    @Service
    class Generator {
        public String generate(String query, String context) { ... }
    }

Earned Secret (来自 D8 / D9):
    - RAG 幻觉最阴险的形式是"答非所问",不是"瞎编" —— system prompt 里必须显式
      要求 LLM "判断 context 是否语义上真的回答了问题,不是字面沾边".
    - Citation 是 prompt **硬约束**,不是 LLM 的自然行为 —— 用"必须以 [chunk N] 结尾"
      的强制语气,不用"引用你用到的"这种建议语气.
"""
from __future__ import annotations

from openai import OpenAI
from rag import config
from rag.trace import RetrievedChunk


# ==== 常量 ==============================================================
MAX_CONTEXT_CHARS = 3000
"""拼进 prompt 的 context 上限,防 token 爆炸. 生产可调更大."""

DEFAULT_SYSTEM_PROMPT = (
    "你是一个基于给定文档的问答助手。规则:\n"
    "1. **只根据下面提供的 context 回答问题**。context 里没有的信息,一律回答"
    '"文档里没有提到这个信息",不要根据你的先验知识补充。\n'
    "2. 如果 context 明显和问题无关,直接回答"
    '"文档里没有提到这个信息",不要强行编造关联。\n'
    "3. 回答时**引用你用到的 chunk 编号**,格式: [chunk 1]、[chunk 2]。\n"
    "4. 回答保持简洁,不复述原文,提炼要点即可。"
)


# ==== 模块级 client (懒加载单例) =========================================
_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=config.ZHIPU_API_KEY,
            base_url=config.ZHIPU_BASE_URL + "/",
        )
    return _client


# ==== 纯函数: context / messages 构造 ===================================
def build_context(chunks: list[RetrievedChunk], max_chars: int = MAX_CONTEXT_CHARS) -> str:
    """
    把 top-k 召回的 chunk 拼成 context 字符串.
    每个 chunk 用 [chunk N] 标记,方便 LLM 引用回原 chunk.
    """
    parts: list[str] = []
    total = 0
    for hit in chunks:
        block = f"[chunk {hit.rank}] (score={hit.score:.3f})\n{hit.chunk}"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n\n---\n\n".join(parts)


def build_messages(query: str, context: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> list[dict]:
    """构造 OpenAI chat.completions 的 messages 数组."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Context:\n{context}\n\n---\n\n问题: {query}"},
    ]


# ==== 生成器类 ==========================================================
class Generator:
    """
    LLM 答案生成器. 调用 chat.completions,把 (query, chunks) 转成 answer.

    调用示例:
        gen = Generator()
        context = gen.build_context(hits)
        answer = gen.generate(query, context)
    """

    def __init__(
        self,
        model: str = config.LLM_MODEL,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        verbose: bool = False,
    ) -> None:
        self.model = model
        self.system_prompt = system_prompt
        self.verbose = verbose

    def generate(self, query: str, context: str) -> str:
        """给定 (query, context) 生成 answer 字符串."""
        messages = build_messages(query, context, self.system_prompt)
        resp = _get_client().chat.completions.create(
            model=self.model,
            messages=messages,
        )
        answer = resp.choices[0].message.content or ""

        if self.verbose:
            print(f"  [Generator] answer={answer[:80]!r}...")

        return answer

    def __repr__(self) -> str:
        return f"Generator(model={self.model!r})"
