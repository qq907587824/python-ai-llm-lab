"""
rag/rewriter.py —— Query 改写层

从 Day 4 迁移而来. 演进为 class 版本,让 Pipeline 可以依赖注入不同 prompt 版本
(v1 原版 / v2 保关键词版) 而不用改 pipeline 代码.

设计原则:
    - Rewriter 是**可选组件** —— pipeline.rewriter = None 就跳过整层
    - prompt version 通过构造函数注入 (类比 Spring 的 @Value 配置)
    - temperature=0 保证改写稳定,同 query 多次跑结果一致

Java 后端类比:
    @Service
    class Rewriter {
        private final String promptTemplate;  // 构造注入
        public String rewrite(String query) {
            return llm.chat(promptTemplate + query);
        }
    }

Earned Secret (来自 D10 / D13):
    Rewrite 是双刃剑 —— 平均提升召回分数,但可能丢原 query 的关键区分词,
    导致 "答非所问" 幻觉加剧. 所以生产环境的正确用法是 rewrite + reranker 双上.
"""
from __future__ import annotations

from openai import OpenAI
from rag import config


# ==== Prompt 版本管理 ====
# 各版本 prompt 是**行为契约** —— 改动会导致 embedding 分数漂移,
# 所以每次改必须重新做 A/B 对照实验 (Day 4.5 的 Earned Secret).

REWRITE_PROMPT_V1 = (
    "你是一个查询改写助手,专门为向量检索优化用户的中文问题。\n"
    "任务: 把中文问题改写成 3-8 个英文关键词短语,用于英文文档的向量检索。\n"
    "\n"
    "规则:\n"
    "1. 保留原意的核心概念,去掉口语化词 (怎么/如何/是什么)\n"
    "2. 使用文档常见的技术术语 (如 unit test / commit message / error handling)\n"
    "3. 只输出改写后的英文短语,不要解释,不要加引号或句号\n"
    "\n"
    "示例:\n"
    "输入: 怎么跑单元测试?\n"
    "输出: run unit tests command make\n"
    "\n"
    "输入: commit message 用什么格式?\n"
    "输出: commit message format conventional commits\n"
    "\n"
    "输入: 为什么错误信息要写得结构化?\n"
    "输出: structured error messages AI agents parse\n"
)

REWRITE_PROMPT_V2 = (
    "你是一个查询改写助手,专门为向量检索优化用户的中文问题。\n"
    "任务: 把中文问题改写成 3-8 个英文关键词短语,用于英文文档的向量检索。\n"
    "\n"
    "规则:\n"
    "1. 保留原意的核心概念,去掉口语化词 (怎么/如何/是什么)\n"
    "2. 使用文档常见的技术术语\n"
    "3. 只输出改写后的英文短语,不要解释,不要加引号或句号\n"
    "4. **【关键】保留原 query 里的所有限定名词** —— 用户强调的具体维度\n"
    "   (如'哪些**语言**' → 必须保留 'language')\n"
    "5. 输出**只能包含英文关键词**,不要中文,不要箭头,不要任何解释文字。\n"
    "\n"
    "示例:\n"
    "输入: 怎么跑单元测试?\n"
    "输出: run unit tests command make\n"
    "\n"
    "输入: CLI 支持哪些语言的调用方?\n"
    "输出: CLI supported programming languages callers\n"
)

_PROMPT_REGISTRY: dict[str, str] = {
    "v1": REWRITE_PROMPT_V1,
    "v2": REWRITE_PROMPT_V2,
}


_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=config.ZHIPU_API_KEY,
            base_url=config.ZHIPU_BASE_URL + "/",
        )
    return _client


class Rewriter:
    """
    Query 改写器. 用 LLM 把中文 query 转成 embedding-friendly 的英文关键词.

    调用示例:
        rewriter = Rewriter(prompt_version="v1")
        english_query = rewriter.rewrite("Rust 项目想接入这个服务?")
        # → "Rust integrate service steps"
    """

    def __init__(self, prompt_version: str = "v1", verbose: bool = False) -> None:
        if prompt_version not in _PROMPT_REGISTRY:
            raise ValueError(
                f"未知 prompt_version: {prompt_version!r}, "
                f"可选: {list(_PROMPT_REGISTRY.keys())}"
            )
        self.prompt_version = prompt_version
        self.system_prompt = _PROMPT_REGISTRY[prompt_version]
        self.verbose = verbose

    def rewrite(self, query: str) -> str:
        """把 query 改写成英文关键词. temperature=0 保证幂等."""
        resp = _get_client().chat.completions.create(
            model=config.REWRITE_MODEL,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": f"输入: {query}\n输出:"},
            ],
            temperature=0,
        )
        rewritten = resp.choices[0].message.content.strip()

        if self.verbose:
            print(f"  [Rewriter-{self.prompt_version}] {query!r} → {rewritten!r}")

        return rewritten

    def __repr__(self) -> str:
        return f"Rewriter(prompt_version={self.prompt_version!r})"
