"""
rag/config.py —— 集中配置 (类比 Spring 的 application.properties)

设计原则:
    - 所有魔法常量在这里定义,业务代码 import 使用,禁止在业务代码里 hard-code
    - 用 Path 而不是字符串,避免拼路径 bug (Day 5 踩过 python-AI/python-AI/ 双拼坑)
    - API key 走环境变量,禁止硬编码

Java 后端类比:
    这个文件就是 application.properties + @ConfigurationProperties 的合体版:
        cli.rag.top-k=3
        cli.rag.retrieve-k=5
        cli.rag.abstain.hard-threshold=0.30
"""
import os
from pathlib import Path

# ==== 路径配置 ==========================================================
# __file__ = python-AI/rag/config.py
# .parent = python-AI/rag/
# .parent.parent = python-AI/  ← 项目根,严格约束不外溢
PROJECT_ROOT: Path = Path(__file__).parent.parent
"""python-AI/ 项目根目录. 所有相对路径以此为基准."""

DOC_PATH: Path = PROJECT_ROOT / "mock_docs" / "backend_team_guide.md"
"""RAG 待检索的原始文档 (Day 5 中文测试语料)."""

EMBED_CACHE_DIR: Path = PROJECT_ROOT / ".embed_cache"
"""Embedding 结果缓存目录. 换文档必须清空 (项目经验教训 #4)."""


# ==== 检索超参 ==========================================================
TOP_K: int = 3
"""最终送入 LLM 的 chunk 数量. 太少 recall 低,太多 context 噪声大."""

RETRIEVE_K: int = 5
"""Rerank 之前 embedding 召回的候选数. 必须 > TOP_K 才有精排空间."""

RERANK_TOP_N: int = 3
"""Rerank 输出 top-N. 保持与 TOP_K 一致,方便和 no-rerank 路径对照."""


# ==== 拒答阈值 (双层护栏) ================================================
HARD_ABSTAIN_THRESHOLD: float = 0.30
"""
Hard abstain: embedding cos top1 < 此值直接拒答,连 LLM 都不调.
Day 3 实测校准值,基于 Zhipu embedding-2 + 中文 query + 英文文档场景.
换 embedding 模型或语料需重新校准 (项目经验教训 #3).
"""

SOFT_ABSTAIN_KEYWORDS: tuple[str, ...] = (
    "没有提到",
    "文档里没有",
    "无法回答",
    "不知道",
    "未提及",
)
"""Soft abstain: LLM 生成的 answer 命中任一关键词则视为 soft 拒答."""


# ==== 模型配置 ==========================================================
LLM_MODEL: str = "glm-4-flash"
"""生成层模型 (Day 3 起沿用)."""

REWRITE_MODEL: str = "glm-4-flash"
"""改写层模型. 生产可换更小的模型 (延迟敏感层)."""

EMBED_MODEL: str = "embedding-2"
"""Zhipu embedding 模型. 输出 1024 维."""

ZHIPU_RERANK_MODEL: str = "rerank"
"""Zhipu 自家 rerank 模型 (Day 5 实测无区分度,保留作对照反面教材)."""

BGE_RERANK_MODEL: str = "BAAI/bge-reranker-v2-m3"
"""BGE-reranker-v2-m3 本地模型. 多语言,568MB,生产标配."""

BGE_DEVICE: str = "mps"
"""
BGE 推理硬件设备.
    Apple Silicon → "mps"
    Nvidia GPU    → "cuda"
    Intel Mac     → "cpu"
项目硬约束: Apple M3 16GB (来自 user_profile).
"""


# ==== API 端点与鉴权 =====================================================
ZHIPU_API_KEY: str = os.getenv("ZHIPU_API_KEY", "")
"""Zhipu API key. 走环境变量,禁止硬编码."""

ZHIPU_BASE_URL: str = "https://open.bigmodel.cn/api/paas/v4"
"""Zhipu OpenAPI base URL (chat / embeddings / rerank 共用)."""

ZHIPU_RERANK_ENDPOINT: str = f"{ZHIPU_BASE_URL}/rerank"
"""Zhipu rerank 完整 URL (rerank 不在 OpenAI 兼容层里,得走原生 HTTP)."""


# ==== 运行时开关 ========================================================
DEFAULT_TIMEOUT: int = 30
"""HTTP 调用默认超时 (秒)."""

VERBOSE: bool = False
"""全局 verbose 开关. 生产 False, debug True."""


def validate_config() -> None:
    """
    启动时自检. 在 pipeline 初始化处调一次,fail-fast.
    类比 Spring 的 @PostConstruct + AssertUtils.
    """
    if not ZHIPU_API_KEY:
        raise RuntimeError(
            "ZHIPU_API_KEY 环境变量未设置. "
            "请在 shell 里执行: export ZHIPU_API_KEY=your_key"
        )
    if not DOC_PATH.exists():
        raise FileNotFoundError(f"文档不存在: {DOC_PATH}")
    if not EMBED_CACHE_DIR.exists():
        EMBED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    assert RETRIEVE_K >= TOP_K, "RETRIEVE_K 必须 >= TOP_K,否则 rerank 没有精排空间"
    assert 0 <= HARD_ABSTAIN_THRESHOLD <= 1, "阈值必须在 [0, 1]"
