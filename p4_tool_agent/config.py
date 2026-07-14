"""
p4_tool_agent/config.py —— P4 Tool-Use Agent 配置中心

设计原则 (沿用 rag/config.py 的约束):
    - 所有魔法常量在此定义,业务代码 import 使用,禁止 hard-code
    - 用 Path 而不是字符串
    - API key / token 走环境变量

对齐 P3:
    - P3 有 rag/config.py,P4 独立一份 p4_tool_agent/config.py
    - 两份配置**允许重复**(ZHIPU_API_KEY 等),不抽公共层
    - 元决策见 P4_ToolUse_Agent.md §13 (P3 P4 是两个独立项目)

Java 后端类比:
    这个文件 = Spring 项目的 application.properties + @ConfigurationProperties.
    每个独立微服务各自一份配置,不做跨项目共享.
"""
import os
from pathlib import Path


# ==== 路径配置 ==========================================================
# __file__ = python-AI/p4_tool_agent/config.py
# .parent = python-AI/p4_tool_agent/
# .parent.parent = python-AI/  ← Python 项目根
PROJECT_ROOT: Path = Path(__file__).parent.parent
"""python-AI/ 项目根目录."""

P4_MODULE_ROOT: Path = Path(__file__).parent
"""p4_tool_agent/ 模块根."""

P4_CACHE_DIR: Path = P4_MODULE_ROOT / ".cache"
"""P4 运行时缓存 (memory 存储 / trace 落盘). 已加 .gitignore."""


# ==== Obsidian 侧配置 ===================================================
OBSIDIAN_VAULT_PATH: Path = Path("/Users/bytedance/Documents/Obsidian Vault")
"""Obsidian vault 根目录. Preflight 已验证 (D1 前实测 agent/ 下 5 个 .md)."""

OBSIDIAN_AGENT_DIR: Path = OBSIDIAN_VAULT_PATH / "agent"
"""笔记主目录. tool 默认 scope 在此下."""

OBSIDIAN_SECTION_HEADING_LEVELS: tuple[int, ...] = (3, 4)
"""
Section 切分的 markdown 标题层级 (### / ####).
决策依据: agent 学习笔记.md / 面试可用话术.md 都用 H3 切条目 (### D14. xxx).
换新知识库需重新校准 (类比 D6 阈值必须实测校准).
"""

OBSIDIAN_SNIPPET_LENGTH: int = 50
"""
search_notes 返回 snippet 的字符数上限. 主动分级返回,压 context.

D2 反证实验: 从 200 → 50 (2026-07-13).
验证假设: snippet 长度决定 LLM 是否深入调 read_section.
D2 实测 200 字时 LLM 从来不追问,砍到 50 字看是否触发第二层调用.
"""


# ==== Local Git 侧配置 (D3 决策: 本地 git 替代远程 GitHub) ==============
# 决策历史见 P4_ToolUse_Agent.md §3.3:
#   D3 preflight 时发现 gh CLI "假成功但空" (qq907587824 公开 events = []),
#   改用本地 git subprocess. 面试可讲的教科书案例.

KNOWN_REPOS: tuple[str, ...] = (
    str(PROJECT_ROOT),
)
"""
list_local_repos 从此读. 目前只挂 python-AI/ 自己.
D3 之后可扩到 cli/ 上层等其他仓, 加入前必须实测 git log 有真数据.
"""

GIT_DEFAULT_DAYS: int = 7
"""list_local_commits 默认时间窗口."""

GIT_CMD_TIMEOUT: int = 15
"""git 子进程超时 (秒). 比 gh CLI 短一半, 本地调用远快于远程 API."""

GIT_DIFF_MAX_LINES: int = 500
"""read_commit_diff 返回的最大行数, 防止大 commit 爆 context (D22 flag)."""

GIT_MAX_DAYS: int = 365
"""list_local_commits 允许的最大回溯天数 (前置校验用)."""


# ==== Agent Loop 配置 ===================================================
MAX_ITERATIONS: int = 5
"""ReAct loop 最大迭代次数. 超限 fail (对齐 C1 学习笔记'失控四维')."""

DEFAULT_TIMEOUT: int = 30
"""HTTP / 子进程调用默认超时 (秒)."""

VERBOSE: bool = False
"""全局 verbose 开关. 生产 False, debug True."""


# ==== LLM 配置 ==========================================================
LLM_MODEL: str = "glm-4-flash"
"""生成层模型 (沿用 P3 rag/config.py 同名常量)."""

ZHIPU_API_KEY: str = os.getenv("ZHIPU_API_KEY", "")
"""Zhipu API key. 走环境变量, 禁止硬编码."""

ZHIPU_BASE_URL: str = "https://open.bigmodel.cn/api/paas/v4"
"""Zhipu OpenAPI base URL."""


# ==== 验证 ==============================================================
def validate_config() -> None:
    """
    启动时自检. fail-fast.
    类比 Spring 的 @PostConstruct + AssertUtils.
    """
    if not ZHIPU_API_KEY:
        raise RuntimeError(
            "ZHIPU_API_KEY 环境变量未设置. "
            "请在 shell 里执行: export ZHIPU_API_KEY=your_key"
        )
    if not OBSIDIAN_VAULT_PATH.exists():
        raise FileNotFoundError(
            f"Obsidian vault 不存在: {OBSIDIAN_VAULT_PATH}. "
            f"请检查 config.OBSIDIAN_VAULT_PATH 是否正确."
        )
    if not OBSIDIAN_AGENT_DIR.exists():
        raise FileNotFoundError(
            f"Obsidian agent 目录不存在: {OBSIDIAN_AGENT_DIR}."
        )
    if not P4_CACHE_DIR.exists():
        P4_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    assert MAX_ITERATIONS >= 1, "MAX_ITERATIONS 必须 >= 1"
    assert OBSIDIAN_SNIPPET_LENGTH > 0, "SNIPPET_LENGTH 必须 > 0"
