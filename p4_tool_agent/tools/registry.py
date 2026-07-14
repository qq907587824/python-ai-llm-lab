"""
p4_tool_agent/tools/registry.py —— Tool 统一分派与注册 (D3 Phase 3 交付)

设计:
    单一注册表, 一处修改多处生效. 加新 tool 只改这一个文件.

Java 类比:
    - TOOL_DISPATCH  = @Component 注册的 Bean map
    - ALL_SCHEMAS   = OpenAPI YAML 汇总
    - ToolCallResult = ResponseEntity<T> (统一响应体)

Contract:
    - 所有 tool 函数返回 dict (成功走 data 分支, 失败走 error 分支)
    - 老的 mock 函数返回 list/dict 不带 ok 字段, registry 层不强制包装, 保持向后兼容
    - 新加的 git tool 一律返回 {ok, data|error, hint, retryable} 结构 (D3 起契约)
"""
from __future__ import annotations

from typing import Any, Callable

from p4_tool_agent.tools import git as git_tools
from p4_tool_agent.tools import mock as mock_tools
from p4_tool_agent.tools.schemas import ALL_SCHEMAS


# ==== 分派表 =============================================================

TOOL_DISPATCH: dict[str, Callable[..., Any]] = {
    # Obsidian (D2 mock 继承)
    "search_notes": mock_tools.search_notes,
    "read_section": mock_tools.read_section,
    "create_note": mock_tools.create_note,
    # Local Git (D3 新增, 真实 subprocess)
    "list_local_repos": git_tools.list_local_repos,
    "list_local_commits": git_tools.list_local_commits,
    "read_commit_diff": git_tools.read_commit_diff,
}


def get_tool(name: str) -> Callable[..., Any] | None:
    """按名字取 tool 函数. 未知 tool 返回 None (由 ReAct loop 处理)."""
    return TOOL_DISPATCH.get(name)


def available_tools() -> list[str]:
    """列出当前所有已注册的 tool 名字. 用于未知 tool 错误提示."""
    return list(TOOL_DISPATCH.keys())


__all__ = ["TOOL_DISPATCH", "ALL_SCHEMAS", "get_tool", "available_tools"]
