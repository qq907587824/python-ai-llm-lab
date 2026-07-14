"""tools 包出口. 统一从 registry 引用, 避免下游 import 老的 mock.TOOL_DISPATCH."""
from p4_tool_agent.tools.registry import (
    ALL_SCHEMAS,
    TOOL_DISPATCH,
    available_tools,
    get_tool,
)

__all__ = ["ALL_SCHEMAS", "TOOL_DISPATCH", "available_tools", "get_tool"]
