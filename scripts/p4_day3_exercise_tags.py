"""
scripts/p4_day3_exercise_tags.py —— Python 语法练习: list_local_tags

目标:
    实现一个 tool, 列出指定 git 仓库的所有 tag, 按创建时间倒序.
    对应终端命令: git tag --list --sort=-creatordate

复用:
    - _run_git 从 p4_tool_agent.tools.git 里 import (不要重新造)
    - _validate_repo_path 也是, 保持前置校验一致

练习要点 (对齐今晚讲的 15 条语法):
    1. 函数签名的类型注解
    2. 海象运算符做前置校验
    3. args list 构造
    4. 关键字参数调 _run_git
    5. dict 下标 vs .get 判断成功失败
    6. str.strip() / str.split("\n")
    7. list 推导式 (list comprehension) —— 今晚没细讲, 提示写在下面
    8. len() 内置函数
    9. 返回统一 {ok, data, count} 结构

跑法:
    .venv/bin/python -m scripts.p4_day3_exercise_tags
"""
from __future__ import annotations

import json
from typing import Any

from p4_tool_agent import config
# _run_git 和 _validate_repo_path 都是模块内部函数 (前缀 _),
# 但在同一个项目里"练习"跨模块调用是允许的.
from p4_tool_agent.tools.git import _run_git, _validate_repo_path


def list_local_tags(repo_path: str) -> dict[str, Any]:
    """
    列出仓库所有 tag, 按创建时间倒序.

    Args:
        repo_path: 仓库绝对路径

    Returns:
        成功: {"ok": True, "data": ["v1.0.0", "v0.9", ...], "count": N}
        失败: {"ok": False, "error": <slug>, "hint": <str>, "retryable": <bool>}
    """
    # ---- 步骤 1: 前置校验 repo_path ---------------------------------
    # 提示: 用海象运算符调 _validate_repo_path(repo_path),
    # 如果返回不为 None 就直接 return 掉.
    # TODO 1:
    if err := _validate_repo_path(repo_path):
        return err

    # ---- 步骤 2: 构造 git tag 命令的 args ----------------------------
    # 目标终端命令: git tag --list --sort=-creatordate
    # 提示: _run_git 会自动补 "git" 前缀, 所以 args 里不用写 "git".
    #       每个"空格分隔的独立单元"是一个 list 元素.
    # TODO 2:
    args = ["tag", "--list", "--sort=-creatordate"]

    # ---- 步骤 3: 调 _run_git 拿结果 ----------------------------------
    # 提示: _run_git(args, cwd=repo_path)
    #       返回 dict, 用 res["ok"] 判断成功失败.
    #       失败时 res 里已经带好 error/hint/retryable, 直接 return res.
    # TODO 3:
    res = _run_git(args,cwd=repo_path)
    if not res["ok"]:
        return res

    # ---- 步骤 4: 拿 stdout, 处理"没 tag"的情况 -----------------------
    # 提示: res["stdout"] 是原始 str, 需要 .strip() 去掉首尾 \n.
    #       如果 strip 之后是空串, 说明这个仓一个 tag 都没有,
    #       返回 {"ok": True, "data": [], "count": 0}.
    # TODO 4:
    stdout = res["stdout"].strip()
    if not stdout:
        return {"ok": True, "data": [], "count": 0}


    # ---- 步骤 5: 按 "\n" 切成 tag list -------------------------------
    # 提示: 每一行就是一个 tag. 用 str.split("\n") 切.
    #       也可以顺手 .strip() 每一行, 防御空白 (选做, 用 list 推导式):
    #           tags = [line.strip() for line in stdout.split("\n") if line.strip()]
    #       list 推导式 = [表达式 for 变量 in 可迭代对象 if 过滤条件]
    #       等价的普通写法:
    #           tags = []
    #           for line in stdout.split("\n"):
    #               if line.strip():
    #                   tags.append(line.strip())
    # TODO 5:
    tags = [line.strip() for line in stdout.split("\n") if line.strip()]

    # ---- 步骤 6: 返回统一结构 ----------------------------------------
    # TODO 6:
    return {"ok": True, "data": tags, "count": len(tags)}


# =========================================================================
# 冒烟测试: 跑 3 个 case 验证你的实现
# =========================================================================


def _print_case(title: str, result: dict) -> None:
    print(f"\n{'=' * 60}")
    print(f"[{title}]")
    print(f"{'=' * 60}")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> None:
    repo = config.KNOWN_REPOS[0]

    # Case 1: happy path (python-AI 目前没有 tag, 应返回空 list)
    _print_case("CASE.1 list_local_tags(python-AI)", list_local_tags(repo))

    # Case 2: 前置校验 —— 不存在的路径
    _print_case(
        "CASE.2 repo_not_found",
        list_local_tags("/tmp/definitely_not_a_repo"),
    )

    # Case 3: 前置校验 —— 存在但不是 git 仓
    _print_case(
        "CASE.3 not_a_git_repo",
        list_local_tags("/tmp"),
    )


if __name__ == "__main__":
    main()
