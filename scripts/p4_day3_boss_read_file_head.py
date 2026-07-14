"""
scripts/p4_day3_boss_read_file_head.py —— Boss 题: read_file_head

目标:
    实现一个 tool, 拿指定仓库当前分支 (HEAD) 上某个文件的前 N 行内容.
    对应终端命令: git show HEAD:<file_path> | head -N

新语法/新知识点 (这次会遇到):
    1. 多参数前置校验 (repo_path + file_path + lines)
    2. subprocess stdout 切片 (list 切片 [:N])
    3. 目录路径的 "假成功" 陷阱 —— git show HEAD:<dir> 不报错但返回 tree 列表
    4. 输入 sanitization: file_path 不能包含 ..  或以 / 开头 (防目录穿越)

跑法:
    .venv/bin/python -m scripts.p4_day3_boss_read_file_head
"""
from __future__ import annotations

from ast import arg
import json
from typing import Any

from p4_tool_agent import config
from p4_tool_agent.tools.git import _run_git, _validate_repo_path


def read_file_head(
    repo_path: str,
    file_path: str,
    lines: int = 20,
) -> dict[str, Any]:
    """
    读仓库 HEAD 分支上某个文件的前 N 行.

    Args:
        repo_path: 仓库绝对路径
        file_path: 相对仓库根的文件路径 (如 "p4_tool_agent/config.py"),
                   **禁止**绝对路径 (以 / 开头) 或包含 ".."
        lines: 返回前多少行, 默认 20, 必须 >= 1

    Returns:
        成功: {
            "ok": True,
            "data": {
                "file_path": <str>,
                "content": <str>,          # 前 N 行的原文, 已用 \n join
                "line_count": <int>,       # 实际返回的行数 (可能 < lines, 文件本身短)
                "truncated": <bool>,       # 文件是否被截断 (还有更多行)
            }
        }
        失败: {"ok": False, "error": <slug>, "hint": <str>, "retryable": <bool>}
    """
    # ---- 步骤 1: 前置校验 repo_path (复用) ----------------------------
    # TODO 1: 用海象运算符调 _validate_repo_path.
    if err := _validate_repo_path(repo_path):
        return err

    # ---- 步骤 2: 前置校验 file_path -----------------------------------
    # 需求:
    #   - file_path 必须是非空 str
    #   - 禁止绝对路径 (不能以 "/" 开头)
    #   - 禁止 ".." (防目录穿越, 如 "../../etc/passwd")
    # 提示: 用普通 if 判断, 失败返回 {"ok": False, "error": "invalid_argument", "hint": ..., "retryable": True}
    # 这个校验没有单独抽函数, 因为只有这个 tool 用. 内联即可.
    # TODO 2:
    if not file_path or not isinstance(file_path, str):
        return {
            "ok": False,
            "error": "invalid_argument",
            "hint": f"file_path 必须是非空 str, 收到 {type(file_path).__name__}.",
            "retryable": True,
        }

    if file_path.startswith("/"):
        return {
            "ok": False,
            "error": "invalid_argument",
            "hint": f"file_path 必须不是绝对路径, 收到 {file_path}.",
            "retryable": True,
        }

    if ".." in file_path:
        return {
            "ok": False,
            "error": "invalid_argument",
            "hint": f"file_path 必须不包含 .., 收到 {file_path}.",
            "retryable": True,
        }

    # ---- 步骤 3: 前置校验 lines ---------------------------------------
    # 需求: 必须是 int, 且 >= 1. 上限不设 (文件可以很大, 由 truncation 逻辑保证).
    # 提示: 注意 bool 是 int 的子类, 要额外排除 bool.
    #       参考 tools/git.py 里 _validate_days 的写法.
    # TODO 3:
    if not isinstance(lines, int):
        return {
            "ok": False,
            "error": "invalid_argument",
            "hint": f"lines 必须是整数, 收到 {type(lines).__name__}.",
            "retryable": True,
        }
    if lines < 1:
        return {
            "ok": False,
            "error": "invalid_argument",
            "hint": f"lines 必须 >= 1, 收到 {lines}.",
            "retryable": True,
        }

    # ---- 步骤 4: 构造 git 命令 ----------------------------------------
    # 目标终端命令: git show HEAD:<file_path>
    # 提示: 一个字符串"HEAD:<file_path>"是**一个** args 元素, 不能拆.
    # TODO 4:
    args = ["show", f"HEAD:{file_path}"]

    # ---- 步骤 5: 调 _run_git, 处理失败 --------------------------------
    # TODO 5:
    res = _run_git(args, repo_path)
    if not res["ok"]:
        return res

    # ---- 步骤 6: 挡"假成功"陷阱 —— 目录路径 ---------------------------
    # 手动实测发现: `git show HEAD:<dir>` 不报错, 但 stdout 第一行是 "tree HEAD:<path>".
    # 我们需要检测这个前缀, 挡在 tool 层.
    # 提示:
    #   - 用 res["stdout"].startswith("tree ") 判断
    #   - 是目录的话返回 {"ok": False, "error": "is_directory", "hint": "file_path 是目录不是文件, 请传具体文件路径", "retryable": True}
    # TODO 6:
    stdout = res["stdout"]
    if stdout.startswith("tree "):
        return {
            "ok": False,
            "error": "is_directory",
            "hint": "file_path 是目录不是文件, 请传具体文件路径",
            "retryable": True,
        }

    # ---- 步骤 7: 切成 list, 拿前 N 行 ---------------------------------
    # 提示:
    #   - .splitlines() 或 .split("\n") 都行, .splitlines() 更好 (不会因末尾 \n 多一个空串)
    #   - list 切片 [:lines] 拿前 N 个
    #   - truncated = 原始行数 > lines
    # TODO 7:
    all_lines = stdout.splitlines()
    total = len(all_lines)
    head_lines = all_lines[:lines]
    truncated = total > lines

    # ---- 步骤 8: 拼回字符串 + 返回统一结构 ----------------------------
    # 提示:
    #   - "\n".join(list_of_str) 把 list 拼成字符串
    #   - content 里可以在结尾加 "[TRUNCATED at N lines...]" 提示 (可选)
    # TODO 8:
    content = "\n".join(head_lines)
    if truncated:
        content += f"\n[TRUNCATED: 只显示了 {lines}/{total} 行]"

    return {
        "ok": True,
        "data": {
            "file_path": file_path,
            "content": content,
            "line_count": lines,
            "truncated": truncated,
        },
    }


# =========================================================================
# 冒烟测试: 6 个 case, 逐一验收
# =========================================================================


def _print_case(title: str, result: dict) -> None:
    print(f"\n{'=' * 62}")
    print(f"[{title}]")
    print(f"{'=' * 62}")
    # content 可能很长, 截一下
    if "data" in result and isinstance(result["data"], dict) and "content" in result["data"]:
        data = result["data"].copy()
        c = data["content"]
        data["content"] = c[:200] + ("..." if len(c) > 200 else "")
        result = {**result, "data": data}
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> None:
    repo = config.KNOWN_REPOS[0]

    # ---- Happy path ----
    _print_case(
        "HAPPY.1 config.py 前 10 行",
        read_file_head(repo, "p4_tool_agent/config.py", lines=10),
    )
    _print_case(
        "HAPPY.2 README.md 前 5 行",
        read_file_head(repo, "README.md", lines=5),
    )
    _print_case(
        "HAPPY.3 短文件不触发 truncated",
        read_file_head(repo, "p4_tool_agent/__init__.py", lines=999),
    )

    # ---- 前置校验 ----
    _print_case(
        "ERR.1 file_path 绝对路径",
        read_file_head(repo, "/etc/passwd"),
    )
    _print_case(
        "ERR.2 file_path 含 ..",
        read_file_head(repo, "../secret.txt"),
    )
    _print_case(
        "ERR.3 lines 类型错",
        read_file_head(repo, "README.md", lines="ten"),  # type: ignore[arg-type]
    )
    _print_case(
        "ERR.4 lines 负数",
        read_file_head(repo, "README.md", lines=0),
    )

    # ---- 落到 git 的错 ----
    _print_case(
        "ERR.5 文件不存在于 HEAD",
        read_file_head(repo, "not_exist_file.py"),
    )

    # ---- 假成功陷阱 ----
    _print_case(
        "ERR.6 file_path 是目录 (假成功陷阱)",
        read_file_head(repo, "p4_tool_agent"),
    )


if __name__ == "__main__":
    main()
