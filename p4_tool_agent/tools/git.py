"""
p4_tool_agent/tools/git.py —— 本地 Git tool (D3 Phase 3 交付)

背景 (决策历史):
    D3 preflight 发现远程 gh CLI "假成功但空" (公开 events 返回 [], PR list 也空).
    改用本地 git subprocess 作为代码活动数据源, 见 P4_ToolUse_Agent.md §3.3.

三个 tool:
    - list_local_commits(repo_path, days=7, author=None)
    - read_commit_diff(repo_path, commit_hash)
    - list_local_repos()

错误归一化 (Obs 2 实测四类):
    1. 仓路径不存在        → error=repo_not_found
    2. 路径存在但不是 git 仓 → error=not_a_git_repo
    3. commit hash 不存在   → error=commit_not_found
    4. 日期格式错 (静默陷阱) → error=invalid_argument (前置拦截, 不落到 git)

统一返回 schema:
    成功: {"ok": True, "data": <list|dict|str>}
    失败: {"ok": False, "error": <slug>, "hint": <str>, "retryable": <bool>}

Java 类比:
    - subprocess.run = HttpClient.execute
    - 统一 error slug + hint = @ExceptionHandler 的归一化响应体
    - 前置参数校验 = @Valid + @ConstraintValidator
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any

from p4_tool_agent import config


# ==== Part D 对照实验开关: P4_HINT_MODE ==================================
#
# D20 假设验证: Agent 错误恢复能力 = f(错误信息质量), 不是 f(模型能力)
#
# - detailed (默认): hint 包含"下一步该调什么 tool"的引导 (前期 n=15 采样基线)
# - minimal:         hint 只说"错了什么", 不给恢复动作 (Part D 对照组)
#
# 只影响 Class A 引导性 hint (共 6 处), 不影响格式校验 hint (invalid_argument 等).

HINT_MODE = os.getenv("P4_HINT_MODE", "detailed").lower()


def _hint(detailed: str, minimal: str) -> str:
    """按 P4_HINT_MODE 返回对应粒度的 hint. 对照实验用."""
    return minimal if HINT_MODE == "minimal" else detailed


# ==== 内部工具: subprocess 执行 + 错误归一化 =============================


def _run_git(args: list[str], cwd: str | None = None) -> dict[str, Any]:
    """
    执行 git 子进程, 归一化 stdout/stderr/exit_code 为统一结构.

    返回:
        成功: {"ok": True, "stdout": str}
        失败: {"ok": False, "error": slug, "hint": str, "retryable": bool, "raw_stderr": str}
    """
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=config.GIT_CMD_TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "error": "git_timeout",
            "hint": f"git 子进程超过 {config.GIT_CMD_TIMEOUT}s 超时. 考虑缩小时间窗口或换仓库.",
            "retryable": True,
            "raw_stderr": "",
        }
    except FileNotFoundError:
        # 极少见: 系统 PATH 里没 git 二进制
        return {
            "ok": False,
            "error": "git_not_installed",
            "hint": "系统未安装 git 二进制. 用户环境问题, 无法自动恢复.",
            "retryable": False,
            "raw_stderr": "",
        }

    if proc.returncode == 0:
        return {"ok": True, "stdout": proc.stdout}

    stderr = proc.stderr.strip()

    # Obs 2 实测 stderr 特征匹配 (基于 2026-07-14 macOS git 2.x 实测)
    if "cannot change to" in stderr and "No such file or directory" in stderr:
        return {
            "ok": False,
            "error": "repo_not_found",
            "hint": _hint(
                detailed="传入的 repo_path 不存在. 调 list_local_repos() 看可用仓库.",
                minimal="repo path not found.",
            ),
            "retryable": True,
            "raw_stderr": stderr,
        }
    if "not a git repository" in stderr:
        return {
            "ok": False,
            "error": "not_a_git_repo",
            "hint": _hint(
                detailed="路径存在但不是 git 仓库 (无 .git 目录). 调 list_local_repos() 看可用仓库.",
                minimal="not a git repository.",
            ),
            "retryable": True,
            "raw_stderr": stderr,
        }
    if "unknown revision" in stderr or "bad revision" in stderr or "bad object" in stderr:
        return {
            "ok": False,
            "error": "commit_not_found",
            "hint": _hint(
                detailed="commit hash 无效. 先调 list_local_commits() 拿有效 hash, 不要自己拼.",
                minimal="invalid commit hash.",
            ),
            "retryable": True,
            "raw_stderr": stderr,
        }

    # 未分类的 git 失败, 保留 stderr 让 LLM 自行判断 (D2 C2 学习笔记: 错误信息即 prompt)
    return {
        "ok": False,
        "error": "git_unknown_error",
        "hint": f"git 命令执行失败但错误类型未识别. 原始 stderr: {stderr[:200]}",
        "retryable": False,
        "raw_stderr": stderr,
    }


# ==== 前置参数校验 =======================================================


_HASH_RE = re.compile(r"^[0-9a-fA-F]{4,40}$")
"""git 短/长 hash 都允许 (4 位起 = git 默认最短唯一前缀)."""


def _validate_repo_path(repo_path: str) -> dict[str, Any] | None:
    """
    仓路径前置校验. 校验通过返回 None, 失败返回错误 dict.

    这里做的是"能不能进这个目录"的粗筛, 精确的 not_a_git_repo 交给 _run_git 里的 stderr 匹配.
    """
    if not repo_path or not isinstance(repo_path, str):
        return {
            "ok": False,
            "error": "invalid_argument",
            "hint": "repo_path 必填, 必须是字符串路径.",
            "retryable": True,
        }
    p = Path(repo_path)
    if not p.exists():
        return {
            "ok": False,
            "error": "repo_not_found",
            "hint": _hint(
                detailed=f"路径不存在: {repo_path}. 调 list_local_repos() 看可用仓库.",
                minimal=f"path not found: {repo_path}.",
            ),
            "retryable": True,
        }
    if not p.is_dir():
        return {
            "ok": False,
            "error": "invalid_argument",
            "hint": f"repo_path 必须是目录, 收到文件: {repo_path}.",
            "retryable": True,
        }
    return None


def _validate_days(days: int) -> dict[str, Any] | None:
    """
    days 前置校验. 这是 Obs 2 第 4 类"静默陷阱"的核心防线.

    git log --since='last purpleday' 会静默返回全量, tool 层必须自己挡:
        - 类型必须是 int
        - 范围 [1, GIT_MAX_DAYS]
    """
    if not isinstance(days, int) or isinstance(days, bool):
        return {
            "ok": False,
            "error": "invalid_argument",
            "hint": f"days 必须是整数, 收到 {type(days).__name__}.",
            "retryable": True,
        }
    if days < 1:
        return {
            "ok": False,
            "error": "invalid_argument",
            "hint": f"days 必须 >= 1, 收到 {days}.",
            "retryable": True,
        }
    if days > config.GIT_MAX_DAYS:
        return {
            "ok": False,
            "error": "invalid_argument",
            "hint": f"days 不能超过 {config.GIT_MAX_DAYS}, 收到 {days}. 缩小时间窗口.",
            "retryable": True,
        }
    return None


def _validate_hash(commit_hash: str) -> dict[str, Any] | None:
    if not commit_hash or not isinstance(commit_hash, str):
        return {
            "ok": False,
            "error": "invalid_argument",
            "hint": "commit_hash 必填, 必须是字符串.",
            "retryable": True,
        }
    if not _HASH_RE.match(commit_hash):
        return {
            "ok": False,
            "error": "invalid_argument",
            "hint": _hint(
                detailed=f"commit_hash 必须是 4-40 位十六进制. 收到: {commit_hash!r}.",
                minimal=f"invalid commit_hash format: {commit_hash!r}.",
            ),
            "retryable": True,
        }
    return None


# ==== Tool 1: list_local_commits =========================================


_LOG_SEP = "\x1f"  # ASCII unit separator, 极少出现在 commit message 里, 拿来分列
_LOG_FORMAT = f"%H{_LOG_SEP}%an{_LOG_SEP}%ai{_LOG_SEP}%s"


def list_local_commits(
    repo_path: str,
    days: int = 7,
    author: str | None = None,
) -> dict[str, Any]:
    """
    列出仓库最近 N 天的 commit.

    Args:
        repo_path: 仓库绝对路径 (从 list_local_repos 拿)
        days: 回溯天数, 默认 7, 上限 config.GIT_MAX_DAYS
        author: 可选作者过滤 (支持 name 或 email 子串)

    Returns:
        成功: {"ok": True, "data": [{hash, author, date, message}, ...], "count": N}
        失败: 错误 dict (见文件头注释)
    """
    if err := _validate_repo_path(repo_path):
        return err
    if err := _validate_days(days):
        return err

    args = [
        "log",
        f"--since={days} days ago",
        f"--pretty=format:{_LOG_FORMAT}",
    ]
    if author:
        args.append(f"--author={author}")

    res = _run_git(args, cwd=repo_path)
    if not res["ok"]:
        return res

    stdout = res["stdout"].strip()
    if not stdout:
        # 空结果 = 真的没 commit (D2 Obs 1 "假成功但空" 的镜像 —— 但这里已经是"真空", 靠上层解释)
        author_suffix = f" (作者过滤: {author})" if author else ""
        return {
            "ok": True,
            "data": [],
            "count": 0,
            "hint": _hint(
                detailed=f"仓库最近 {days} 天没有 commit{author_suffix}. 试试扩大 days 范围, 或调 list_local_repos() 换仓库.",
                minimal=f"no commits in last {days} days{author_suffix}.",
            ),
        }

    commits: list[dict[str, str]] = []
    for line in stdout.split("\n"):
        parts = line.split(_LOG_SEP, 3)
        if len(parts) != 4:
            continue
        h, an, ai, s = parts
        commits.append({"hash": h[:12], "author": an, "date": ai, "message": s})

    return {"ok": True, "data": commits, "count": len(commits)}


# ==== Tool 2: read_commit_diff ===========================================


def read_commit_diff(repo_path: str, commit_hash: str) -> dict[str, Any]:
    """
    读单个 commit 的 diff, 截断到 config.GIT_DIFF_MAX_LINES 行.

    截断策略: 保留 header + 前 GIT_DIFF_MAX_LINES 行, 尾部加"[TRUNCATED]"提示,
    避免 LLM 以为看到了完整 diff (D22 flag: tool 返回粒度即 prompt).
    """
    if err := _validate_repo_path(repo_path):
        return err
    if err := _validate_hash(commit_hash):
        return err

    res = _run_git(["show", "--no-color", commit_hash], cwd=repo_path)
    if not res["ok"]:
        return res

    diff = res["stdout"]
    lines = diff.split("\n")
    truncated = False
    if len(lines) > config.GIT_DIFF_MAX_LINES:
        lines = lines[: config.GIT_DIFF_MAX_LINES]
        lines.append(
            f"[TRUNCATED at {config.GIT_DIFF_MAX_LINES} lines. "
            f"完整 diff 需 git show {commit_hash} 手动查看.]"
        )
        truncated = True

    return {
        "ok": True,
        "data": {
            "commit_hash": commit_hash,
            "diff": "\n".join(lines),
            "truncated": truncated,
            "line_count": len(lines),
        },
    }


# ==== Tool 3: list_local_repos ===========================================


def list_local_repos() -> dict[str, Any]:
    """
    列出配置里已知的本地仓库. 只读 config.KNOWN_REPOS, 不做磁盘扫描 (避免侵入).

    每条返回是否是有效 git 仓, 帮 LLM 判断能不能直接调 list_local_commits.
    """
    result = []
    for repo_path in config.KNOWN_REPOS:
        p = Path(repo_path)
        entry: dict[str, Any] = {"path": repo_path, "exists": p.exists()}
        if p.exists() and (p / ".git").exists():
            entry["is_git_repo"] = True
        else:
            entry["is_git_repo"] = False
        result.append(entry)
    return {"ok": True, "data": result, "count": len(result)}
