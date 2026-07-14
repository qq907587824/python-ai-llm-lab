"""
scripts/p4_day3_git_tools_smoke.py —— D3 git tool 冒烟测试 (EDD)

对齐 Obs 2 预测题, 实测四类错误路径 + 一条 happy path.

跑法:
    cd python-AI/
    uv run python -m scripts.p4_day3_git_tools_smoke
"""
from __future__ import annotations

import json

from p4_tool_agent import config
from p4_tool_agent.tools import git as git_tools
from p4_tool_agent.tools.registry import TOOL_DISPATCH, available_tools


def _print_case(title: str, result: dict) -> None:
    print(f"\n{'=' * 70}")
    print(f"[{title}]")
    print(f"{'=' * 70}")
    print(json.dumps(result, ensure_ascii=False, indent=2)[:800])


def main() -> None:
    print(f"\n>>> D3 Registry 注册的 tool: {available_tools()}")

    # ---- Happy path 1: list_local_repos ------------------------------
    _print_case("HAPPY.1 list_local_repos()", git_tools.list_local_repos())

    # ---- Happy path 2: list_local_commits (近 7 天 Azr.) -------------
    repo = config.KNOWN_REPOS[0]
    _print_case(
        "HAPPY.2 list_local_commits(days=7, author='Azr.')",
        git_tools.list_local_commits(repo_path=repo, days=7, author="Azr."),
    )

    # ---- Happy path 3: read_commit_diff (拿最近 commit hash) ---------
    commits_res = git_tools.list_local_commits(repo_path=repo, days=30)
    if commits_res["ok"] and commits_res["data"]:
        hash_first = commits_res["data"][0]["hash"]
        _print_case(
            f"HAPPY.3 read_commit_diff({hash_first})",
            git_tools.read_commit_diff(repo_path=repo, commit_hash=hash_first),
        )
    else:
        print("\n[SKIP HAPPY.3] 没找到近 30 天 commit, 无法测 diff.")

    # ---- Error 1: repo_not_found (Obs 2 第 1 类) --------------------
    _print_case(
        "ERR.1 repo_not_found",
        git_tools.list_local_commits(repo_path="/tmp/definitely_not_a_repo"),
    )

    # ---- Error 2: not_a_git_repo (Obs 2 第 2 类) --------------------
    _print_case(
        "ERR.2 not_a_git_repo",
        git_tools.list_local_commits(repo_path="/tmp"),
    )

    # ---- Error 3: commit_not_found (Obs 2 第 3 类) ------------------
    _print_case(
        "ERR.3 commit_not_found",
        git_tools.read_commit_diff(repo_path=repo, commit_hash="deadbeefcafe"),
    )

    # ---- Error 4: invalid_days (Obs 2 第 4 类静默陷阱 —— 前置拦截) --
    _print_case(
        "ERR.4a days 类型错 (str)",
        git_tools.list_local_commits(repo_path=repo, days="seven"),  # type: ignore[arg-type]
    )
    _print_case(
        "ERR.4b days 负数",
        git_tools.list_local_commits(repo_path=repo, days=-1),
    )
    _print_case(
        "ERR.4c days 超大",
        git_tools.list_local_commits(repo_path=repo, days=99999),
    )

    # ---- Error 5: invalid_hash (非十六进制) --------------------------
    _print_case(
        "ERR.5 invalid_hash 格式",
        git_tools.read_commit_diff(repo_path=repo, commit_hash="not-a-hash!"),
    )

    # ---- Registry 派发: 从 TOOL_DISPATCH 调 --------------------------
    fn = TOOL_DISPATCH["list_local_repos"]
    _print_case("DISPATCH TOOL_DISPATCH['list_local_repos']()", fn())


if __name__ == "__main__":
    main()
