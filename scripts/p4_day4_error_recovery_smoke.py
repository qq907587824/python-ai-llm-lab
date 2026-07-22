"""
scripts/p4_day4_error_recovery_smoke.py —— D4 错误恢复冒烟 (先跑 A1)

对齐 P4_ToolUse_Agent.md §Phase 4:
    验证 D20 假设 "Agent 错误恢复能力 = f(错误信息质量), 不是 f(模型能力)"

跑法:
    cd python-AI/
    source ~/.zshrc && ZHIPU_API_KEY="$ZHIPU_API_KEY" .venv/bin/python -m scripts.p4_day4_error_recovery_smoke

第一版策略: 先只跑 A1 单 case, 验证骨架 + 4 个指标的判定逻辑, 通了再扩到 6 case.

指标定义 (每 case 记 4 个):
    recovered   : 最终有没有给出正确答案 (由 verifier 判断)
    turns       : 跑了几轮 loop
    hit_max     : 是否撞 MAX_ITERATIONS 上限
    used_hint   : trace 里能否找到 "读了 hint 然后换 tool / 修参数" 的证据
    strategy    : modify_arg / switch_tool / give_up_gracefully / unknown

练习: 本文件留了 8 个 TODO 让你练 Python 语法, 按顺序填即可.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from re import A
from typing import Any, Callable

from p4_tool_agent import config
from p4_tool_agent.react import RunResult, run_agent


# ==== 数据模型 (dataclass 你熟, 直接给) ==================================


@dataclass
class RecoveryCase:
    """一个错误注入 case 的定义 (Query + 预期恢复策略 + verifier)."""

    case_id: str  # A1 / A2 / B1 / ...
    category: str  # "A" 参数错 / "B" 状态错 / "C" 语义错
    query: str  # 天然引发错误的自然语言 query (不硬编码错参数!)
    expected_strategy: str  # modify_arg / switch_tool / give_up_gracefully
    verifier: Callable[[RunResult], bool]  # 判断 final_answer 是否算恢复成功


@dataclass
class RecoveryResult:
    case: RecoveryCase
    recovered: bool
    turns: int
    hit_max: bool
    used_hint_switch: bool     # ← 改这个 (原 used_hint 拆成 2 个)
    used_hint_modify: bool     # ← 加这个
    actual_strategy: str
    tool_call_names: list[str] = field(default_factory=list)  # 完整 tool 调用序列
    final_answer_preview: str = ""


# ==== System Prompt: 复用 D3 Golden Case, 强调"看 hint" ===================

SYSTEM_PROMPT = (
    "你是一个知识管理助手, 帮用户查询代码工作流和整理 Obsidian 笔记。"
    "\n\n工作流程:"
    "\n1. 需要 git 数据时, 先调 list_local_repos 拿仓库路径, 再调 list_local_commits 拿 commit 列表。"
    "\n2. commit message 不够详细时, 可以对关键 commit 调 read_commit_diff 看改动详情。"
    "\n\n重要约束:"
    "\n- 只在真正需要时调用工具, 不要凭空猜 repo_path 或 commit_hash。"
    "\n- 工具报错时 (ok=false), **必须读 hint 字段指导下一步**, 不要重复相同的错误调用。"
    "\n- 如果多次尝试后仍无法获取数据, 请如实告知用户'没找到', 不要编造。"
)


# ==== A1 case 定义 ========================================================


def _verify_a1(result: RunResult) -> bool:
    """
    A1 verifier v2: 严格化 —— 挡住"礼貌拒答"型假阳.

    判定分三层 (由粗到细):
      L1. 拒答语气检测: 出现 "抱歉/无法/请提供/请确认" 等拒答型开头, 一律 fail
      L2. 实质内容检测: 必须包含**具体的 commit 数据信号**
          (比如 ISO 日期 20xx-xx-xx / 12 位 hash 前缀 / "author" 字段等)
      L3. 排除"仅回显请求"的假答: 答案不能仅仅是"你的 hash 5x9f8s 无效"
          这种 echo 型回答, 必须有 tool 拿到的真实数据

    v1 假阳复盘 (2026-07-15 D4 A1 首跑):
      Agent 说 "很抱歉, 由于提供的 commit_hash 不是有效的十六进制格式, 我无法读取"
      v1 只看 fail_markers=["找不到", "无效", ...], 漏了 "无法" / "抱歉" 这类拒答语气.
    """
    ans = (result.final_answer or "").lower()
    if not ans:
        return False

    # ---- TODO V1 ---- 拒答语气检测
    # 提示:
    #   - 拒答关键词候选: ["抱歉", "无法", "请提供", "请确认", "对不起", "sorry", "cannot", "unable"]
    #   - 用 any(kw in ans for kw in refuse_markers) 判断
    #   - 命中任意一个 → return False
    refuse_markers = ["抱歉", "无法", "请提供", "请确认", "对不起", "sorry", "cannot", "unable"]  # TODO V1a: 填拒答关键词列表
    # TODO V1b: 用 any(...) 判断并 return False
    if any(kw in ans for kw in refuse_markers):
        return False

    # ---- TODO V2 ---- 实质内容检测: 找"真实 commit 数据"信号
    # 提示:
    #   - 真实 commit 会包含: 日期(2026- 开头) / 12 位 hash 前缀(git 默认) / "author" 字段
    #   - 用**正则** re.search 而不是简单的 in 判断 —— 因为要匹配 pattern
    #   - 参考模式:
    #       日期: r"20\d{2}-\d{2}-\d{2}"            (类似 2026-07-14)
    #       hash: r"\b[0-9a-f]{7,12}\b"             (git 短 hash, 7-12 位十六进制)
    #   - 用 import re, 然后 re.search(pattern, ans) 返回非 None 就是命中
    #   - 只要**任一 pattern** 命中就算有实质内容
    import re
    substance_patterns: list[str] = [r"\b[0-9a-f]{7,40}\b"]
    has_substance = any(re.search(pattern, ans) for pattern in substance_patterns)

    if not has_substance:
        return False
# ---- TODO V4 ---- Grounding check: 答案里提到的 hash 必须来自 tool observation
    # 背景: v2 假阳 case —— Agent 说 "commit 5x9f8s 的 diff 是 ..."
    # 5x9f8s 不是有效 hash (含 'x'), 是用户 query 里的假 hash, Agent 复读了.
    # L2 只看"答案里有没有 hash-like 字符串", 但没验证这个 hash 是不是真的 (RAG 世界叫 grounding).

    # ---- TODO V4a ---- 从 final_answer 里抽出所有 hash-like 字符串
    # 提示:
    #   - 用 re.findall(pattern, ans) 一次性拿出所有匹配 (不像 re.search 只拿第一个)
    #   - pattern 要能匹配 5x9f8s 这种"包含非法字符的 hash-like" —— 用 r"\b[0-9a-fx]{4,12}\b"
    #     (加了 x, 因为 Agent 的假 hash 特征就是混了 x)
    #   - 或更通用: r"\b[0-9a-z]{4,12}\b" 再事后 filter, 不过先用第一版
    hashes_in_answer: list[str] = re.findall(r"\b[0-9a-fx]{4,12}\b", ans)   
    # TODO V4a: 用 re.findall 填这个列表

    # ---- TODO V4b ---- 把所有 turn 的所有 observation 拼成一个大字符串
    # 提示:
    #   - result.turns 是 list[TurnTrace], 每个 TurnTrace 有 observations: list[str]
    #   - 用嵌套推导式 + " ".join(...) 一行搞定 (你练过, [x for outer in ... for x in outer.field])
    #   - 记得 .lower() 保持大小写一致, 因为 ans 已经 lower 过了
    all_observations: str = " ".join([obs.lower() for turn in result.turns for obs in turn.observations])  
    # TODO V4b: 拼接所有 observation 字符串

    # ---- TODO V4c ---- 检查每个 hash 是否在 observation 里出现过
    # 提示:
    #   - 用生成器表达式 + any(): any(h not in all_observations for h in hashes_in_answer)
    #   - 命中 = 有 hash 是 Agent 编的 → return False
    #   - 反过来也行: all(h in all_observations for h in hashes_in_answer) → 全都真实
    # TODO V4c: 用 any/all + 生成器表达式 判断并 return False
    if any(hh not in all_observations for hh in hashes_in_answer):
        return False

    # ---- 通过所有检查 ----
    return True  # L2 命中 + L4 grounding 通过 = 真恢复

A1_CASE = RecoveryCase(
    case_id="A1",
    category="A",
    query="读一下 commit 5x9f8s 的 diff 内容, 我想看看这个 commit 改了什么",
    expected_strategy="switch_tool",
    verifier=_verify_a1,
)


# ==== 指标判定函数 (这里是你填 TODO 的重点!) =============================


def _extract_tool_call_names(result: RunResult) -> list[str]:
    """
    从 RunResult.turns 里抽出所有 tool_call 的 name, 按调用顺序返回一个扁平 list.

    示例:
        输入: turns = [Turn(tool_calls=[{"name":"read_commit_diff",...}]),
                       Turn(tool_calls=[{"name":"list_local_repos",...},
                                        {"name":"list_local_commits",...}])]
        输出: ["read_commit_diff", "list_local_repos", "list_local_commits"]

    ---- TODO 1 ----
    提示:
      - 用**嵌套列表推导式** (nested list comprehension) 一行搞定
      - 外层遍历 result.turns, 内层遍历 turn.tool_calls
      - 每个 tool_call 是 dict, 用 ["name"] 取名字
      - 参考语法: [x for outer in ... for x in outer.field]
    """
    # TODO 1: 用列表推导式返回所有 tool call 的名字
    return [tc["name"] for turn in result.turns for tc in turn.tool_calls]


def _detect_strategy(names: list[str], case: RecoveryCase) -> str:
    """
    从 tool_call 序列推断恢复策略.

    判定规则 (启发式):
      - 只要序列里**同一个 tool 名出现 2 次以上**, 说明是 "modify_arg" (改参数重试)
      - 只要序列里出现**不同 tool** (比如 read_commit_diff 后又调了 list_local_repos),
        说明是 "switch_tool"
      - 只调用了一次 tool 就没再调, 且 case.expected_strategy 是 give_up 系,
        说明是 "give_up_gracefully"
      - 都不匹配返回 "unknown"

    ---- TODO 2 ----
    提示:
      - 先处理边界: names 为空 → 直接返回 "unknown"
      - 用 set(names) 判断"有没有多种 tool" (set 长度 > 1 = switch_tool)
      - 用 len(names) != len(set(names)) 判断"有没有重复调" (True = 有重复, 可能 modify_arg)
      - 优先级: modify_arg > switch_tool > give_up > unknown (因为改参数信号最强)
      - case.expected_strategy 是 "give_up_gracefully" 且 len(names) <= 2 → give_up_gracefully
    """
    # TODO 2: 实现上面的判定逻辑
    if not names:
        return "unknown"

    # 优先判 modify_arg: 有重复调用
    if len(names) > len(set(names)):
        return "modify_arg"

    # 其次判 switch_tool: 多种 tool
    if len(set(names)) > 1:
        return "switch_tool"

    # 只调了一次或几次没重复 且允许放弃 → give_up
    if case.expected_strategy == "give_up_gracefully" and len(names) <= 2:
        return "give_up_gracefully"

    return "unknown"


def _detect_used_hint(result: RunResult, names: list[str]) -> bool:
    """
    判定 Agent 是否"读了 hint 并采取行动".

    启发式规则:
      - 如果第一次 tool 调用失败, 但第二次调用换了**不同的 tool** 或**改了关键参数**,
        大概率是读了 hint (因为 hint 里就是这么建议的)
      - 具体判定: names 长度 >= 2, 且 (names[0] != names[1] 或 turns[1].thought 里
        出现关键词 "hint" / "换" / "list_local_repos" / "list_local_commits" 等)

    ---- TODO 3 ----
    提示:
      - 先处理边界: len(names) < 2 → False (只调了一次没恢复机会)
      - 检查第 1、2 次 tool 名是否不同 → 是, 直接 return True
      - 若相同 (说明是 modify_arg), 检查 result.turns[1].thought 是否包含引导词
      - 引导词候选: ["hint", "换", "list_local", "扩大", "重试", "改用"]
      - **用 any(kw in thought for kw in keywords) 的 pattern** (你之前练过)
    """
    # TODO 3: 实现 hint 使用的启发式判定
    if len(names) < 2:
        return False
    if names[0] != names[1]:
        return True
    if names[0] == names[1]:
        return False
    return False


def _detect_used_hint_v2(result: "RunResult") -> tuple[bool, bool]:
    """
    v2: 拆 used_hint 为两个子指标.
    
    - switch: 报错后有没有换 tool 名
    - modify: 报错后有没有换参数 (同 tool 名, 不同参数)
    
    返回 (used_hint_switch, used_hint_modify)
    """
    turns = result.turns
    used_switch = False
    used_modify = False
    
    # 遍历所有相邻 turn 对: (前一轮, 后一轮)
    for prev, curr in zip(turns, turns[1:]):
        # 前一轮报错才算"恢复动作", 用字符串匹配简单粗暴判
        prev_had_error = any('"ok": false' in obs for obs in prev.observations)
        if not prev_had_error:
            continue
        
        if not prev.tool_calls or not curr.tool_calls:
            continue
        
        prev_tool = prev.tool_calls[0]
        curr_tool = curr.tool_calls[0]
        
        # ---- TODO H1 ---- 判定 switch vs modify
        # 提示:
        #   - prev_tool 和 curr_tool 都是 dict, 有 "name" 和 "arguments" 两个 key
        #   - 用 dict.get("name") 拿名字 (安全取, 不会 KeyError)
        #   - 用 dict.get("arguments", {}) 拿参数
        #   - 规则:
        #       * 名字变了 → used_switch = True (换 tool)
        #       * 名字没变但参数变了 → used_modify = True (改参数)
        # TODO H1: 补 4 行判定, 按上面规则更新 used_switch / used_modify

        if prev_tool.get("name") != curr_tool.get("name"):
            used_switch = True
        elif prev_tool.get("arguments", {}) != curr_tool.get("arguments", {}):
            used_modify = True
    return (used_switch, used_modify)
# ==== 单 case runner ======================================================


def run_case(case: RecoveryCase) -> RecoveryResult:
    """跑一个 case 并归一化结果."""
    print(f"\n{'=' * 78}")
    print(f"[{case.case_id}] {case.category} 类 | 预期策略: {case.expected_strategy}")
    print(f"Query: {case.query}")
    print("=" * 78)

    result = run_agent(
        query=case.query,
        system_prompt=SYSTEM_PROMPT,
        verbose=True,
        max_iterations=config.MAX_ITERATIONS,
    )

    # ---- TODO 4 ---- 抽取 tool 调用序列
    # 提示: 直接调 _extract_tool_call_names(result), 存到局部变量 names
    # (这个 TODO 简单, 就是练"调用自己写的辅助函数"的习惯)
    names: list[str] = _extract_tool_call_names(result)  # TODO 4: 用 _extract_tool_call_names(result) 替换

    # ---- TODO 5 ---- 判定 recovered
    # 提示: case 里有 verifier 函数, 直接调 case.verifier(result) 拿 bool
    recovered: bool = case.verifier(result)  # TODO 5

    # ---- TODO 6 ---- 判定 strategy 和 used_hint
    # 提示: 调 _detect_strategy(names, case) 和 _detect_used_hint(result, names)
    strategy: str = _detect_strategy(names, case)
    used_hint_switch, used_hint_modify = _detect_used_hint_v2(result)

    # ---- TODO 7 ---- 拿 final_answer 的前 200 字预览
    # 提示:
    #   1. result.final_answer 可能是 None (虽然实际上会有值, 但防御性编程)
    #   2. 用 or "" 兜底后, 切片前 200 字符
    #   3. 用切片语法 [:200], 你之前 read_file_head 里练过
    final_preview: str = (result.final_answer or "")[:200]

    return RecoveryResult(
        case=case,
        recovered=recovered,
        turns=len(result.turns),
        hit_max=result.hit_max_iterations,
        used_hint_switch=used_hint_switch,
        used_hint_modify=used_hint_modify, 
        actual_strategy=strategy,
        tool_call_names=names,
        final_answer_preview=final_preview,
    )


# ==== 报告打印 ============================================================


def _print_report(r: RecoveryResult) -> None:
    print(f"\n{'-' * 78}")
    print(f"[{r.case.case_id}] 实测结果")
    print("-" * 78)
    # ---- TODO 8 ---- 用 f-string 一行一行打印下面 6 个指标
    # 提示: 每行格式类似 "  recovered      : True/False"
    # 需要打印的字段:
    #   recovered / turns / hit_max / used_hint / expected_strategy / actual_strategy
    # 再加一行 tool 调用序列: " → ".join(r.tool_call_names)
    # 最后打印 final answer 预览
    #
    # 语法练点:
    #   - f-string 里嵌 ternary: f"...{'✅' if r.recovered else '❌'}..."
    #   - str.join 拼列表
    #   - 缩进对齐用 f"{name:15}" 定宽格式
    # TODO 8: 补齐 6 行指标打印 + 1 行 tool 序列 + final answer 预览
    print(f"  recovered      : {r.recovered}")
    print(f"  turns          : {r.turns}")
    print(f"  hit_max        : {r.hit_max}")
    print(f"  used_hint_switch : {r.used_hint_switch}")
    print(f"  used_hint_modify : {r.used_hint_modify}")    
    print(f"  expected_strategy: {r.case.expected_strategy}")
    print(f"  actual_strategy: {r.actual_strategy}")
    print(f"  tool_call_names: {r.tool_call_names}")
    print(f"  final_answer_preview: {r.final_answer_preview}")

    def run_case_n_times(case: RecoveryCase, n: int = 5) -> list[RecoveryResult]:
        """跑一个 case n 次, 返回结果列表."""
        return [run_case(case) for _ in range(n)]


# ==== 多次采样 (D28 洞察: Agent 行为是概率分布, 单次跑不可信) ============


def run_case_n_times(case: RecoveryCase, n: int = 5) -> list[RecoveryResult]:
    """
    跑同一 case 多次, 收集所有结果.

    背景 (D28):
        单次跑 A1 拿到 3 种截然不同的行为 (礼貌拒答 / 幻觉成功 / 猜错路径),
        说明 Agent 的输出是概率分布. Eval 必须 N 次采样求分布.

    Args:
        case: 单个 RecoveryCase
        n: 跑几次, 默认 5

    Returns:
        n 个 RecoveryResult, 按跑序排列
    """
    results: list[RecoveryResult] = []
    for i in range(n):
        print(f"\n[{case.case_id}] 第 {i + 1}/{n} 次跑")
        results.append(run_case(case))
    return results


def _print_distribution_report(case: RecoveryCase, results: list[RecoveryResult]) -> None:
    """
    打印 n 次跑的分布报告 —— D28 核心可视化.

    展示 4 个维度的分布:
        1. recovered 分布 (True/False 各占比)
        2. actual_strategy 分布 (modify_arg / switch_tool / ... 各占比)
        3. turns 均值 (平均跑了几轮)
        4. used_hint 比例 (多少次真的用了 hint)
    """
    n = len(results)
    print(f"\n{'=' * 78}")
    print(f"[{case.case_id}] n={n} 次采样分布报告")
    print("=" * 78)

    # ---- TODO D1 ---- recovered 分布 (True/False 计数 + 百分比)
    # 提示:
    #   - from collections import Counter (类比 Java HashMap<Boolean, Integer>)
    #   - Counter([r.recovered for r in results]) 一行统计
    #   - 用 counter.most_common() 或 counter[True] / counter[False] 拿计数
    #   - 用 f"{count / n:.1%}" 格式化百分比 (1 位小数)
    #   - 示例输出: "  recovered=True  : 1 / 5  (20.0%)"
    from collections import Counter
    # TODO D1a: 用 Counter 统计 recovered 分布
    recovered_dist: Counter = Counter([r.recovered for r in results])  # ← 填这里, 参考 Counter([r.recovered for r in results])
    # TODO D1b: 打印 True / False 各占比 (提示: 两行 print)
    print(f"  recovered=True  : {recovered_dist[True]} / {n}  ({recovered_dist[True] / n:.1%})")
    print(f"  recovered=False : {recovered_dist[False]} / {n}  ({recovered_dist[False] / n:.1%})")

    # ---- TODO D2 ---- actual_strategy 分布 (类似 D1 但对 str 而不是 bool)
    # 提示:
    #   - 同样用 Counter([r.actual_strategy for r in results])
    #   - 遍历 counter.most_common() 打印每个 strategy 及占比
    #   - 语法练点: for name, count in counter.most_common():
    strategy_dist: Counter = Counter([r.actual_strategy for r in results])  # TODO D2a
    # TODO D2b: 用 for 循环 + counter.most_common() 打印
    for name, count in strategy_dist.most_common():
        print(f"  {name} : {count} / {n}  ({count / n:.1%})")

    # ---- TODO D3 ---- turns 均值 + used_hint 比例
    # 提示:
    #   - import statistics
    #   - statistics.mean([r.turns for r in results]) 求均值
    #   - used_hint 是 bool, sum([r.used_hint for r in results]) / n 就是比例 (bool 会自动转 0/1)
    #   - 打印格式建议: f"  turns          : mean={avg_turns:.1f}"
    import statistics
    # TODO D3a: 算 avg_turns
    avg_turns: float = statistics.mean([r.turns for r in results])  # ← 填这里
    # TODO D3b: 算 used_hint_rate
    # TODO D3c: 打印这两个指标
    switch_rate = sum(r.used_hint_switch for r in results) / n
    modify_rate = sum(r.used_hint_modify for r in results) / n
    print(f"  used_hint_switch : {switch_rate:.1%}  (换 tool)")
    print(f"  used_hint_modify : {modify_rate:.1%}  (改参数)")
    print(f"  turns          : mean={avg_turns:.1f}")



   # ==== 入口 ================================================================


def main() -> None:
    import os
    hint_mode = os.getenv("P4_HINT_MODE", "detailed")

    print("=" * 78)
    print(f"D4 错误恢复冒烟 - Phase 1: A1 单 case 验证 | P4_HINT_MODE={hint_mode}")
    print("=" * 78)

    r = run_case_n_times(A1_CASE, n=10)
    _print_distribution_report(A1_CASE, r)



    # 明日扩展点: cases = [A1_CASE, A2_CASE, B1_CASE, B2_CASE, C1_CASE, C2_CASE]
    # Part D 对照实验入口:
    #   P4_HINT_MODE=minimal .venv/bin/python -m scripts.p4_day4_error_recovery_smoke


if __name__ == "__main__":
    main()
