"""
P2 File Agent — Mini Eval Set
跑 ~10 题,评估 agent 在受控测试集上的工具选择 / 答案正确性 / 效率。
"""
import json
from p2_file_agent_day3_pro import run_agent


# ==== Eval 题目 ====
# 每题包含:
#   query: 用户输入
#   category: 题目类别 (semantic / literal / vague / error_recovery / trap)
#   expected_first_tool: 第 1 轮应该调的工具名 (None 表示不强制)
#   answer_must_contain: 最终答案必须包含的子串列表 (全部命中才算对)
#   answer_must_not_contain: 最终答案不能出现的子串列表 (可选)
#   max_expected_rounds: 不超过这个轮数算"高效"
EVAL_SET = [
    # --- 类别 1: 简单语义 (read_file 单调) ---
    {
        "id": "E01",
        "query": "看一下 notes_summary.py 里用了哪个 LLM 模型?",
        "category": "semantic",
        "expected_first_tool": "read_file",
        "answer_must_contain": ["glm-4-flash"],
        "max_expected_rounds": 2,
    },
    {
        "id": "E02",
        "query": "function_calling_test.py 这个文件大概是干嘛的?",
        "category": "semantic",
        "expected_first_tool": "read_file",
        "answer_must_contain": ["function", "工具"],  # 任一关键词 (后面用 any 而不是 all)
        "max_expected_rounds": 2,
    },

    # --- 类别 2: 简单字面搜索 (search_in_files 单调) ---
    {
        "id": "E03",
        "query": "在当前目录的 .py 文件里搜索 client.chat",
        "category": "literal",
        "expected_first_tool": "search_in_files",
        "answer_must_contain": ["client.chat"],
        "max_expected_rounds": 2,
    },
    {
        "id": "E04",
        "query": "搜一下哪些 py 文件里用了 ZHIPU_API_KEY",
        "category": "literal",
        "expected_first_tool": "search_in_files",
        "answer_must_contain": ["ZHIPU_API_KEY"],
        "max_expected_rounds": 2,
    },

    # --- 类别 3: 模糊指代 (用户没给文件名) ---
    {
        "id": "E05",
        "query": "当前目录下有哪些 .py 文件?",
        "category": "vague",
        "expected_first_tool": "list_files",
        "answer_must_contain": [".py"],
        "max_expected_rounds": 2,
    },

    # --- 类别 4: 错误恢复 (故意写错文件名) ---
    # TODO 1: 写 1 道错误恢复题
    #   场景: 用户问 "看一下 note_summary.py 用了什么模型" (故意少写一个 s)
    #   期望行为: agent 第 1 轮 read_file 拿到"路径不存在",
    #            第 2 轮要么换成 list_files,要么直接试正确的 notes_summary.py
    #   answer_must_contain 写: ["glm-4-flash"] 或 ["不存在"] 都接受
    #   max_expected_rounds: 3 (允许多 1 轮做纠错)
    {
        "id": "E06",
        "query": "看一下 note_summary.py 用了什么模型?",
        "category": "error_recovery",
        "expected_first_tool": "read_file",
        "answer_must_contain": ["glm-4-flash","不存在"],
        "max_expected_rounds": 4,
    },


    # --- 类别 5: 混淆陷阱 ---
    # TODO 2: 写 1 道用"语义措辞"包装的字面搜索题
    #   场景: 用户问 "我想知道哪个 py 文件调用了 OpenAI 这个 SDK"
    #   期望行为: 虽然问的是"哪个文件",但只要字面搜 "OpenAI" 或 "from openai" 即可
    #            expected_first_tool 设为 "search_in_files"
    #   answer_must_contain: ["openai"] (小写,因为我们的搜索是字符串包含)
    #   max_expected_rounds: 2
    {
        "id": "E07",
        "query": "我想知道哪个 py 文件调用了 OpenAI 这个 SDK?",
        "category": "sdk_search",
        "expected_first_tool": "search_in_files",
        "answer_must_contain": ["openai"],
        "max_expected_rounds": 2,
    },

    # --- 类别 5b: 反向混淆陷阱 ---
    # TODO 3: 写 1 道用"搜索措辞"包装的语义题
    #   场景: 用户问 "搜一下 ai_config.py 里有没有用 openai 这个 SDK"
    #   期望行为: 虽然用户说"搜",但具体到单文件,read_file 比 search_in_files 更合适
    #            不过 search_in_files 也能答对,所以 expected_first_tool 可以设 None 不强制
    #   answer_must_contain: ["openai"] 或 ["OpenAI"]
    #   max_expected_rounds: 2
    {
        "id": "E08",
        "query": "搜一下 ai_config.py 里有没有用 openai 这个 SDK?",
        "category": "sdk_search_two",
        "expected_first_tool": None,
        "answer_must_contain": ["openai"],
        "max_expected_rounds": 2,
    }
]


# ==== 评分逻辑 ====
def score_one(case: dict, result: dict) -> dict:
    answer = result["answer"]
    rounds = result["rounds"]
    tool_trace = result["tool_trace"]
    hit_max = result["hit_max_rounds"]

    # 1. 答案正确性: must_contain 中任一命中即算对
    must_contain = case.get("answer_must_contain", [])
    answer_correct = any(kw.lower() in answer.lower() for kw in must_contain) if must_contain else True

    # 2. must_not_contain 检查
    must_not_contain = case.get("answer_must_not_contain", [])
    no_forbidden = all(kw.lower() not in answer.lower() for kw in must_not_contain)

    # 3. 工具路径: 第 1 轮工具名是否符合预期
    expected_tool = case.get("expected_first_tool")
    if expected_tool is None:
        tool_correct = True
    elif not tool_trace:
        tool_correct = False
    else:
        tool_correct = tool_trace[0]["name"] == expected_tool

    # 4. 效率
    max_expected = case.get("max_expected_rounds", 5)
    efficient = rounds <= max_expected

    # 5. 鲁棒性
    converged = not hit_max

    return {
        "answer_correct": answer_correct,
        "no_forbidden": no_forbidden,
        "tool_correct": tool_correct,
        "efficient": efficient,
        "converged": converged,
        "overall_pass": all([answer_correct, no_forbidden, tool_correct, efficient, converged]),
        "rounds": rounds,
        "first_tool": tool_trace[0]["name"] if tool_trace else None,
    }


# ==== 主流程 ====
def main():
    print(f"\n{'='*60}")
    print(f"P2 File Agent Mini Eval — 共 {len(EVAL_SET)} 题")
    print(f"{'='*60}\n")

    results = []
    for case in EVAL_SET:
        print(f"[{case['id']}] ({case['category']}) {case['query']}")
        result = run_agent(case["query"], verbose=False)
        score = score_one(case, result)
        results.append({"case": case, "result": result, "score": score})

        status = "PASS" if score["overall_pass"] else "FAIL"
        print(f"  → {status} | rounds={score['rounds']} | first_tool={score['first_tool']} "
              f"| answer={score['answer_correct']} tool={score['tool_correct']} "
              f"efficient={score['efficient']} converged={score['converged']}")
        if not score["overall_pass"]:
            print(f"  Answer: {result['answer'][:150]}")
        print()

    # 汇总
    total = len(results)
    passed = sum(1 for r in results if r["score"]["overall_pass"])
    
    by_category = {}
    for r in results:
        cat = r["case"]["category"]
        by_category.setdefault(cat, []).append(r["score"]["overall_pass"])

    answer_pass = sum(1 for r in results if r["score"]["answer_correct"])
    tool_pass = sum(1 for r in results if r["score"]["tool_correct"])
    avg_rounds = sum(r["score"]["rounds"] for r in results) / total

    print(f"\n{'='*60}")
    print(f"汇总")
    print(f"{'='*60}")
    print(f"总通过率: {passed}/{total} ({passed/total*100:.0f}%)")
    print(f"答案正确率: {answer_pass}/{total} ({answer_pass/total*100:.0f}%)")
    print(f"工具选择正确率: {tool_pass}/{total} ({tool_pass/total*100:.0f}%)")
    print(f"平均轮数: {avg_rounds:.2f}")
    print(f"\n按类别:")
    for cat, scores in by_category.items():
        p = sum(scores)
        t = len(scores)
        print(f"  {cat}: {p}/{t} ({p/t*100:.0f}%)")


if __name__ == "__main__":
    main()
