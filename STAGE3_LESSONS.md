# Stage 3 — File Agent (ReAct + Function Calling) 复盘

> 这是 W3 的最终沉淀。简历 / 面试时直接复用这里的素材。
> 项目入口: [p2_file_agent_day3_pro.py](./p2_file_agent_day3_pro.py)
> Eval 入口: [p2_file_agent_eval.py](./p2_file_agent_eval.py)

---

## 项目本身

**File-System ReAct Agent** — 基于 glm-4-flash function calling 的 3 工具文件查看 agent。

### 技术栈

| 维度 | 选型 |
|---|---|
| LLM | Zhipu glm-4-flash (OpenAI-compatible API, 免费) |
| 框架 | 纯 Python + openai SDK, **不依赖 LangChain** |
| Loop 类型 | ReAct (Reason + Act) with max_rounds=5 |
| 工具数 | 3 (list_files / read_file / search_in_files) |
| 可观测性 | `tool_trace` + `hit_max_rounds` 标记 + per-round messages 字符数打印 |

### 关键设计点

1. **错误信息即 prompt**: 所有工具的报错字符串都写成 "X 不存在,试试 Y" 这种"自带下一步建议"的格式
2. **Schema + system prompt 双层引导**: 两边描述要一致,且 system prompt 给"工具选择原则",schema 给"参数语义"
3. **结构化返回值**: `run_agent` 返回 dict 而不是字符串 — 含 `answer / rounds / tool_trace / hit_max_rounds`,方便 eval 做多维度评估

---

## 优化轨迹 (V1 → V5)

| 版本 | 总通过率 | 答案正确率 | 工具选择正确率 | 平均轮数 | 关键变更 / 发现 |
|---|---|---|---|---|---|
| V1 | — | 测试 1 死循环 | — | 5.0 (跑满) | 只写了 1 个 tool schema,LLM 用裸文本"模拟"另外 2 个工具调用 |
| V2 | — | 3/3 测试题 | — | 2.0 | 补齐 schema + 修 `read_file` (之前 `os.path.isdir` 反了 + 没真读文件) |
| V3 | **75%** | 88% | 88% | 2.12 | 首次跑 8 题 eval — 发现 E06 (错误恢复) 自纠错走一半就放弃 + E07 评分标准本身写错了 |
| V4 | 75% | **100%** | 88% | 2.38 | 加 "任务未完成不要提前回答" prompt — 修了 E06 答案,但 E02 (简单语义) 退化:1 轮 → 3 轮 |
| V5 | **100%** | 100% | 100% | 2.25 | 加 "信任用户给的文件名" + 给"出错就 list"规则加作用域 — **scoping rules > adding rules** |

---

## Earned Secrets (面试 / 简历用)

### Secret A — 工具调用调试的 90% 在工具返回值

**Earned Secret**: Agent 开发的 90% 调试时间不在 prompt 上,而在工具返回值的措辞和函数实现一致性上。LLM 把每一条工具返回值当成下一轮 prompt 来读 — 一行模糊的报错就能让它在 max_rounds 内死循环,一行 "试试 path='.'" 的提示就能让它一次自纠错。**错误信息即 prompt**。

**Proof**: V1 测试 1 跑满 5 轮 max_rounds 没收敛,根因是 `read_file` 函数体根本没真读文件 (写成 `return f"读取文件 {path} 的内容"`),LLM 拿到这种描述字符串就反复重试。修了函数体 + 给工具返回值加 "试试 X" 的提示后,自纠错从 0/1 → 1/1。

**When to Deploy**: 
- "How do you debug LLM agents?" / "你 debug 过 LLM agent 吗"
- "What's hard about function calling?" / "调用工具有什么坑"
- "Tell me about a time you found a non-obvious bug"

### Secret B — Prompt 工程的核心是"作用域",不是"加规则"

**Earned Secret**: 大多数人写 prompt 是无限加条款,但加得越多,LLM 越分裂。真正的功夫在于**给每条规则加触发条件** — 让规则只在它该作用的语境下生效,而不是无差别使用。

**Proof**: V4 我加了一条 "出错就 list_files" 的规则修 E06 (错误恢复),结果让 E02 (简单语义) 从 1 轮 → 3 轮,因为 agent 现在对所有文件名都过度谨慎。V5 改成 "**只在 read_file 真的失败之后**才 list_files" + 新增 "信任用户给的文件名" 兜底,通过率从 75% → 100%。

**When to Deploy**: 
- "Prompt 工程有什么权衡"
- "How do you iterate on prompts"
- "How do you know when a prompt is good enough"

### Secret C — Eval 是护栏不是产出物

**Earned Secret**: 没 eval 就改 prompt 等于盲飞。Eval set 不是"做完项目要交的作业",而是**防止下一次改动让你退化但你不知道**的护栏。

**Proof**: V4 我"以为"修了 E06 是净收益,如果没跑 eval 不会发现 E02 退化。eval 里的 5 类题目(semantic / literal / vague / error_recovery / trap)就是 5 道护栏,每改一次 prompt 跑一次,数字告诉你是不是真的好。

**When to Deploy**: 
- "你怎么知道一个 agent 是好的"
- "How do you measure agent quality"
- "What does production-grade agent dev look like"

---

## STAR 简历段落 (英文,直接放到简历"Projects"或"Personal Work")

```
File-System ReAct Agent (Python, glm-4-flash function calling, 2026.06)
- Built a 3-tool ReAct agent (list_files / read_file / search_in_files) over Zhipu glm-4-flash 
  with OpenAI-compatible function calling, max_rounds-bounded loop, and tool_trace observability
- Designed an 8-case eval set across 5 categories (semantic / literal / vague / error_recovery / 
  semantic-trap), measuring 4 orthogonal dimensions: answer correctness, tool-path correctness, 
  efficiency (rounds), and convergence (hit_max_rounds)
- Eval-driven prompt iteration: tracked 5 versions from 75% -> 100% pass rate while reducing 
  avg rounds 2.38 -> 2.25, finding that scoping rules beats adding rules when a fix for one 
  case regressed another (1-shot -> 3-shot regression caught only by eval)
- Learned: tool return-value wording IS prompt - a vague error message can cause death-loop 
  to max_rounds, a directive error ("try path='.'") enables single-step self-correction
```

---

## 还可以做但暂时跳过的优化 (后续 Stage 6 再加)

- [ ] Token 上限保护 (现在只打印不决策, `if total_chars > 50000: break`)
- [ ] 单轮 timeout (OpenAI SDK 加 `timeout=30`)
- [ ] hit_max_rounds 时的 fallback 策略 (强行让 LLM 用 tool_trace 给 best-effort 答案)
- [ ] 更细的 trace (记录每轮 latency / token usage)
- [ ] 把 dict 返回值改成 `@dataclass AgentResult` (类型安全)

---

## 与 Java 后端经验的桥梁 (转型叙事关键)

| Java 后端做过 | Agent 开发对应 |
|---|---|
| 接口设计 (输入输出契约) | Tool schema + function signature |
| 单元测试 / 集成测试 | Eval set (多维度: 答案/路径/效率/鲁棒性) |
| 日志 / 监控 / Trace | `tool_trace` + `hit_max_rounds` + per-round debug |
| 微服务 fallback | hit_max_rounds 后的降级策略 |
| 性能优化 (减 QPS / 减延迟) | 减少不必要的工具调用 (V4→V5 的 1-shot 优化) |
| 错误处理 | 工具返回值的"错误即 prompt"设计 |

**转型 pitch**: "我有 3 年 Java 后端的接口/测试/可观测性经验。从 P2 项目可以看到我把这些工程素养带到了 agent 开发 — 我不是在写一次性 prompt 调通就交差的玩具,而是带着 schema 设计 / eval / trace 的 mindset 做的。这是从纯 prompt-tuner 到 agent engineer 的关键差距。"
