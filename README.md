# python-AI · LLM 应用工程练习集

Java 后端转型 LLM / Agent 开发的系统性练习仓库，从实验脚本演进为**分层清晰、可测试、可评估**的工程化代码，处处示范"用后端工程方法论做 AI 系统"。

本仓库包含两个核心项目：

| 项目 | 目录 | 一句话 |
|---|---|---|
| **P4 · Tool-Use / 错误恢复 Agent** | `p4_tool_agent/` + `scripts/p4_*` | 手撸 ReAct 的多轮工具调用 Agent，跨 Obsidian（本地文件）+ 本地 Git（子进程）异构工具集，用对照实验量化"错误信息即 Prompt" |
| **P3 · RAG Mini-Framework** | `rag/` | Day1~Day5 演进的工程化 RAG 框架，覆盖 chunking → embedding → rerank → abstain 完整链路 |

---

## P4 · Tool-Use / 错误恢复 Agent

> 手撸 Function Calling + ReAct loop，未使用 LangChain。核心是**异构工具统一抽象**与**错误恢复能力的定量归因**。

**三个工程亮点：**

1. **异构工具统一抽象**：用统一协议屏蔽"本地文件 IO"与"git 子进程"两类数据源，ReAct loop 无需感知来源（类比 Java Repository）。工具失败统一返回 `{ok, error, hint, retryable}` 结构化错误，把报错设计成 LLM 能消费的下一步引导（类比 `@ExceptionHandler` 统一响应体）。

2. **错误恢复定量实验**：对同一错误注入用例做 n=15/n=19 多次采样求行为分布，量化发现 **Agent"切换工具"能力（~60%）是"修正参数"能力（~10%）的约 6 倍** —— Agent 能理解顺序引导，但难以从工具返回值中提取正确值做参数替换。

3. **对照实验验证"错误信息即 Prompt"**：设计 `P4_HINT_MODE=detailed vs minimal` 两组错误提示做 A/B 对照，剥离 hint 里的"下一步引导"后，工具切换率从 60% 跌到 40%、"秒放弃"失败模式从罕见升至 60%，**量化出一句 hint 引导语约值 20 个百分点的恢复率**。

**核心认知**：LLM Agent 是概率分布而非确定函数，评估必须多次采样求分布；验证器本身就是一套软件工程（经拒答检测 → 实质内容 → grounding 检查三层迭代，修复了"Agent 幻觉复读伪造数据骗过评估"的假阳性）。

```bash
cd python-AI/
export ZHIPU_API_KEY=your_key
# 错误恢复冒烟（默认 detailed hint）
.venv/bin/python -m scripts.p4_day4_error_recovery_smoke
# 对照组（minimal hint）
P4_HINT_MODE=minimal .venv/bin/python -m scripts.p4_day4_error_recovery_smoke
```

---

## P3 · RAG Mini-Framework

一个从 Day 1 ~ Day 5 演进而来的**工程化 RAG 框架**。

从"实验脚本堆"转型为"分层清晰、可测试、可评估"的 mini-framework，示范 Java 后端视角下的 Python 工程化。

---

## 快速开始

```bash
# 1. 环境
cd python-AI/
export ZHIPU_API_KEY=your_key            # 智谱 embedding + chat + rerank 都用它
export HF_ENDPOINT=https://hf-mirror.com  # 国内跑 BGE 建议加速
uv sync                                    # 装依赖

# 2. 一键跑 4 路对照 (Day 5 灵魂实验)
uv run python -m scripts.compare_four_paths

# 3. 跑评估集 (3 case × 4 路 pipeline)
uv run python -m eval.run_eval

# 4. 跑单测 (mock API, 完全离线)
uv run python -m pytest tests/ -v
```

---

## 架构总览

```
┌────────────────────────────────────────────────────────────────┐
│                        RAGPipeline (@Service)                  │
│                                                                │
│  Query ──► [Rewriter?] ──► Retriever ──► [HardAbstain]         │
│                                            │                   │
│                                            ▼                   │
│                                        [Reranker?]             │
│                                            │                   │
│                                            ▼                   │
│                                        Generator ──► Answer    │
│                                            │                   │
│                                            ▼                   │
│                                       [SoftAbstain?]           │
│                                            │                   │
│                                            ▼                   │
│                                       RunResult (trace)        │
└────────────────────────────────────────────────────────────────┘
```

**6 个组件 = 3 必需 + 3 可选**:
- Retriever / Generator / HardAbstain → 必需
- Rewriter / Reranker / SoftAbstain → 可选,构造时不传就跳过整层

**4 路 pipeline 通过组件组合实现**,无 `if/else` 分派:

| 组合 | pipeline_name | 用途 |
|---|---|---|
| baseline | `RAGPipeline(retriever, gen, hard)` | Day 3 起点 |
| rewrite-only | `+ rewriter=Rewriter()` | rewrite 净贡献 |
| rerank-only | `+ reranker=BgeLocalReranker()` | rerank 净贡献 |
| rewrite+rerank | 全给上 | 生产版 |

---

## 目录结构

```
python-AI/
├── rag/                        # 核心 mini-framework
│   ├── __init__.py             # 包入口
│   ├── config.py               # 集中配置 (application.properties)
│   ├── trace.py                # RunTrace / RunResult dataclass (Response DTO)
│   ├── chunker.py              # 文档切分层 (3 策略)
│   ├── retriever.py            # 双塔检索 (embedding + 余弦)
│   ├── rewriter.py             # Query 改写 (LLM 预处理)
│   ├── reranker.py             # ABC + Zhipu/BGE 双实现 (cross-encoder 精排)
│   ├── generator.py            # LLM 生成
│   ├── abstain.py              # Hard/Soft 双层拒答护栏
│   └── pipeline.py             # RAGPipeline 编排器 (核心)
├── scripts/                    # 手动 smoke 脚本 (真调 API)
│   ├── _common.py              # 共用 builder + 打印器
│   ├── smoke_baseline.py       # 路 1
│   ├── smoke_rewrite_only.py   # 路 2
│   ├── smoke_rerank_only.py    # 路 3
│   ├── smoke_production.py     # 路 4
│   └── compare_four_paths.py   # 4 路对照 runner
├── tests/                      # pytest 单测 (mock API, 离线)
│   ├── conftest.py             # Fake 组件 + fixtures
│   ├── test_chunker.py
│   ├── test_retriever.py
│   ├── test_pipeline.py        # 编排逻辑 (核心)
│   ├── test_abstain.py
│   └── test_trace.py
├── eval/                       # 评估集 + judge
│   ├── cases.py                # 3 精选 case
│   ├── judge.py                # 关键词覆盖 + 拒答正确性
│   └── run_eval.py             # 4×3 矩阵 runner
├── mock_docs/                  # RAG 检索语料
│   └── backend_team_guide.md
├── .embed_cache/               # embedding 向量缓存 (内容 hash 自动失效)
└── README.md
```

---

## 分层职责 (对 Java 后端一句话映射)

| 模块 | Java 类比 | 一句话职责 |
|---|---|---|
| `config.py` | `application.properties` + `@ConfigurationProperties` | 集中配置,魔法常量禁止散落 |
| `trace.py` | Response DTO (`RunResult` / `RunTrace`) | dataclass 化 trace, IDE 补全 + JSON 序列化 |
| `chunker.py` | 文档预处理层 | 3 种切分策略,纯函数 |
| `retriever.py` | Repository (双塔检索) | 索引启动构建,查询用余弦排序,内容 hash cache |
| `rewriter.py` | Service (LLM 预处理) | Prompt Registry 分派版本,开闭原则 |
| `reranker.py` | `interface Reranker` + 2 实现 | ABC 依赖倒置,Zhipu / BGE 双实现 |
| `generator.py` | Service (LLM 生成) | build_context + chat.completions |
| `abstain.py` | Filter (双层护栏) | Hard/Soft 分成两个类,单一职责 |
| `pipeline.py` | `@Service RAGPipeline` (编排层) | 构造注入 6 组件,`answer(query)` 一行调用 |

---

## Earned Secrets (D1-D13 沉淀)

从 5 天实验里挖出来的、**只有踩坑过的人才知道**的工程 secret:

1. **`.npy` 向量缓存必须挂内容 hash**  
   纯文件名 cache key 有隐形 bug —— 换文档不换文件名 = 命中旧向量,search 结果全乱。
   `Retriever._auto_cache_key()` 用 MD5(chunks 内容) 做 key,内容变自动失效。

2. **Zhipu Rerank 必须传 `return_raw_scores=True`**  
   默认返回 sigmoid 后的分数,logits > 5 的差异全压到 0.99999+,失去区分度。
   Sanity check: `max_score - min_score < 0.1` 直接 `[WARN]`。

3. **中文语料下 Query 改写反而降分**  
   中文 query rewrite 成英文短语后,和中文文档向量对齐度下降,embedding cos 反而变低。
   Day 4.5 结论: rewrite 是双刃剑,得配 rerank 一起用。

4. **Rerank 阈值不能沿用 Embedding 阈值**  
   embedding cos ∈ [0, 1], BGE sigmoid 也 ∈ [0, 1],但**分布尺度完全不同**。
   直接套 0.30 阈值会**全部误拒 or 全部漏拒**。所以 `HardAbstain` 只判断 embedding 层 top1,在 rerank 之前。

5. **LLM 生成时用原 query,不用 rewritten**  
   rewrite 只服务向量检索层,让 LLM 看原始表述才符合用户意图。
   `RAGPipeline.answer()` 里 `self.generator.generate(query, context)`,不是 `effective_query`。

6. **"错误信息即 Prompt"**  
   所有 raise 必须写清具体值和有效范围,而不是 "invalid input"。
   例: `raise ValueError(f"overlap ({overlap}) 必须 < chunk_size ({chunk_size})")`。

7. **单测暴露真实 bug**  
   Phase 6 的 chunker 测试暴露了 Day 1 遗留的一个 bug —— 首片 `heading` 会带 `## ` 前缀。
   真实语料以 `# 一级标题` 开头,split 时刚好躲过;换个语料就炸。

---

## 关键设计决策

**为什么 Reranker 用 ABC 抽象基类**

`ZhipuReranker` 和 `BgeLocalReranker` 的调用方式必须完全一致,pipeline 才能通过依赖注入切换实现。Python `abc.ABC` + `@abstractmethod` 等价 Java `interface` + `abstract`,子类不实现 `rerank()` 时实例化直接 raise。

**为什么 `RerankHit` 用 TypedDict,`RetrievedChunk` 用 dataclass**

- `RerankHit` 是 **API 直接返回的结构**,契约层用 TypedDict 避免 dict → dataclass 的一次转换开销。
- `RetrievedChunk` 是**领域对象**,可能被下游多层调用,dataclass 提供类型安全 + IDE 补全 + `asdict()` 序列化。

**为什么 pipeline_name 用 `@property` 不用字段**

`pipeline_name` 从 `(has_rewriter, has_reranker)` 自动推断。用字段的话,改了 reranker 忘改 name 会漂移;用 property 每次实时计算,消除漂移可能。

**为什么 hard_abstain 判断 embedding top1,不判断 rerank 后 top1**

`HardAbstain.threshold` 按 embedding cos 尺度校准。rerank 分数尺度不同,在 rerank **之前**判断可以保证阈值语义一致。这是 Day 5 Earned Secret #4。

**为什么 BGE 模型用模块级 dict 做懒加载单例**

BGE 模型 ~568MB,加载 3-5 秒。每次 rerank 都新建实例 = 慢 30-50 倍。用 `_bge_model_cache: dict[str, CrossEncoder]` 缓存,首次 miss 时加载,之后所有调用共用同一个对象。等价 Spring 的 `@Component @Lazy`。

---

## 未来扩展 (Phase 9+)

- **LLM-as-judge**: `eval/judge.py::llm_judge_score()` 骨架已留,可换 GPT-4 打 1-5 分
- **Hybrid Search**: 加个 `BM25Retriever` 类,`RAGPipeline` 支持并行召回 + 融合排序
- **Streaming answer**: `Generator.generate_stream()` 返回 `Iterator[str]`,配合 SSE 用于 Web UI
- **多文档 index**: `Retriever` 加 `add_documents(new_chunks)` 增量方法

---

## 相关文件

- 学习笔记与设计决策沉淀在本地 Obsidian（未随仓库发布）。
