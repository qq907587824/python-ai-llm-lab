"""
p4_tool_agent/tools/schemas.py —— Function Calling tool schema 定义

D1 交付: 只定义 schema,不实现函数体 (Phase 3 才写实现).

Java 后端类比:
    Schema = SpringDoc / OpenAPI YAML 里的接口签名
    - 描述"这个 API 长什么样",给客户端 (LLM) 参考
    - 不包含实现逻辑
    - LLM 拿到 schema 后决定要不要调、传什么参数

设计原则 (D1 前先立好):
    1. description 是 prompt 的一部分 —— LLM 靠这句话决定要不要调
    2. 参数 required 越少越好 —— 减少 LLM 幻觉参数的空间
    3. enum 优先于自由文本 —— 关键分类字段用 enum 约束
    4. 副作用 tool 的 description 必须写清"会改什么"(create_note)

D22 预立 flag (Tool 返回粒度): search_notes 返回 section 粒度不是 file 粒度
"""

# ==== Obsidian: 只读 tool ================================================

SEARCH_NOTES_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_notes",
        "description": (
            "在 Obsidian 笔记库里按关键词搜索,返回匹配的**笔记 section 摘要**(每条只有前 50 字 snippet)。"
            "每条结果包含 note_id / 所在文件 / section 标题 / 简短 snippet。"
            "**snippet 只是摘要**,如果需要看完整内容必须用 read_section(note_id)。"
            "适用场景: 用户问某个主题、某条编号笔记 (如 D14) 时先用此 tool 定位。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "搜索关键词。可以是主题词 (如 rerank / rewrite)、笔记编号 (如 D14)、或自然语言短语。",
                },
                "limit": {
                    "type": "integer",
                    "description": "最多返回多少条 section 摘要,默认 10。",
                    "default": 10,
                },
            },
            "required": ["query"],
        },
    },
}


READ_SECTION_SCHEMA = {
    "type": "function",
    "function": {
        "name": "read_section",
        "description": (
            "按 note_id 读取单条 Obsidian 笔记的**完整内容**(不是 snippet)。"
            "适用场景: search_notes 返回的 snippet 不足以回答用户问题,需要拿完整正文时使用。"
            "note_id 格式必须是 search_notes 返回的原始值 (如 `agent/agent 学习笔记.md#D14. 阈值必须尺度对齐`)。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "note_id": {
                    "type": "string",
                    "description": "从 search_notes 返回结果里拿到的 note_id 原文,不要自己拼。",
                },
            },
            "required": ["note_id"],
        },
    },
}


# ==== Local Git: 只读 tool (D3 决策修订: gh CLI → local git) ==============

LIST_LOCAL_REPOS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "list_local_repos",
        "description": (
            "列出本地可用的 git 仓库路径列表。"
            "每条包含 path / exists / is_git_repo。"
            "适用场景: 用户问'最近做了什么'、'git 复盘'时,先调此 tool 拿仓库路径,再传给 list_local_commits。"
            "**不要自己猜 repo_path**,一定要通过这个 tool 拿。"
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
}


LIST_LOCAL_COMMITS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "list_local_commits",
        "description": (
            "列出指定本地仓库最近 N 天的 commit (通过 git log)。"
            "每条包含 hash / author / date / message。"
            "适用场景: 用户问'最近做了什么'、'本周提交了什么'、'git 复盘'时使用。"
            "**前置**: repo_path 必须先从 list_local_repos 拿, 不要自己拼。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "repo_path": {
                    "type": "string",
                    "description": "仓库绝对路径, 从 list_local_repos 返回值取。",
                },
                "days": {
                    "type": "integer",
                    "description": "回溯天数, 默认 7, 上限 365。必须是正整数。",
                    "default": 7,
                },
                "author": {
                    "type": "string",
                    "description": "可选作者过滤 (支持 name 或 email 子串, 如 'Azr.')。不传则返回所有作者。",
                },
            },
            "required": ["repo_path"],
        },
    },
}


READ_COMMIT_DIFF_SCHEMA = {
    "type": "function",
    "function": {
        "name": "read_commit_diff",
        "description": (
            "读单个 commit 的完整 diff (通过 git show), 超过 500 行会截断并标记 [TRUNCATED]。"
            "适用场景: list_local_commits 返回的 message 不足以理解改动时, 用此 tool 拿详情。"
            "**前置**: commit_hash 必须从 list_local_commits 返回值取, 不要自己拼十六进制。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "repo_path": {
                    "type": "string",
                    "description": "仓库绝对路径, 从 list_local_repos 返回值取。",
                },
                "commit_hash": {
                    "type": "string",
                    "description": "commit hash (4-40 位十六进制), 从 list_local_commits 返回值取。",
                },
            },
            "required": ["repo_path", "commit_hash"],
        },
    },
}


# ==== Obsidian: 写入 tool (唯一副作用) =====================================

CREATE_NOTE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "create_note",
        "description": (
            "在 Obsidian vault 里**创建一个新的 markdown 文件**。"
            "副作用: 会真的写盘 —— 只在明确需要生成新笔记时调用 "
            "(如 weekly review / 会议纪要 / 学习总结)。"
            "如果只是想补充已有笔记,不要用此 tool,应该用 append_section (Phase 3 才有)。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "相对 vault 根目录的路径,必须以 .md 结尾 "
                        "(如 weekly-review/2026-W28.md)。"
                        "如果目录不存在会自动创建。"
                    ),
                },
                "content": {
                    "type": "string",
                    "description": "markdown 格式的完整笔记内容。",
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Obsidian tags 列表 (如 ['weekly', 'agent'])。可空。",
                    "default": [],
                },
            },
            "required": ["path", "content"],
        },
    },
}


# ==== 汇总导出 (方便 script 直接 import) ===================================

ALL_SCHEMAS = [
    SEARCH_NOTES_SCHEMA,
    READ_SECTION_SCHEMA,
    LIST_LOCAL_REPOS_SCHEMA,
    LIST_LOCAL_COMMITS_SCHEMA,
    READ_COMMIT_DIFF_SCHEMA,
    CREATE_NOTE_SCHEMA,
]
"""
D3 版: 6 个 schema
    - Obsidian 只读: search_notes / read_section (D2 继承)
    - Local Git 只读: list_local_repos / list_local_commits / read_commit_diff (D3 新增)
    - Obsidian 写入: create_note (D2 继承, 仍是 mock 不写盘)

D3 移除:
    - list_my_commits (gh CLI 版, 假成功但空)
"""
