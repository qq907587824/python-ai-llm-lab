"""
p4_tool_agent/tools/mock.py —— D2 Mock tool 实现 (半真数据)

D2 目的:
    不做 embedding,不实现 chunker 完整逻辑,只做**字面 grep** —— 让 ReAct loop
    先跑通,tool 内部实现 D3 (Phase 3) 再升级为 embedding + section 切分.

设计取舍:
    - search_notes: 遍历 vault/agent/**/*.md,字面 grep,返回粗切的 section 摘要
    - list_my_commits: 完全 mock 假数据 (不调 gh CLI,D3 再接真调)
    - create_note: **不写盘**,只打印会写入的内容 (D2 观察 LLM 决策,不产生副作用)

Java 类比:
    这一层 = @MockBean —— 接口签名和真实一致,内部 return 假数据.
    D3 再换 @Bean 真实实现.
"""
import re
from pathlib import Path
from typing import Any

from p4_tool_agent import config


# ==== Obsidian: search_notes (半真: 字面 grep vault) =====================


def _split_sections(md_content: str, file_path: str) -> list[dict[str, Any]]:
    """
    把一份 md 文件切成 section 列表 (按 ### / #### 标题).

    D2 版本粗切:
        - 按 config.OBSIDIAN_SECTION_HEADING_LEVELS (默认 [3, 4]) 切
        - section_title = 标题行去掉 # 号
        - content = 标题下方到下一个同级/上级标题之间的全部内容
        - note_id = f"{file_path}#{section_title}"

    D3 会升级为 structural-then-recursive (P3 D1 chunker 的方法论).
    """
    lines = md_content.split("\n")
    sections: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    heading_pattern = re.compile(r"^(#{1,6})\s+(.+)$")

    for line in lines:
        m = heading_pattern.match(line)
        if m and len(m.group(1)) in config.OBSIDIAN_SECTION_HEADING_LEVELS:
            if current:
                sections.append(current)
            title = m.group(2).strip()
            current = {
                "note_id": f"{file_path}#{title}",
                "file_path": file_path,
                "section_title": title,
                "content_lines": [],
            }
        elif current:
            current["content_lines"].append(line)

    if current:
        sections.append(current)

    for sec in sections:
        sec["content"] = "\n".join(sec.pop("content_lines")).strip()
    return sections


def _iter_all_sections() -> list[dict[str, Any]]:
    """扫描 vault/agent/ 下所有 .md,返回全部 section."""
    all_sections: list[dict[str, Any]] = []
    for md_path in config.OBSIDIAN_AGENT_DIR.rglob("*.md"):
        rel = md_path.relative_to(config.OBSIDIAN_VAULT_PATH).as_posix()
        try:
            content = md_path.read_text(encoding="utf-8")
        except Exception:
            continue
        all_sections.extend(_split_sections(content, rel))
    return all_sections


def search_notes(query: str, limit: int = 10) -> list[dict[str, Any]]:
    """
    字面 grep 搜索所有 section, 按匹配度粗排.

    评分规则 (D2 简易版):
        - section_title 命中 query = +10
        - content 每命中一次 query = +1
        - 完全不命中 = 不返回

    D3 换成 embedding + rerank.
    """
    all_sections = _iter_all_sections()
    q_lower = query.lower()
    scored: list[tuple[float, dict[str, Any]]] = []

    for sec in all_sections:
        title_hit = q_lower in sec["section_title"].lower()
        content_hits = sec["content"].lower().count(q_lower)
        score = (10 if title_hit else 0) + content_hits
        if score == 0:
            continue
        scored.append((score, sec))

    scored.sort(key=lambda x: -x[0])
    top = scored[:limit]

    return [
        {
            "note_id": sec["note_id"],
            "file_path": sec["file_path"],
            "section_title": sec["section_title"],
            "snippet": sec["content"][: config.OBSIDIAN_SNIPPET_LENGTH],
            "score": score,
        }
        for score, sec in top
    ]


# ==== Obsidian: read_section (D2 反证实验新增) ============================


def read_section(note_id: str) -> dict[str, Any]:
    """
    D2 反证实验: 按 note_id 读单条 section 的**完整正文**.

    验证假设: search_notes snippet 砍到 50 字后, LLM 是否会主动调此 tool 拿全文.

    note_id 约定: f"{rel_path}#{section_title}", 由 search_notes 返回原样传回.
    """
    if "#" not in note_id:
        return {
            "error": "invalid_note_id",
            "hint": (
                "note_id 必须是 `<file_path>#<section_title>` 格式,"
                "从 search_notes 的返回值里直接取,不要自己拼。"
            ),
            "received": note_id,
        }

    file_rel, section_title = note_id.split("#", 1)
    md_path = config.OBSIDIAN_VAULT_PATH / file_rel

    if not md_path.exists():
        return {
            "error": "file_not_found",
            "hint": "note_id 指向的文件不存在,请先用 search_notes 定位。",
            "file_path": file_rel,
        }

    try:
        content = md_path.read_text(encoding="utf-8")
    except Exception as e:
        return {"error": "read_failed", "hint": str(e), "file_path": file_rel}

    sections = _split_sections(content, file_rel)
    for sec in sections:
        if sec["section_title"] == section_title:
            return {
                "note_id": sec["note_id"],
                "file_path": sec["file_path"],
                "section_title": sec["section_title"],
                "content": sec["content"],
                "content_length": len(sec["content"]),
            }

    return {
        "error": "section_not_found",
        "hint": (
            "文件里没有匹配的 section_title. "
            "请重新调 search_notes 拿最新 note_id,不要自己改标题。"
        ),
        "file_path": file_rel,
        "requested_title": section_title,
    }


# ==== GitHub: list_my_commits (完全 mock) ================================


def list_my_commits(days: int = 7, repo: str | None = None) -> list[dict[str, Any]]:
    """
    D2 mock: 返回固定假数据. D3 接真实 gh CLI.
    """
    fake_commits = [
        {
            "hash": "a1b2c3d",
            "message": "feat: add rerank baseline eval",
            "repo": "qq907587824/lark-cli",
            "date": "2026-07-11",
        },
        {
            "hash": "e4f5g6h",
            "message": "fix: correct threshold for hard abstain",
            "repo": "qq907587824/lark-cli",
            "date": "2026-07-10",
        },
        {
            "hash": "i7j8k9l",
            "message": "docs: add P3 project summary",
            "repo": "qq907587824/personal-notes",
            "date": "2026-07-09",
        },
    ]
    if repo:
        fake_commits = [c for c in fake_commits if c["repo"] == repo]
    return fake_commits[:5]


# ==== Obsidian: create_note (D2 只打印不写盘) =============================


def create_note(path: str, content: str, tags: list[str] | None = None) -> dict[str, Any]:
    """
    D2 mock: 不写盘, 只打印将要写入的内容.
    这样 LLM 拿到"成功" 响应, 但真实 vault 不受污染.
    D4 (错误恢复) 再考虑真的写盘 + 权限校验.
    """
    tags = tags or []
    print(f"\n  [MOCK create_note] would write to: {path}")
    print(f"  [MOCK create_note] tags: {tags}")
    print(f"  [MOCK create_note] content preview: {content[:100]!r}...")
    return {
        "path": path,
        "status": "created (mock, not written to disk)",
        "tags": tags,
    }


# ==== 分派表 (给 ReAct loop 用) ==========================================

TOOL_DISPATCH: dict[str, Any] = {
    "search_notes": search_notes,
    "read_section": read_section,
    "list_my_commits": list_my_commits,
    "create_note": create_note,
}
