import os
import json
from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("ZHIPU_API_KEY"),
    base_url="https://open.bigmodel.cn/api/paas/v4/"
)


# ==== 工具实现层 (沿用 day2) ====
def list_files(path: str) -> list:
    if not os.path.isdir(path):
        return (f"错误: 目录 {path} 不存在"
        f"如果你不知道用户提问的目录是否存在,请先尝试'.'当前目录")
    return os.listdir(path)


def read_file(path: str) -> str:
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()[:2000]
    except Exception as e:
        return f"错误: {e}"


def search_in_files(directory: str, keyword: str) -> list:
    if not os.path.isdir(directory):
        return f"错误: 目录 {directory} 不存在"
    results = []
    for filename in os.listdir(directory):
        if not filename.endswith('.py'):
            continue
        filepath = os.path.join(directory, filename)
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                for line_no, line in enumerate(f, start=1):
                    if keyword in line:
                        results.append((filename, line_no, line.strip()))
        except Exception:
            continue
    return results


# ==== 工具 schema 声明 (沿用 day2) ====
tools = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "列出指定目录下的所有文件名",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "要列出文件的目录路径"}
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取指定路径文件的内容,最多返回前 2000 字符",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "要读取的文件路径"}
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_in_files",
            "description": "在指定目录下的 .py 文件中搜索包含关键词的代码行,返回 (文件名, 行号, 行内容) 列表",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {"type": "string", "description": "搜索目录"},
                    "keyword": {"type": "string", "description": "要搜索的关键词"}
                },
                "required": ["directory", "keyword"]
            }
        }
    }
]


def execute_tool(tool_name: str, tool_args: dict):
    if tool_name == "list_files":
        return list_files(**tool_args)
    elif tool_name == "read_file":
        return read_file(**tool_args)
    elif tool_name == "search_in_files":
        return search_in_files(**tool_args)
    else:
        return f"未知工具: {tool_name}"


# ==== Day 3 的核心: ReAct Loop ====
def run_agent(user_query: str, max_rounds: int = 5) -> str:
    """运行一个多轮 agent 循环,最多 max_rounds 轮防止死循环。"""
    messages = [
        {"role": "system", "content": (
            "你是一个文件助手。你有 list_files / read_file / search_in_files 三个工具。"
            "请根据用户问题逐步调用工具,直到能回答用户。"
            "如果工具返回错误,根据错误信息调整参数后重试。"
            "如果用户问题与文件无关,直接回答,不调用工具。"
            # 修复: 修复 LLM  当提问例如代码中用了什么模型，会根据模型字面名称去搜索而不是根据代码内容去搜索的问题
            "当用户提问代码里用了什么/做了什么/调用了什么这类**语义性问题**,应该优先用 read_file 去完整理解代码，而不是直接去搜关键字，search_in_files 只用于搜索字符串字面量"
        )},
        {"role": "user", "content": user_query}
    ]

    for round_num in range(1, max_rounds + 1):
        print(f"\n--- Round {round_num} ---")

        # TODO 1: 调用 LLM,把 messages 和 tools 都传进去
        response = client.chat.completions.create(
            model="glm-4-flash",
            messages=messages,
            tools=tools,
            tool_choice="auto"
        ) 
        msg = response.choices[0].message

        # TODO 2: 检查 LLM 是否决定调工具
        # 如果 msg.tool_calls 为空 -> LLM 不想调工具了,直接返回 msg.content
        # 如果 msg.tool_calls 不为空 -> 执行工具,把结果加回 messages 让 LLM 继续看
        if not msg.tool_calls:
            print(f"[LLM 决定不再调工具,直接回答]")
            return msg.content
        else:
            print(f"[LLM 决定调用工具] {msg.tool_calls}")
    

        # 把 LLM 的"我要调工具"这条消息加进 messages
        # 注意: 这里必须用 model_dump() 或手动构造,因为 SDK 的 message 对象要序列化
        messages.append({
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments
                    }
                } for tc in msg.tool_calls
            ]
        })

        # 处理每个 tool call
        for tc in msg.tool_calls:
            tool_name = tc.function.name
            tool_args = json.loads(tc.function.arguments)
            print(f"[Agent] 调用: {tool_name}({tool_args})")

            # TODO 3: 执行工具,拿到结果
            tool_result = execute_tool(tool_name, tool_args)  # ← 你写

            print(f"[Tool] 返回: {str(tool_result)[:200]}")

            # TODO 4: 把工具结果加回 messages,让下一轮 LLM 看到
            # 格式必须是: {"role": "tool", "tool_call_id": tc.id, "content": str(tool_result)}
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": str(tool_result)
            })

    return "[已达最大轮数,强制结束]"


if __name__ == "__main__":
    test_queries = [
        # 测试 1: 单轮就能完成
        # "列一下 . 目录有哪些文件",
        # 测试 2: 多轮 — 先读文件,再回答内容相关问题
        # "看一下 notes_summary.py 里用了哪个 LLM 模型?",
        # 测试 3: 错误恢复 — 故意不给目录,看 LLM 会不会自己 retry
        "在 py 文件中搜索 client.chat",
    ]
    for q in test_queries:
        print("\n" + "=" * 60)
        print(f"用户: {q}")
        print("=" * 60)
        answer = run_agent(q)
        print(f"\n>>> Final: {answer}")