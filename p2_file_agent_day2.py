import os
import json
from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("ZHIPU_API_KEY"),
    base_url="https://open.bigmodel.cn/api/paas/v4/"
)


# ==== 工具实现层 ====
def list_files(path: str) -> list:
    return os.listdir(path)


def read_file(path: str) -> str:
    """读取文件内容,最多返回前 2000 字符。"""
    # TODO 1: 用 open(path, 'r', encoding='utf-8') 读文件内容
    #         注意限制返回长度,避免大文件爆 token
    #         提示: content = f.read(); return content[:2000]
    try:
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()
            return content[:2000]
    except Exception:
        return "读取文件失败"


def search_in_files(directory: str, keyword: str) -> list:
    """在目录下所有 .py 文件中搜索关键词,返回 [(file, line_no, line_text)] 列表。"""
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


# ==== 工具 schema 声明 ====
tools = [
    # TODO 2: 把 day1 的 list_files schema 复制过来
    {
        "type": "function",
        "function": {
            "name": "list_files",
            # TODO 2: 写一段 description,告诉 LLM 这个工具的用途
            "description": "列出指定目录下所有的文件名",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "要列出文件的目录路径"
                    }
                },
                "required": ["path"]
            }
        }
    },
    # TODO 3: 加一个 read_file 的 schema
    #         参数: path (string,必填)
    #         description: 用一句话说明"读取指定路径文件的内容"
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取指定路径文件的内容",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "要读取的文件路径"
                    }
                },
                "required": ["path"]
            }
        }
    },
    # TODO 4: 加一个 search_in_files 的 schema  
    #         参数: directory (string), keyword (string),都必填
    #         description: 提示"在目录下 .py 文件中搜索包含关键词的代码行"
    {
        "type": "function",
        "function": {
            "name": "search_in_files",
            "description": "在目录下 .py 文件中搜索包含关键词的代码行",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "要搜索的目录路径"
                    },
                    "keyword": {
                        "type": "string",
                        "description": "要搜索的关键词"
                    }
                },
                "required": ["directory", "keyword"]
            }
        }
    }


    ]


# ==== 工具调度器 ====
def execute_tool(tool_name: str, tool_args: dict):
    """根据工具名调用真实函数。"""
    # TODO 5: 用 if/elif 分支处理 3 个工具
    #         注意: search_in_files 有 2 个参数,要用 **tool_args 解包
    if tool_name == "list_files":
        return list_files(**tool_args)
    elif tool_name == "read_file":
        return read_file(**tool_args)
    elif tool_name == "search_in_files":
        return search_in_files(**tool_args)
    else:
        return f"未知工具: {tool_name}"


# ==== Agent 主循环 ====
def run_agent(user_query: str) -> str:
    messages = [
        {"role": "system", "content": (
            "你是一个文件助手。用户会请你查找/读取/搜索文件。"
            "如果用户的问题需要操作文件,使用提供的工具。"
            "如果用户的问题与文件无关 (如问天气、闲聊),直接回答,不要调用工具。"
        )},
        {"role": "user", "content": user_query}
    ]

    response = client.chat.completions.create(
        model="glm-4-flash",
        messages=messages,
        tools=tools
    )
    msg = response.choices[0].message

    if msg.tool_calls:
        tool_call = msg.tool_calls[0]
        tool_name = tool_call.function.name
        tool_args = json.loads(tool_call.function.arguments)
        print(f"[Agent] 决定调用: {tool_name}({tool_args})")

        tool_result = execute_tool(tool_name, tool_args)
        return f"结果: {tool_result}"
    else:
        return f"[LLM 直接回答] {msg.content}"


if __name__ == "__main__":
    test_queries = [
        # "列一下 . 目录有哪些文件",
        # "读一下 notes_summary.py 的内容",
        "在 py 文件中搜索 client.chat",
        # "今天天气怎么样"
    ]
    for q in test_queries:
        print(f"\n用户: {q}")
        print(run_agent(q))
        print("-" * 50)