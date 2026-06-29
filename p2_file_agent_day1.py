import os
import json
from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("ZHIPU_API_KEY"),
    base_url="https://open.bigmodel.cn/api/paas/v4/"
)


# ==== 工具的"真实实现"(纯 Python,跟 LLM 无关) ====
def list_files(path: str) -> list:
    """列出指定目录下的文件名。"""
    # TODO 1: 用 os.listdir(path) 返回该目录下的所有文件名
    return os.listdir(path)


# ==== 工具的"schema 声明" (给 LLM 看的) ====
tools = [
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
    }
]


# ==== Agent 主循环 ====
def run_agent(user_query: str) -> str:
    messages = [
        # TODO 3: 加一条 system 消息,告诉 LLM 它是个文件助手,
        #         有 list_files 工具可用
        {"role":"system","content":"你是个专业的文件助手，你的任务是根据路径参数 path 查询这个目录下所有的文件名，返回一个数组，每个元素是一个文件名，你可以调用 list_files 工具来实现"},
        {"role": "user", "content": user_query}
    ]

    response = client.chat.completions.create(
        model="glm-4-flash",
        messages=messages,
        tools=tools
    )
    msg = response.choices[0].message

    # 检查 LLM 是否决定调用工具
    if msg.tool_calls:
        tool_call = msg.tool_calls[0]
        tool_name = tool_call.function.name
        tool_args = json.loads(tool_call.function.arguments)
        print(f"[Agent] LLM 决定调用工具: {tool_name}({tool_args})")

        # TODO 4: 根据 tool_name 调用对应的真实函数
        # 提示: 如果 tool_name == "list_files",
        #       就调 list_files(**tool_args)
        if tool_name == "list_files":
            tool_result = list_files(**tool_args)
        else:
            tool_result = None

        return f"工具返回结果: {tool_result}"
    else:
        return msg.content


if __name__ == "__main__":
    answer = run_agent("帮我列一下 . 这个目录有哪些文件")
    print(answer)