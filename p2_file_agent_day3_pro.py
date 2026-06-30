import os
import json
from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("ZHIPU_API_KEY"),
    base_url="https://open.bigmodel.cn/api/paas/v4/"
)


# ==== 工具层：用"错误即 prompt"原则改写 ====
def list_files(path: str):
    # TODO 1: 如果 path 不存在,返回字符串
    if not os.path.exists(path):
        return f"路径 '{path}' 不存在。如果你不知道用户在哪个目录,请尝试 path='.'"
    #   而不是抛异常
    return os.listdir(path)


def read_file(path: str):
    if not os.path.exists(path):
        return f"路径 '{path}' 不存在。如果你不确定文件名,先用 list_files(path='.') 看当前目录有哪些文件"
    if os.path.isdir(path):
        return f"'{path}' 是目录而不是文件,请改用 list_files(path='{path}'),或者指定一个具体的文件名"
    try:
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()
        return content[:2000]
    except Exception as e:
        return f"读取文件失败: {type(e).__name__}: {e}"


def search_in_files(directory: str, keyword: str):
    """字面搜索 keyword in .py 文件。"""
    if not os.path.exists(directory):
        return f"目录 '{directory}' 不存在。请尝试 directory='.'"
    if not os.path.isdir(directory):
        return f"'{directory}' 不是目录,无法在内部搜索"
    
    results = []
    for filename in os.listdir(directory):
        if not filename.endswith('.py'):
            continue
        filepath = os.path.join(directory, filename)
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                for line_no, line in enumerate(f, start=1):
                    if keyword in line:
                        results.append(f"{filename}:{line_no}: {line.strip()}")
        except Exception:
            continue
    
    if not results:
        return f"在 {directory} 下的 .py 文件中没找到字面匹配 '{keyword}' 的行"
    return "\n".join(results[:30])  # 限制返回行数,避免 token 爆炸


# ==== 工具 schema (从 day2 复制,改进 description) ====
tools = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": (
                "列出指定目录下的所有文件名。"
                "用于:用户问'有哪些文件'/'目录里有什么'。"
                "不要在:用户问'某文件里有什么'时用,那应该用 read_file。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "目录路径,常用 '.'"}
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "读取单个文件的完整内容(前 2000 字)。"
                "用于:用户问'某文件里有什么/用了什么模型/调用了什么 API'这种语义问题。"
                "不要在:用户问'有哪些文件'时用,那应该用 list_files。"
                "注意:path 必须是文件名(如 'foo.py'),不是目录名(如 '.')。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径,例如 'notes_summary.py'。不要传目录,目录用 list_files"}
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_in_files",
            "description": (
                "字面意思在文件夹里搜索字符串，匹配对应的文件。"
                "用于:用户问'在某某路径下搜索某某文件'。"
                "不要在:用户问'某文件里有什么'时用,那应该用 read_file。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {"type": "string", "description": "目录路径,常用 '.'"},
                    "keyword": {"type": "string", "description": "要搜索的关键词"}
                },
                "required": ["directory", "keyword"]
            }
        }
    }
    # TODO 3: 写 read_file 的 schema
    #   description 要包含: 
    #   "读取整个文件内容用于理解。
    #   适用于: 当你需要理解代码做什么/用了什么模型/调用了什么 API,
    #   要先 read_file 而不是 search_in_files。"
    
    # TODO 4: 写 search_in_files 的 schema
    #   description 要包含:
    #   "字面搜索字符串。
    #   只用于: 找具体的函数名/字段名/字符串字面量。
    #   不要用于: 语义性问题(如'代码用了什么模型'),那种问题用 read_file。"
]


# ==== 工具调度 ====
def execute_tool(tool_name: str, tool_args: dict) -> str:
    try:
        if tool_name == "list_files":
            result = list_files(**tool_args)
        elif tool_name == "read_file":
            result = read_file(**tool_args)
        elif tool_name == "search_in_files":
            result = search_in_files(**tool_args)
        else:
            return f"未知工具: {tool_name}"
        return str(result)
    except TypeError as e:
        # 参数不匹配
        return f"工具参数错误: {e}。请检查工具 schema 里要求的参数名"
    except Exception as e:
        return f"工具执行异常: {type(e).__name__}: {e}"


# ==== ReAct 主循环 (带 token 控制) ====
def run_agent(user_query: str, max_rounds: int = 5, verbose: bool = True) -> dict:
    messages = [
        {"role": "system", "content": (
            "你是一个文件查看助手。你有 3 个工具:\n"
            "- list_files: 列目录\n"
            "- read_file: 读单个文件的完整内容(用于'理解'文件内容)\n"
            "- search_in_files: 字面搜索字符串(只用于找具体的函数名/类名)\n\n"
            "工具选择原则:\n"
            "1. 用户问'代码里用了什么/做了什么/调用了什么 API'这种**语义问题**,"
            "   必须用 read_file 读完整内容来理解,不要用 search\n"
            "2. 用户问'哪些文件包含字符串 X',才用 search_in_files\n"
            "3. **信任用户给的文件名**:如果用户给了具体文件名(如 'foo.py'),"
            "   直接 read_file 即可,不要先 list_files 验证。先信任,出错再纠正\n"
            "4. **任务未完成时不要提前回答**:如果你只拿到了中间结果(如文件列表),"
            "   而用户最初的问题还没回答(如'用了什么模型'),你必须继续调工具完成任务,"
            "   不要把中间结果直接当成最终答案返回\n"
            "5. **错文件名要纠正,但只在 read_file 真的失败之后**:"
            "   如果 read_file 报错说文件不存在,这时再用 list_files 看真实文件名,"
            "   然后**再次 read_file** 正确的文件名,而不是停在列表上\n"
            "6. 工具调用失败时,看错误信息,**根据提示**修改参数\n"
            "7. 当你能回答用户的**最初问题**时,直接回答,不要再调工具"
        )},
        {"role": "user", "content": user_query}
    ]
    tool_trace = []

    for round_num in range(1, max_rounds + 1):
        if verbose:
            print(f"\n--- Round {round_num} ---")

        total_chars = sum(len(str(m)) for m in messages)
        if verbose:
            print(f"[Debug] messages 总字符数: {total_chars}")
        
        response = client.chat.completions.create(
            model="glm-4-flash",
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )
        msg = response.choices[0].message

        if msg.tool_calls:
            tool_call = msg.tool_calls[0]
            tool_name = tool_call.function.name
            tool_args = json.loads(tool_call.function.arguments)
            tool_trace.append({"name": tool_name, "args": tool_args})
            
            if verbose:
                print(f"[Agent] 调用: {tool_name}({tool_args})")

            tool_result = execute_tool(tool_name, tool_args)
            
            if verbose:
                print(f"[Tool] {tool_result[:200]}")

            messages.append(msg.model_dump())
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": tool_result
            })
        else:
            if verbose:
                print(f"[Agent 最终回答]")
            return {
                "answer": msg.content,
                "rounds": round_num,
                "tool_trace": tool_trace,
                "hit_max_rounds": False,
            }

    return {
        "answer": "(达到最大轮次,未得到最终答案)",
        "rounds": max_rounds,
        "tool_trace": tool_trace,
        "hit_max_rounds": True,
    }


# ==== 测试 ====
if __name__ == "__main__":
    test_queries = [
        # 关键测试 1: 验证"语义问题应该 read_file 而不是 search"
        "看一下 notes_summary.py 里用了哪个 LLM 模型?",
        
        # 关键测试 2: 验证"错误信息引导自纠错"
        "在 py 文件里搜索 client.chat",
        
        # 关键测试 3: 必须多轮才能完成
        "看看当前目录里哪个 .py 文件用了 glm-4-flash 这个模型名",
    ]
    
    for q in test_queries:
        print(f"\n{'='*60}")
        print(f"用户: {q}")
        print(f"{'='*60}")
        result = run_agent(q)
        print(f"\n>>> Final: {result['answer']}")