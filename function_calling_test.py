import os
import json
from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("ZHIPU_API_KEY"),
    base_url="https://open.bigmodel.cn/api/paas/v4/"
)

# 定义一个 "工具"：让 LLM 学会把用户需求拆成结构化 query
tools = [
    {
        "type": "function",
        "function": {
            "name": "extract_search_intent",
            "description": "从用户的自然语言查询中提取结构化的商品搜索意图",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "商品类目,如 '蓝牙耳机' / '运动鞋' / '保温杯'"
                    },
                    "max_price": {
                        "type": "number",
                        "description": "最高预算,单位元,无则填 -1"
                    },
                    "min_price": {
                        "type": "number",
                        "description": "最低预算,单位元,无则填 -1"
                    },
                    "scenario": {
                        "type": "string",
                        "description": "使用场景,如 '通勤' / '运动' / '送礼',无则填空字符串"
                    },
                    "keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "其他关键词数组,如品牌偏好/功能特性"
                    }
                },
                "required": ["category", "max_price", "min_price", "scenario", "keywords"]
            }
        }
    }
]

# 测试用例:5 条不同复杂度的 query
test_queries = [
    "500 元以内适合通勤的蓝牙耳机",
    "想买双跑步用的鞋,预算 800",
    "送女朋友生日礼物,2000 块内的口红",
    "保温杯",
    "1000 到 3000 的索尼相机,要轻便适合旅游的"
]

print("=" * 60)
print("Function Calling 能力测试 — glm-4-flash")
print("=" * 60)

success = 0
for i, query in enumerate(test_queries, 1):
    print(f"\n[Test {i}] Query: {query}")
    try:
        response = client.chat.completions.create(
            model="glm-4-flash",
            messages=[{"role": "user", "content": query}],
            tools=tools,
            tool_choice="auto"
        )
        msg = response.choices[0].message

        if msg.tool_calls:
            args = json.loads(msg.tool_calls[0].function.arguments)
            print(f"  ✅ Parsed: {json.dumps(args, ensure_ascii=False, indent=2)}")
            success += 1
        else:
            print(f"  ❌ 没触发 function calling,LLM 直接回复: {msg.content[:80]}")
    except Exception as e:
        print(f"  ❌ Error: {e}")

print("\n" + "=" * 60)
print(f"通过率: {success}/{len(test_queries)}")
print("=" * 60)