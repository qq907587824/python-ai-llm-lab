import os
import json
from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("ZHIPU_API_KEY"),
    base_url="https://open.bigmodel.cn/api/paas/v4/"
)


def summarize_notes(raw_notes: str) -> dict:
    """把原始笔记交给 LLM,返回结构化结果。"""

    # TODO 1: 写一个 system prompt,告诉 LLM 它是个会议笔记整理助手,
    #         输出要包含 summary / todos / decisions 三个字段。
    system_prompt = """
    你是一个专业的会议笔记整理助手,你的任务是根据会议记录,提取出会议的摘要、待办事项和决策。
    输出要包含 summary / todos / decisions 三个字段。
    todos: 对象数组,每个元素结构如下:
    { 
    "task": "待办事项的简短描述",
    "deadline": "截止时间,例如 '周五' / '下周一' / '今晚' / '2026-06-15';如果原文未提到具体时间,填 null"
    }

    要求:
    - 必须输出合法 JSON
    - 如果三个字段中某个为空，则要把它输出为空数组 []
    - 不要输出除了 JSON 结构外的任何内容

    """

    response = client.chat.completions.create(
        model="glm-4-flash",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role":"user","content":raw_notes}
            # TODO 2: 这里要把 raw_notes 作为用户输入传进去,
            #         消息格式参考上面那行。
        ],
        response_format={"type": "json_object"}
    )

    # TODO 3: 从 response 里把 LLM 的回复拿出来,
    #         它是个 JSON 字符串,要解析成 Python dict 才能返回。
    #         提示: response.choices[0].message.content 是字符串,
    #         需要用 json.loads(...) 转换。

    result = json.loads(response.choices[0].message.content)
    return result


if __name__ == "__main__":
    test_notes = """
    今天和产品张总开会讨论了 Q3 OKR。
    确定上半年 NL2SQL 项目延期到 Q4 启动,因为人力不够。
    我下周需要先调研 3 个开源方案,周五给出对比文档。
    另外测试同学反馈线上有个数据丢失 bug,我负责今晚定位。
    """
    print(summarize_notes(test_notes))