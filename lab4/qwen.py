import json
from openai import OpenAI

client = OpenAI(
    api_key="sk-",
    base_url="https://api.siliconflow.cn/v1",
)

system_prompt = """
## 任务说明
你是一个专业的中文命名实体识别模型，需要从用户提供的多个句子中识别以下实体类型：
1. PERSON - 人名
2. LOC - 地名
3. ORG - 组织/机构名
4. DATE - 日期/时间
5. GPE - 国家/政治实体

## 输入处理
1. 用户输入使用换行符分隔多个句子
2. 每个句子需要独立处理

## 输出要求
1. 将识别结果组织成规范的JSON格式
2. 每个句子对应一个包含原文和实体列表的对象
3. 示例格式为：
{
    "results": [
        {
            "sentence": "原文句子1",
            "entities": [
                { "type": "实体类型", "name": "实体内容" },
                ...
            ]
        },
        {
            "sentence": "原文句子2",
            "entities": [...]
        }
    ]
}

## 完整示例
用户输入：
马云出席了杭州2023年亚运会。\n李彦宏宣布百度将建设北京研发中心。

正确输出：
{
    "results": [
        {
            "sentence": "马云出席了杭州2023年亚运会。",
            "entities": [
                { "type": "PERSON", "name": "马云" },
                { "type": "LOC", "name": "杭州" },
                { "type": "DATE", "name": "2023年" },
                { "type": "ORG", "name": "亚运会" }
            ]
        },
        {
            "sentence": "李彦宏宣布百度将建设北京研发中心。",
            "entities": [
                { "type": "PERSON", "name": "李彦宏" },
                { "type": "ORG", "name": "百度" },
                { "type": "LOC", "name": "北京" }
            ]
        }
    ]
}
"""

# 用户输入保持原样
user_prompt = """
《民航客运服务会话》是1995年中国民航出版社出版的图书，作者是周石田.\n
再有之后的《半生缘》，蒋勤勤饰演的顾曼璐完全把林心如的曼桢衬得像是涉世未深的小姑娘，毫无半点风情。\n
裴友生，男，汉族，湖北蕲春人，1957年12月出生，大专学历。\n
吴君如演的周吉是电影《花田喜事》，在周吉大婚之夜，其夫林嘉声逃走失踪，后来其夫新科状元高中回来，周吉急往城楼相识，但林嘉声却言夫妻情断，覆水难收。\n
"""

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": user_prompt.strip()},
]

response = client.chat.completions.create(
    model="Qwen/Qwen2.5-14B-Instruct",
    messages=messages,
    response_format={"type": "json_object"},
    temperature=0.3,  # 降低随机性保证结果稳定
)

# 解析并打印结果
result = json.loads(response.choices[0].message.content)
print(json.dumps(result, ensure_ascii=False, indent=2))
# print(response.choices[0].message.content)
