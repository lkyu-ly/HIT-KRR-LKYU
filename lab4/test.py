from ltp import LTP

ltp = LTP(local_files_only=True)  # 加载模型

sentences = [
    "中国民航出版社出版了周石田的图书",
    "哈尔滨工业大学本科教学管理与服务平台",
]

for sentence in sentences:
    result = ltp.pipeline([sentence], tasks=["cws", "ner"])
    print(result.ner)
