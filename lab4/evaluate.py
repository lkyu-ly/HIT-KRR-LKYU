import os
import torch
from config import NerConfig
from model import BertNer
from transformers import BertTokenizer


def load_model_and_tokenizer(data_name="duie"):
    # 初始化配置
    args = NerConfig(data_name)

    # 加载tokenizer
    tokenizer = BertTokenizer.from_pretrained(args.bert_dir)

    # 初始化模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BertNer(args)

    # 加载训练好的权重
    model_path = os.path.join(args.output_dir, "pytorch_model_ner.bin")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    return model, tokenizer, args, device


def process_text(text, tokenizer, max_len=512):
    """将文本处理为模型输入格式"""
    text = list(text)
    if len(text) > max_len - 2:
        text = text[: max_len - 2]

    # 构建模型输入
    tokens = ["[CLS]"] + text + ["[SEP]"]
    input_ids = tokenizer.convert_tokens_to_ids(tokens)
    attention_mask = [1] * len(tokens)

    # 填充
    pad_len = max_len - len(input_ids)
    input_ids += [tokenizer.pad_token_id] * pad_len
    attention_mask += [0] * pad_len

    return {
        "input_ids": torch.tensor([input_ids], dtype=torch.long),
        "attention_mask": torch.tensor([attention_mask], dtype=torch.long),
    }


def predict_entities(model, tokenizer, args, device, text):
    """执行预测并提取实体"""
    processed = process_text(text, tokenizer, args.max_seq_len)
    inputs = {k: v.to(device) for k, v in processed.items()}

    with torch.no_grad():
        outputs = model(**inputs)

        # 直接处理CRF解码后的列表输出
        pred_ids = outputs.logits[0]  # 原始模型返回的是解码后的标签索引列表
        
        # 计算有效长度
        attention_mask = inputs["attention_mask"].cpu().numpy()[0]
        valid_length = sum(attention_mask) - 2  # 去掉[CLS]和[SEP]
        
        # 转换标签（注意索引偏移）
        pred_labels = [args.id2label[label_id] for label_id in pred_ids[1:valid_length+1]]

    # 提取实体
    entities = []
    current_entity = None
    for idx, label in enumerate(pred_labels):
        if label.startswith("B-"):
            if current_entity:
                entities.append(current_entity)
            current_entity = {
                "type": label[2:],
                "start": idx,
                "end": idx + 1,
                "text": text[idx],
            }
        elif label.startswith("I-"):
            if current_entity and current_entity["type"] == label[2:]:
                current_entity["end"] = idx + 1
                current_entity["text"] += text[idx]
            else:
                current_entity = None
        else:
            if current_entity:
                entities.append(current_entity)
                current_entity = None
    if current_entity:
        entities.append(current_entity)

    return [{"text": e["text"], "type": e["type"]} for e in entities]


if __name__ == "__main__":
    # 加载模型和组件
    model, tokenizer, args, device = load_model_and_tokenizer()

    # 测试句子
    test_texts = [
        "《民航客运服务会话》是1995年中国民航出版社出版的图书，作者是周石田。",
        "再有之后的《半生缘》，蒋勤勤饰演的顾曼璐完全把林心如的曼桢衬得像是涉世未深的小姑娘，毫无半点风情。",
        "裴友生，男，汉族，湖北蕲春人，1957年12月出生，大专学历。",
        "吴君如演的周吉是电影《花田喜事》，在周吉大婚之夜，其夫林嘉声逃走失踪，后来其夫新科状元高中回来，周吉急往城楼相识，但林嘉声却言夫妻情断，覆水难收。",
    ]

    # 执行预测
    for i, text in enumerate(test_texts, 1):
        entities = predict_entities(model, tokenizer, args, device, text)
        print(f"句子 {i} 预测结果：")
        for ent in entities:
            print(f"  - 实体：{ent['text']}（{ent['type']}）")
        print("\n" + "=" * 80 + "\n")
