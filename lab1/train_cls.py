# 在导入 transformers/datasets 前设置离线模式
import os


# os.environ["TRANSFORMERS_OFFLINE"] = "1"  # 禁用 transformers 联网
# os.environ["HF_DATASETS_OFFLINE"] = "1"  # 禁用 datasets 联网
# os.environ["HF_EVALUATE_OFFLINE"] = "1"  # 新增评估离线模式

from BERT import DistilBertForSequenceClassification
from transformers import AutoTokenizer, Trainer, TrainingArguments
from datasets import load_dataset
import numpy as np
import evaluate
from datasets import DownloadMode
import torch

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")



id2label = {0: "NEGATIVE", 1: "POSITIVE"}
label2id = {"NEGATIVE": 0, "POSITIVE": 1}

tokenizer = AutoTokenizer.from_pretrained("./cache/distilbert")
model = DistilBertForSequenceClassification.from_pretrained(
    "./cache/distilbert", num_labels=2, id2label=id2label, label2id=label2id
).to(device)


dataset = load_dataset(
    "stanfordnlp/sst2",
    cache_dir="./cache",
    download_mode=DownloadMode.REUSE_DATASET_IF_EXISTS,
)
accuracy = evaluate.load("accuracy", cache_dir="./cache")


def tokenize_function(examples):
    return tokenizer(examples["sentence"], padding="max_length", truncation=True)


tokenized_datasets = dataset.map(tokenize_function, batched=True)


def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    res = accuracy.compute(predictions=predictions, references=labels)
    print(res)
    return res


training_args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=48,
    per_device_eval_batch_size=32,
    num_train_epochs=1,
    weight_decay=0.02,
    save_total_limit=2,
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    logging_dir="./logs",
    logging_steps=100,
    report_to="none",
    dataloader_pin_memory=True,
    dataloader_num_workers=6,
    fp16=torch.cuda.is_available(),
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

trainer.train()
trainer.evaluate()
