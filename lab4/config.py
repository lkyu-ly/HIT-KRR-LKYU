import os
import torch
import json

from transformers import BertTokenizer


class CommonConfig:
    bert_dir = "./model/chinese-bert-wwm-ext/"
    output_dir = "./checkpoint/"
    data_dir = "./duie_data/"


class NerConfig:
    def __init__(self, data_name):
        cf = CommonConfig()
        self.bert_dir = cf.bert_dir
        self.output_dir = os.path.join(cf.output_dir, data_name)
        # 创建多级目录（包含父目录）
        os.makedirs(self.output_dir, exist_ok=True)  # 使用makedirs替代mkdir
        
        self.data_dir = cf.data_dir
        self.data_path = os.path.join(self.data_dir, "ner_data")  # 简化路径拼接
        
        # 确保数据目录存在
        os.makedirs(self.data_path, exist_ok=True)
        
        # 加载标签文件
        labels_path = os.path.join(self.data_path, "labels.txt")
        with open(labels_path, "r", encoding="utf-8") as fp:
            self.labels = fp.read().strip().split("\n")
        self.bio_labels = ["O"]
        for label in self.labels:
            self.bio_labels.append("B-{}".format(label))
            self.bio_labels.append("I-{}".format(label))
        # print(self.bio_labels)
        self.num_labels = len(self.bio_labels)
        self.label2id = {label: i for i, label in enumerate(self.bio_labels)}
        # print(self.label2id)
        self.id2label = {i: label for i, label in enumerate(self.bio_labels)}

        self.max_seq_len = 512
        self.epochs = 3
        self.train_batch_size = 32
        self.dev_batch_size = 24
        self.bert_learning_rate = 3e-5
        self.crf_learning_rate = 3e-3
        self.adam_epsilon = 1e-8
        self.weight_decay = 0.01
        self.warmup_proportion = 0.01
        self.save_step = 500
        self.gradient_accumulation_steps = 2  # 新增梯度累积配置
