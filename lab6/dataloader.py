import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import zipfile


class KGDataset(Dataset):
    """
    知识图谱数据集加载器
    """

    def __init__(self, data_path, negative_sample_size=1, data_dir=None):
        """
        初始化数据集

        Args:
            data_path: 数据文件路径
            negative_sample_size: 每个正样本对应的负样本数量
            data_dir: 数据目录路径，用于加载实体和关系映射
        """
        self.triples = []
        self.negative_sample_size = negative_sample_size

        # 如果数据目录提供，则加载实体和关系映射
        self.entity_to_id = {}
        self.relation_to_id = {}

        if data_dir:
            # 加载实体ID映射
            entity_path = os.path.join(data_dir, "entity2id.txt")
            with open(entity_path, "r") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) == 2:
                        entity_name, entity_id = parts
                        self.entity_to_id[entity_name] = int(entity_id)

            # 加载关系ID映射
            relation_path = os.path.join(data_dir, "relation2id.txt")
            with open(relation_path, "r") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) == 2:
                        relation_name, relation_id = parts
                        self.relation_to_id[relation_name] = int(relation_id)

        # 读取三元组数据
        with open(data_path, "r") as f:
            # 检查第一行是否可能是数量指示
            first_line = f.readline().strip()
            if len(first_line.split()) == 1 and first_line.isdigit():
                # 第一行是计数，忽略它
                pass
            else:
                # 第一行是三元组，处理它
                self._process_triple_line(first_line)

            # 处理其余行
            for line in f:
                self._process_triple_line(line)

        if len(self.triples) > 0:
            self.triples = np.array(self.triples)
        else:
            print(f"Warning: No valid triples loaded from {data_path}")
            self.triples = np.array([[0, 0, 0]])  # 添加一个虚拟三元组防止空数据集

    def _process_triple_line(self, line):
        """处理一行三元组数据"""
        parts = line.strip().split()
        if len(parts) >= 3:
            h, r, t = parts[0], parts[1], parts[2]

            # 如果是数字ID，直接使用；否则，查找映射
            try:
                h_id = int(h)
            except ValueError:
                h_id = self.entity_to_id.get(h, -1)
                if h_id == -1:
                    return

            try:
                r_id = int(r)
            except ValueError:
                r_id = self.relation_to_id.get(r, -1)
                if r_id == -1:
                    return

            try:
                t_id = int(t)
            except ValueError:
                t_id = self.entity_to_id.get(t, -1)
                if t_id == -1:
                    return

            self.triples.append((h_id, r_id, t_id))

    def __len__(self):
        return len(self.triples)

    def __getitem__(self, idx):
        pos_triple = self.triples[idx]
        head, relation, tail = pos_triple

        # 返回正样本三元组
        return (
            torch.LongTensor([head]),
            torch.LongTensor([relation]),
            torch.LongTensor([tail]),
        )


def load_entity_relation_data(data_dir):
    """
    加载实体和关系ID映射文件

    Args:
        data_dir: a data_dir: 数据目录路径

    Returns:
        entity_count: 实体数量
        relation_count: 关系数量
    """
    # 加载实体ID映射
    entity_path = os.path.join(data_dir, "entity2id.txt")
    entity_count = 0
    entity_to_id = {}

    with open(entity_path, "r") as f:
        # 检查第一行是否包含制表符，如果包含说明是实体列表而不是计数
        first_line = f.readline().strip()
        if "\t" in first_line:
            # 文件格式是：实体名\t实体ID
            parts = first_line.split("\t")
            if len(parts) == 2:
                entity_to_id[parts[0]] = int(parts[1])
            entity_count = 1  # 已经读了一行

            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    entity_to_id[parts[0]] = int(parts[1])
                entity_count += 1
        else:
            try:
                # 尝试将第一行解析为整数（总实体数）
                entity_count = int(first_line)
            except ValueError:
                # 如果解析失败，假设这是一个实体，从头计数
                f.seek(0)
                entity_count = sum(1 for _ in f)

    # 如果我们已经读取了映射表但没有得到确切的实体数量，使用最大ID+1
    if entity_to_id and entity_count < max(entity_to_id.values()) + 1:
        entity_count = max(entity_to_id.values()) + 1

    # 加载关系ID映射
    relation_path = os.path.join(data_dir, "relation2id.txt")
    relation_count = 0
    relation_to_id = {}

    with open(relation_path, "r") as f:
        # 检查第一行是否包含制表符
        first_line = f.readline().strip()
        if "\t" in first_line:
            # 文件格式是：关系名\t关系ID
            parts = first_line.split("\t")
            if len(parts) == 2:
                relation_to_id[parts[0]] = int(parts[1])
            relation_count = 1  # 已经读了一行

            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    relation_to_id[parts[0]] = int(parts[1])
                relation_count += 1
        else:
            try:
                # 尝试将第一行解析为整数（总关系数）
                relation_count = int(first_line)
            except ValueError:
                # 如果解析失败，假设这是一个关系，从头计数
                f.seek(0)
                relation_count = sum(1 for _ in f)

    # 如果我们已经读取了映射表但没有得到确切的关系数量，使用最大ID+1
    if relation_to_id and relation_count < max(relation_to_id.values()) + 1:
        relation_count = max(relation_to_id.values()) + 1

    return entity_count, relation_count


def get_train_dataloader(data_dir, batch_size, neg_sample_size=1, shuffle=True):
    """
    获取训练数据加载器
    """
    train_path = os.path.join(data_dir, "train.txt")
    train_zip_path = os.path.join(data_dir, "train.zip")

    print(f"Looking for training data at: {train_path}")

    # 如果train.txt不存在，但存在train.zip，解压它
    if not os.path.exists(train_path):
        if os.path.exists(train_zip_path):
            print(f"Found train.zip at: {train_zip_path}, extracting...")
            try:
                with zipfile.ZipFile(train_zip_path, "r") as zip_ref:
                    # 列出zip文件中的内容
                    file_list = zip_ref.namelist()
                    print(f"Files in zip: {file_list}")

                    # 解压所有文件
                    zip_ref.extractall(data_dir)
                    print(f"Extracted files to: {data_dir}")

                    # 检查train.txt是否现在存在
                    if not os.path.exists(train_path):
                        # 如果zip内的文件有不同的名字，尝试找到并重命名
                        for file in file_list:
                            if "train" in file.lower() and file.endswith(".txt"):
                                extracted_path = os.path.join(data_dir, file)
                                if os.path.exists(extracted_path):
                                    print(f"Renaming {extracted_path} to {train_path}")
                                    os.rename(extracted_path, train_path)
                                    break
            except Exception as e:
                print(f"Error extracting train.zip: {e}")
        else:
            print(f"Error: Neither train.txt nor train.zip found in {data_dir}")

    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"Could not find or create training data file at {train_path}"
        )

    print(f"Creating dataset from: {train_path}")
    train_dataset = KGDataset(train_path, neg_sample_size, data_dir=data_dir)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)

    return train_dataloader


def get_valid_dataloader(data_dir, batch_size):
    """
    获取验证数据加载器

    Args:
        data_dir: 数据目录路径
        batch_size: 批次大小

    Returns:
        dataloader: 验证数据加载器
    """
    valid_path = os.path.join(data_dir, "valid.txt")
    valid_dataset = KGDataset(valid_path, data_dir=data_dir)
    valid_dataloader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)

    return valid_dataloader


def get_test_dataloader(data_dir, batch_size):
    """
    获取测试数据加载器 - 确保加载完整测试集
    """
    test_path = os.path.join(data_dir, "test.txt")

    # 检查文件是否存在并打印信息
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Test file not found: {test_path}")

    # 先检查文件内容
    with open(test_path, "r") as f:
        lines = f.readlines()
        print(f"Test file contains {len(lines)} lines")

        # 检查是否需要跳过第一行
        first_line = lines[0].strip()
        skip_first = False
        if len(first_line.split()) == 1 and first_line.isdigit():
            skip_first = True
            print(f"First line contains count: {first_line}")
            lines = lines[1:]

        print(f"Total test triples: {len(lines)}")

        # 读取前几行作为示例
        for i in range(min(5, len(lines))):
            print(f"Sample triple {i}: {lines[i].strip()}")

    # 创建测试数据集
    test_dataset = KGDataset(test_path, data_dir=data_dir)
    print(f"Test dataset size: {len(test_dataset)}")

    # 创建数据加载器 - 使用较小的batch_size确保所有样本都被评估
    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    return test_dataloader


def load_n_to_n_data(data_dir):
    """
    加载n-to-n关系数据

    Args:
        data_dir: 数据目录路径

    Returns:
        n_to_n_relations: n-to-n关系ID列表
    """
    n_to_n_path = os.path.join(data_dir, "n-n.txt")
    n_to_n_relations = set()  # 使用集合避免重复

    # 加载关系ID映射
    relation_to_id = {}
    relation_path = os.path.join(data_dir, "relation2id.txt")

    try:
        with open(relation_path, "r") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    relation_name, relation_id = parts
                    relation_to_id[relation_name] = int(relation_id)
    except FileNotFoundError:
        print(f"Warning: {relation_path} not found.")

    try:
        with open(n_to_n_path, "r") as f:
            for line in f:
                # 尝试解析不同格式的行
                values = line.strip().split()
                if len(values) == 1:
                    # 行中只有一个值，可能是关系ID或关系名称
                    try:
                        rel_id = int(values[0])
                        n_to_n_relations.add(rel_id)
                    except ValueError:
                        # 不是数字，可能是关系名称
                        if values[0] in relation_to_id:
                            n_to_n_relations.add(relation_to_id[values[0]])
                elif len(values) >= 2:
                    # 多个值，可能是 (head, relation, tail) 三元组
                    # 关系通常在第二个位置
                    rel = values[1]
                    try:
                        rel_id = int(rel)
                        n_to_n_relations.add(rel_id)
                    except ValueError:
                        # 不是数字，可能是关系名称
                        if rel in relation_to_id:
                            n_to_n_relations.add(relation_to_id[rel])
    except FileNotFoundError:
        # 如果文件不存在，返回空列表
        print(
            f"Warning: {n_to_n_path} not found. No n-to-n relations will be evaluated."
        )

    return list(n_to_n_relations)


def collect_all_triples(data_dir):
    """
    收集所有正确的三元组(用于filtered评估)

    Args:
        data_dir: 数据目录

    Returns:
        all_triples: 所有三元组集合
    """
    all_triples = set()

    # 加载实体和关系映射
    entity_to_id = {}
    relation_to_id = {}

    # 加载实体ID映射
    entity_path = os.path.join(data_dir, "entity2id.txt")
    try:
        with open(entity_path, "r") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    entity_name, entity_id = parts
                    entity_to_id[entity_name] = int(entity_id)
    except FileNotFoundError:
        print(f"Warning: {entity_path} not found.")

    # 加载关系ID映射
    relation_path = os.path.join(data_dir, "relation2id.txt")
    try:
        with open(relation_path, "r") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    relation_name, relation_id = parts
                    relation_to_id[relation_name] = int(relation_id)
    except FileNotFoundError:
        print(f"Warning: {relation_path} not found.")

    # 定义处理三元组行的函数
    def process_triple_line(line):
        parts = line.strip().split()
        if len(parts) >= 3:
            h, r, t = parts[0], parts[1], parts[2]

            # 如果是数字ID，直接使用；否则，查找映射
            try:
                h_id = int(h)
            except ValueError:
                h_id = entity_to_id.get(h, -1)
                if h_id == -1:
                    return None

            try:
                r_id = int(r)
            except ValueError:
                r_id = relation_to_id.get(r, -1)
                if r_id == -1:
                    return None

            try:
                t_id = int(t)
            except ValueError:
                t_id = entity_to_id.get(t, -1)
                if t_id == -1:
                    return None

            return (h_id, r_id, t_id)
        return None

    # 训练集
    train_path = os.path.join(data_dir, "train.txt")
    if not os.path.exists(train_path) and os.path.exists(train_path + ".zip"):
        with zipfile.ZipFile(train_path + ".zip", "r") as zip_ref:
            zip_ref.extractall(data_dir)

    try:
        with open(train_path, "r") as f:
            for line in f:
                triple = process_triple_line(line)
                if triple:
                    all_triples.add(triple)
    except FileNotFoundError:
        print(f"Warning: {train_path} not found.")

    # 验证集
    valid_path = os.path.join(data_dir, "valid.txt")
    try:
        with open(valid_path, "r") as f:
            for line in f:
                triple = process_triple_line(line)
                if triple:
                    all_triples.add(triple)
    except FileNotFoundError:
        print(f"Warning: {valid_path} not found.")

    # 测试集
    test_path = os.path.join(data_dir, "test.txt")
    try:
        with open(test_path, "r") as f:
            for line in f:
                triple = process_triple_line(line)
                if triple:
                    all_triples.add(triple)
    except FileNotFoundError:
        print(f"Warning: {test_path} not found.")

    return all_triples
