import math
from six import iteritems
from six.moves import xrange
import data_path
import jieba
import json
import jieba.posseg as pseg
import time
import pickle
import heapq
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# BM25 parameters.
PARAM_K1 = 1.5
PARAM_B = 0.75
EPSILON = 0.25

add_punc = [
    "[",
    "]",
    ":",
    "【",
    " 】",
    "（",
    "）",
    "‘",
    "’",
    "{",
    "}",
    "⑦",
    "(",
    ")",
    "%",
    "^",
    "<",
    ">",
    "℃",
    ".",
    "-",
    "——",
    "—",
    "=",
    "&",
    "#",
    "@",
    "￥",
    "$",
]  # 定义要删除的特殊字符
stopwords = [
    line.strip()
    for line in open(data_path.stopwords_file, encoding="UTF-8").readlines()
]
stopwords = stopwords + add_punc


class BM25(object):

    def __init__(self, corpus):
        self.corpus_size = len(corpus)  # 文档集合的大小
        self.avgdl = (
            sum(map(lambda x: float(len(x)), corpus)) / self.corpus_size
        )  # 整个文档集中，文档的平均长度
        self.corpus = corpus  # 文档集
        self.f = []  # 列表的每一个元素是一个dict，dict存储着一个文档中每个词的出现次数
        self.df = {}  # 存储每个词及出现了该词的文档数量
        self.idf = {}  # 存储每个词的idf值
        self.initialize()  # 计算各个量的值

    def initialize(self):
        # 实现BM25算法的核心逻辑--计算每个文档中词的频率（f）、包含每个词的文档数量（df）以及每个词的逆文档频率（idf），并使用self.f,self.df,self.idf存储
        for doc in self.corpus:
            frequencies = {}
            # 统计当前文档中的词频
            for word in doc:
                frequencies[word] = frequencies.get(word, 0) + 1
            self.f.append(frequencies)

            # 更新文档频率（统计包含词的文档数）
            for word in frequencies.keys():
                self.df[word] = self.df.get(word, 0) + 1

        # 计算IDF值（处理未出现的词）
        N = self.corpus_size
        for word, df_val in iteritems(self.df):
            self.idf[word] = math.log((N - df_val + 0.5) / (df_val + 0.5))

    def get_score(self, document, index):
        # 实现BM25算法的核心逻辑--计算查询语句与文档之间的相关性得分
        score = 0.0
        doc_freqs = self.f[index]  # 当前文档的词频字典
        doc_length = len(self.corpus[index])  # 当前文档长度

        # 遍历查询中的每个词项
        for qi in document:
            if qi not in self.idf:
                continue  # 跳过未在训练集中出现的词

            # 获取词频和IDF
            tf = doc_freqs.get(qi, 0)
            idf = self.idf[qi]

            # 计算BM25的分数分量
            numerator = tf * (PARAM_K1 + 1)
            denominator = tf + PARAM_K1 * (
                1 - PARAM_B + PARAM_B * (doc_length / self.avgdl)
            )
            score += idf * (numerator / denominator)

        return score

    # 提示：
    # 总共有N篇文档，传来的document为查询文档，计算document与所有文档匹配
    # 后的得分score，总共有多少篇文档，scores列表就有多少项，
    # 每一项为document与这篇文档的得分，所以分清楚里面装的是文档得分，
    # 不是词语得分。

    def get_scores(self, document):
        scores = []
        for index in xrange(self.corpus_size):
            score = self.get_score(document, index)
            scores.append(score)
        return scores

    def save_model(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)


class SBERT(object):
    def __init__(self, corpus):

        self.corpus_size = len(corpus)
        self.corpus = corpus  # 文档列表（原始文本）
        self.model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        # 预编码文档向量
        self.sentence_embeddings = self.model.encode(
            corpus, convert_to_numpy=True, show_progress_bar=True, batch_size=64
        )

    def get_scores(self, query_text):
        # 编码查询
        query_embedding = self.model.encode(
            [query_text],
            show_progress_bar=False,
        )[0]
        # 对向量进行归一化
        query_embedding = query_embedding / np.linalg.norm(query_embedding)
        doc_embeddings = self.sentence_embeddings / np.linalg.norm(
            self.sentence_embeddings, axis=1, keepdims=True
        )
        # 计算余弦相似度
        scores = np.dot(doc_embeddings, query_embedding)
        return scores.tolist()

    def save_model(self, path):
        import pickle

        with open(path, "wb") as f:
            pickle.dump(self, f)


def filter_stop(words):
    """
    过滤停用词
    :param words:
    :return:
    """
    return list(filter(lambda x: x not in stopwords, words))


def dealwords(sent):
    """
    处理句子
    :param self:
    :param sent:
    :return:
    """
    """返回分词后的字符串（用空格连接）"""
    words = list(jieba.cut(sent))
    words = filter_stop(words)
    return " ".join(words)  # 改为返回字符串（而非列表）


def segment():
    """
    提取词典
    :return:
    """
    corpus = set()
    # 读取未分词文件
    with open(data_path.passages_multi_sentences, encoding="utf-8") as fin:
        read_results = [json.loads(line.strip()) for line in fin.readlines()]
    for result in read_results:
        result["document"] = [" ".join(dealwords(sent)) for sent in result["document"]]
        for item in result["document"]:
            temp = item.split(" ")
            for i in temp:
                # print(i)
                if i not in stopwords:
                    corpus.add(i)
    print("分词结束，开始写入文件...")
    # 写回分词后的文件
    with open(data_path.corpus, "w", encoding="utf-8") as fout:
        for item in corpus:
            fout.write(item + "\n")


def build_BM25Model():
    """
    存储bm25模型,用时232s
    :return:
    """
    docs = []  # 所有文档列表,词表示
    # 读取文件
    with open(data_path.passages_multi_sentences, encoding="utf-8") as fin:
        read_results = [json.loads(line.strip()) for line in fin.readlines()]

    for result in read_results:
        words_in_document = []
        for sent in result["document"]:
            for i in dealwords(sent):  # 去停用词
                words_in_document.append(i)
        docs.append(words_in_document)  # 文档集
        # print(words_in_document)
        print(len(docs))
    print("建立BM25模型...")
    print(len(docs))
    bm25Model = BM25(docs)
    bm25Model.save_model(data_path.BM25Model)  # 保存


def search():
    with open(data_path.BM25Model, "rb") as f:
        bm25 = pickle.load(f)
    query = "日莲给他的弟子写了什么？"
    # print(dealwords(query))

    scores = bm25.get_scores(dealwords(query))
    for i in heapq.nlargest(3, scores):
        idx = scores.index(i)
        print(idx)


def train_test(model_type="bm25"):
    data_path.logging.info("****************************************************")
    # 加载模型
    if model_type == "bm25":
        with open(data_path.BM25Model, "rb") as f:
            model = pickle.load(f)
    elif model_type == "sbert":
        with open(data_path.SBERTModel, "rb") as f:
            model = pickle.load(f)

    # 读取训练文件
    with open(data_path.dataset, "r", encoding="utf-8") as fin:
        items = [json.loads(line.strip()) for line in fin.readlines()]
        print(f"成功加载 {len(items)} 条训练数据")  # 添加数据量检查
    pid_label = []  # 初始化标签列表
    pid_pre = []  # 初始化预测结果列表
    i = 0
    start1 = time.time()
    time1 = time.time()
    # 处理查询
    for item in items:
        if model_type == "bm25":
            query = dealwords(item["question"])
            scores = model.get_scores(query)
        else:
            scores = model.get_scores(item["question"])  # 原始问题
        tmp = heapq.nlargest(3, scores)  # 取前3的分数
        # 获取最高分对应索引（假设取Top-1）
        top_idx = scores.index(tmp[0])
        idx = [top_idx]  # 将索引包装成列表以匹配之前的逻辑

        pid_pre.append(idx)  # 存储预测结果
        pid_label.append(item["pid"])  # 补充：添加真实标签到pid_label

        i += 1
        if i % 100 == 0:
            data_path.logging.info(f"查询 {i} 完成, 用时 {time.time() - time1:.2f}s")
            print(f"查询 {i} 完成, 用时 {time.time() - time1:.2f}s")
            time1 = time.time()
    end1 = time.time()
    data_path.logging.info(f"查询 {i} 总计用时 {end1 - start1:.2f}s")
    eval(pid_label, pid_pre)


def eval(label, pre):
    # print(label, "/", pre)
    rr = 0  # 检索回来的相关文档数
    rr_rn = len(label)  # 检索回来的文档总数
    for i in range(len(label)):
        if label[i] in pre[i]:
            rr += 1
        else:
            print(label[i], ":", pre[i])
    p = float(rr) / rr_rn

    print(
        "总计:{}, 检索回来的相关文档数:{}, 检索回来的文档总数:{}, Precision:{}".format(
            len(label), rr, rr_rn, p
        )
    )
    data_path.logging.debug(
        "总计:{}, 检索回来的相关文档数:{}, 检索回来的文档总数:{}, Precision:{}".format(
            len(label), rr, rr_rn, p
        )
    )


def get_test():
    data_path.logging.info("****************************************************")
    with open(data_path.BM25Model, "rb") as f:
        bm25 = pickle.load(f)

    # 读取文档集
    pid_doc = {}
    with open(data_path.passages_multi_sentences, encoding="utf-8") as fin:
        read_results = [json.loads(line.strip()) for line in fin.readlines()]
    for res in read_results:
        pid_doc[res["pid"]] = res["document"]

    # 读取训练文件
    with open(data_path.new_test, "r", encoding="utf-8") as fin:
        items = [json.loads(line.strip()) for line in fin.readlines()]
    pid_pre = []
    i = 0
    start1 = time.time()
    time1 = time.time()
    # 查询相关文档，并写入 pid 和 document
    with open(data_path.new_test, "w", encoding="utf-8") as fout:
        for item in items:
            scores = bm25.get_scores(dealwords(item["question"]))
            idx = scores.index(heapq.nlargest(1, scores)[0])
            item["pid"] = idx
            item["document"] = pid_doc[idx]
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            i += 1
            if i % 100 == 0:
                data_path.logging.info(
                    "查询 {} 完成, 用时 {}s".format(i, time.time() - time1)
                )
                print("查询 {} 完成, 用时 {}s".format(i, time.time() - time1))
                time1 = time.time()
    end1 = time.time()
    data_path.logging.info("查询 {}, 用时 {}s".format(i, end1 - start1))
    # 写入文件


def build_SBERTModel():
    doc_texts = []
    with open(data_path.passages_multi_sentences, encoding="utf-8") as fin:
        results = [json.loads(line) for line in fin]
    for res in results:
        # doc_text = " ".join(res["document"])  # 合并句子为文档文本
        # doc_texts.append(doc_text)
        doc_texts.extend(res["document"])  # 每个句子单独编码
    sbert_model = SBERT(doc_texts)
    sbert_model.save_model(data_path.SBERTModel)


if __name__ == "__main__":
    start = time.time()
    # segment()
    # build_BM25Model()
    # train_test()
    build_SBERTModel()
    train_test(model_type="sbert")

    search()
    # get_test()
    end = time.time()
    print("查询用时： ", end - start)
