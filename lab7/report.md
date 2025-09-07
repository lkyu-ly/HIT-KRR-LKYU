# 基于知识图谱的应用实验（上）——基于 BM25 算法和向量检索的知识检索实验报告

<center> <div style='height:2mm;'> </div> <div style="font-family:华文楷体;font-size:14pt;"> lkyu </div> </center>

## 任务一：实现 BM25 模型

### 补充代码

```python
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

    def get_scores(self, document):
        scores = []
        for index in xrange(self.corpus_size):
            score = self.get_score(document, index)
            scores.append(score)
        return scores

    def save_model(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)
```



## 任务二：运行 BM25 算法

![image-20250427170530291](./assets/image-20250427170530291.png)

用时约 132s，准确率 89%，证明检索效果良好。

## 任务三：基于 SBERT 实现稠密向量检索

补全代码较长，详见 BM25.py

![image-20250427170929948](./assets/image-20250427170929948.png)

用时约 878s，准确率 68%，略逊于 BM25 算法。

## 任务四：算法比较

BM25 基于词频统计，无需复杂计算，适合实时检索和大规模数据集，在实验中也观察到其检索速度明显快于 SBERT。且对精确词汇重叠的查询效果极佳，适合短文本、问答对或术语明确的场景。由于其直接基于文档集统计信息，不依赖外部数据或模型微调，部署简单。

BM25 的局限是其简单结构导致无法处理同义词、近义词或语义关联但词汇不同的情况，且忽略词序和上下文信息。

SBERT 基于多语言预训练模型，通过向量空间捕捉语义相似性，解决词汇不匹配问题，可识别复杂语义关系，支持跨语言检索。但是编码和相似度计算耗时，对硬件要求较高；若目标领域与预训练数据差异大，需额外微调。
