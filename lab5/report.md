# 关系抽取实验报告

<center> <div style='height:2mm;'> </div> <div style="font-family:华文楷体;font-size:14pt;"> lkyu </div> </center>

## 基于卷积神经网络的关系抽取

### 补充代码

```python
def forward(self, data):
    token = data[:, 0, :].view(-1, self.max_len)
    pos1 = data[:, 1, :].view(-1, self.max_len)
    pos2 = data[:, 2, :].view(-1, self.max_len)
    mask = data[:, 3, :].view(-1, self.max_len)

    # 根据原论文补充
    emb = self.encoder_layer(token, pos1, pos2)  # 拼接词嵌入和位置嵌入
    emb = self.dropout(emb)  # dropout
    conv = self.conv_layer(emb, mask)  # 卷积层处理
    pool = self.single_maxpool_layer(conv)  # 最大池化层
    sentence_feature = self.linear(pool)  # 线性变换
    sentence_feature = self.tanh(sentence_feature)  # 非线性激活

    sentence_feature = self.dropout(sentence_feature)
    logits = self.dense(sentence_feature)
    return logits
```

### 训练模型并预测

<img src="./assets/1743994496853_d.png" alt="1743994496853_d" style="zoom: 67%;" />

在测试集上的 F1 值为 0.7833，大于原论文 82.7%\*0.9 = 0.7443，符合实验要求。

### 消融实验

尝试去除 PF(Position features)重复实验，修改如下：

```python
class CNN(nn.Module):
    def __init__(self, word_vec, class_num, config):
        # 删除pos_dim和pos_dis相关参数
        self.dim = self.word_dim  # 仅保留词嵌入维度

        # 删除pos1_embedding和pos2_embedding的定义

        # 调整卷积层kernel的输入维度为word_dim
        self.conv = nn.Conv2d(
            in_channels=1,
            out_channels=self.filter_num,
            kernel_size=(self.window, self.word_dim),
        )

    def encoder_layer(self, token):
        word_emb = self.word_embedding(token)
        return word_emb  # 仅返回词嵌入

    def forward(self, data):
        token = data[:, 0, :].view(-1, self.max_len)
        mask = data[:, 3, :].view(-1, self.max_len)
        emb = self.encoder_layer(token)  # 仅传入token
```

运行 `run.py` 加载新的模型进行训练和预测：

<img src="./assets/image-20250407155414558.png" alt="image-20250407155414558" style="zoom: 60%;" />

消融实验的结果：F1 值为 0.6559，显著低于拥有位置特征表示的模型。

## 远程监督关系抽取

提交要求：在实验报告中给出前两种设置的 **<span style="color:#FF0000; background:#FFFF00;"> AUC(Area under curve)</span>** 以及 **F1**。

值得注意的是，**AUC(Area under curve) 并非 ACC(Accuracy)**，实验指导书中可能出现了错误。

### 安装环境并下载数据集（略）

```shell
# test.sh
python example/train_bag_cnn.py \
    --metric auc \
    --dataset nyt10m \
    --batch_size 160 \
    --lr 0.1 \
    --weight_decay 1e-5 \
    --max_epoch 100 \
    --max_length 128 \
    --seed 42 \
    --encoder cnn \ # 修改项
    --aggr att # 修改项
```

### CNN+ATT

<img src="./assets/image-20250408160722726.png" alt="image-20250408160722726" style="zoom:67%;" />

BEST AUC = 0.6940

BEST F1 = 0.6530

出现在第 77 个 epoch。

### CNN+AVG

<img src="./assets/image-20250408145925857.png" alt="image-20250408145925857" style="zoom: 67%;" />

BEST AUC = 0.7086

BEST F1 = 0.6664

出现在第 97 个 epoch。

### （选）PCNN+ATT

<img src="./assets/image-20250412101939326.png" alt="image-20250412101939326" style="zoom:67%;" />

BEST AUC = 0.6976

BEST F1 = 0.6608

出现在第 78 个 epoch。

### （选）PCNN+AVG

<img src="./assets/image-20250412161549587.png" alt="image-20250412161549587" style="zoom:67%;" />

BEST AUC = 0.7184

BEST F1 = 0.6735

出现在第 98 个 epoch。

## 预训练模型关系抽取

提交要求：原模型和修改后模型的 accuracy

值得注意的是，实验所提供代码中对训练数据路径做了更改，需要修正以正常加载路径。

### 原模型训练情况

模型默认训练三个 epoch，在第三个 epoch 结束时，有：

```text
Losses at Epoch 3: 0.4941904
Train accuracy at Epoch 3: 0.8456250
Test f1 at Epoch 3: 0.7673956
```

<img src="./assets/image-20250411220841436.png" alt="image-20250411220841436" style="zoom:67%;" />

符合复现要求：accuracy = 0.84 > 0.74

### 修改模型

模型默认使用了论文中的 `ENTITY MARKERS+ENTITY START`，修改成 `ENTITY MARKERS+[CLS]` 并重复实验。

#### 修改点

- 在 `forward` 方法中，替换原有的实体起始位置特征提取代码，改为获取 `[CLS]` 标记的隐藏状态

  ```python
  ### two heads: LM and blanks ###
  # 使用[CLS]标记
  v1v2 = sequence_output[:, 0, :]  # 直接获取每个样本的[CLS]向量
  ```

- 在 `AlbertModel` 类的 `__init__` 方法中，修改分类层的输入维度，使其与 `[CLS]` 向量的维度匹配

  ```python
  elif self.task == 'classification':
      self.n_classes_ = n_classes_
      if self.model_size == 'albert-base-v2':
          self.classification_layer = nn.Linear(768, n_classes_)  # hidden_size=768
      elif self.model_size == 'albert-large-v2':
          self.classification_layer = nn.Linear(1024, n_classes_)  # hidden_size=1024
  ```

#### 实验结果

模型默认训练三个 epoch，在第三个 epoch 结束时，有：

```text
Losses at Epoch 3: 0.6049522
Train accuracy at Epoch 3: 0.8115000
Test f1 at Epoch 3: 0.7573964
```

<img src="./assets/image-20250411223849245.png" alt="image-20250411223849245" style="zoom:67%;" />

accuracy = 0.81
