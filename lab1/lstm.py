import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from collections import Counter


# 数据预处理部分
def build_vocab(text_path, vocab_size=30000):
    with open(text_path, "r", encoding="utf-8") as f:
        text = f.read()
    words = text.split()
    word_counts = Counter(words)
    sorted_words = sorted(word_counts.items(), key=lambda x: (-x[1], x[0]))
    vocab = {
        word: idx + 1 for idx, (word, _) in enumerate(sorted_words[: vocab_size - 1])
    }
    vocab["<unk>"] = 0
    return vocab


def text_to_indices(text_path, vocab):
    with open(text_path, "r", encoding="utf-8") as f:
        text = f.read()
    words = text.split()
    return [vocab.get(word, 0) for word in words]


# 数据集类
class TextDataset(Dataset):
    def __init__(self, data, seq_length):
        self.data = data
        self.seq_length = seq_length

    def __len__(self):
        return len(self.data) - self.seq_length

    def __getitem__(self, idx):
        input_seq = self.data[idx : idx + self.seq_length]
        target_seq = self.data[idx + 1 : idx + self.seq_length + 1]
        return torch.LongTensor(input_seq), torch.LongTensor(target_seq)


# LSTM模型
class LSTMModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers=1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        embed = self.embed(x)
        lstm_out, hidden = self.lstm(embed, hidden)
        output = self.linear(lstm_out)
        return output, hidden


# 训练配置
vocab_size = 30000
embed_dim = 64
hidden_dim = 64
num_layers = 1
batch_size = 256
seq_length = 31
learning_rate = 0.005
num_epochs = 20
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 构建词汇表和数据集
vocab = build_vocab("./data/text.txt")
data = text_to_indices("./data/text.txt", vocab)
dataset = TextDataset(data, seq_length)
dataloader = DataLoader(
    dataset, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=6
)

# 初始化模型
model = LSTMModel(vocab_size, embed_dim, hidden_dim, num_layers).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# 训练循环
from tqdm import tqdm

best_loss = float("inf")  # Initialize best_loss to a very high value

for epoch in range(num_epochs):
    model.train()
    total_loss = 0

    # 使用 tqdm 包装 dataloader 以显示进度条
    progress_bar = tqdm(
        enumerate(dataloader),
        total=len(dataloader),
        desc=f"Epoch {epoch+1}/{num_epochs}",
    )
    for batch_idx, (inputs, targets) in progress_bar:
        inputs = inputs.to(device)
        targets = targets.to(device)

        # 前向传播
        outputs, _ = model(inputs)
        loss = criterion(outputs.view(-1, vocab_size), targets.view(-1))

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)  # 梯度裁剪
        optimizer.step()

        total_loss += loss.item()

        # 更新进度条描述，显示当前损失
        progress_bar.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(dataloader)
    print(f"Epoch [{epoch+1}/{num_epochs}], Average Loss: {avg_loss:.4f}")

    # 保存最佳模型
    if avg_loss < best_loss:
        best_loss = avg_loss
        model_name = f"lstm_{best_loss:.2f}.model"
        torch.save(model.state_dict(), model_name)
        print(f"Best model saved with loss {best_loss:.4f} as {model_name}")

print("Training completed.")
