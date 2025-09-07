import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns


# 自定义 MNIST 数据集加载类
class MNISTDataset(Dataset):
    def __init__(self, images_path, labels_path, mean=None, std=None):
        # 先加载原始数据
        raw_images = self.load_raw_images(images_path)
        raw_images = raw_images.astype(np.float32) / 255.0

        # 计算或应用归一化参数
        if mean is None or std is None:
            self.mean = np.mean(raw_images)
            self.std = np.std(raw_images)
        else:
            self.mean = mean
            self.std = std

        self.images = (raw_images - self.mean) / self.std
        self.labels = self.load_labels(labels_path)
        self.class_indices = {i: [] for i in range(10)}
        for idx, label in enumerate(self.labels):
            self.class_indices[label].append(idx)

    def load_raw_images(self, path):
        with open(path, "rb") as f:
            f.read(16)  # 跳过头部
            data = np.fromfile(f, dtype=np.uint8)
            return data.reshape(-1, 28 * 28)  # 暂时保持二维便于计算统计量

    def load_labels(self, path):
        with open(path, "rb") as f:
            f.read(8)  # 跳过头部
            return np.fromfile(f, dtype=np.uint8)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.images[idx].reshape(1, 28, 28)  # 转换为CHW格式
        return torch.tensor(image, dtype=torch.float32), torch.tensor(
            self.labels[idx], dtype=torch.long
        )


# 修改后的可视化函数（显示归一化后的实际处理数据）
def visualize_normalized_samples(dataset, num_samples=5):
    samples = []
    for cls in range(10):
        indices = np.random.choice(
            dataset.class_indices[cls], num_samples, replace=False
        )
        for idx in indices:
            img, label = dataset[idx]
            img = img.squeeze().numpy()
            samples.append((img, label.item()))

    plt.figure(figsize=(10, 10))
    for i in range(10 * num_samples):
        plt.subplot(10, num_samples, i + 1)
        plt.imshow(samples[i][0], cmap="gray", vmin=-1, vmax=3)  # 显示归一化后的实际值
        plt.title(f"Label: {samples[i][1]}")
        plt.axis("off")
    plt.tight_layout()
    plt.show()


# 模型A定义
class ModelA(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


# 模型B定义
class ModelB(nn.Module):
    def __init__(self):
        super().__init__()  
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(256, 10))

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


# 训练函数
def train_model(
    model,
    train_loader,
    test_loader,
    optimizer,
    criterion,
    writer,
    model_name,
    num_epochs=5,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    step = 0

    for epoch in range(num_epochs):
        model.train()
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            pred = output.argmax(dim=1)
            correct = pred.eq(target).sum().item()
            accuracy = correct / data.size(0)

            writer.add_scalar(f"{model_name}/train_loss", loss.item(), step)
            writer.add_scalar(f"{model_name}/train_accuracy", accuracy, step)
            step += 1

        # 验证过程
        model.eval()
        test_loss = 0
        correct = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                test_loss += criterion(output, target).item()
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()

        test_loss /= len(test_loader)
        accuracy = correct / len(test_loader.dataset)
        writer.add_scalar(f"{model_name}/test_loss", test_loss, epoch)
        writer.add_scalar(f"{model_name}/test_accuracy", accuracy, epoch)
        print(f"Epoch {epoch+1}: Test Loss: {test_loss:.4f}, Accuracy: {accuracy:.4f}")


# 评估函数
def evaluate_model(model, test_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    all_preds = []
    all_targets = []
    errors = []

    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(test_loader):
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)

            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(target.cpu().numpy())

            # 收集错误样本
            mask = (pred != target).cpu().numpy()
            for i in np.where(mask)[0]:
                errors.append(
                    (
                        batch_idx * test_loader.batch_size + i,
                        pred[i].item(),
                        target[i].item(),
                    )
                )

    # 混淆矩阵
    cm = confusion_matrix(all_targets, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.show()

    # 分类报告
    print(classification_report(all_targets, all_preds, digits=4))

    # 错误样本展示
    error_samples = np.random.choice(len(errors), 5, replace=False)
    plt.figure(figsize=(15, 3))
    for j, idx in enumerate(error_samples):
        error_idx, pred, true = errors[idx]
        img, label = test_dataset[error_idx]
        img = img.squeeze().cpu().numpy()
        img = img * 0.3081 + 0.1307  # 反归一化
        plt.subplot(1, 5, j + 1)
        plt.imshow(img, cmap="gray")
        plt.title(f"Pred: {pred}, True: {true}")
        plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # 数据加载
    train_dataset = MNISTDataset(
        "./mnist/train-images.idx3-ubyte", "./mnist/train-labels.idx1-ubyte"
    )
    global_mean = train_dataset.mean
    global_std = train_dataset.std
    print(f"计算完成，全局均值: {global_mean:.4f}, 全局方差: {global_std:.4f}")
    # 重新创建数据集应用全局统计量
    print("\n应用全局归一化参数...")
    train_dataset = MNISTDataset(
        "./mnist/train-images.idx3-ubyte",
        "./mnist/train-labels.idx1-ubyte",
        mean=global_mean,
        std=global_std,
    )
    test_dataset = MNISTDataset(
        "./mnist/t10k-images.idx3-ubyte",
        "./mnist/t10k-labels.idx1-ubyte",
        mean=global_mean,
        std=global_std,
    )

    # 展示处理后的样本
    print("\n展示归一化后的样本：")
    visualize_normalized_samples(train_dataset)

    # 数据加载器
    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 训练配置
    writer = SummaryWriter()
    criterion = nn.CrossEntropyLoss()

    # 训练模型A
    model_a = ModelA()
    optimizer_a = optim.Adam(model_a.parameters())
    train_model(
        model_a, train_loader, test_loader, optimizer_a, criterion, writer, "ModelA"
    )

    # 训练模型B
    model_b = ModelB()
    optimizer_b = optim.Adam(model_b.parameters())
    train_model(
        model_b, train_loader, test_loader, optimizer_b, criterion, writer, "ModelB"
    )

    writer.close()

    # 评估模型
    print("\nEvaluating Model A:")
    evaluate_model(model_a, test_loader)

    print("\nEvaluating Model B:")
    evaluate_model(model_b, test_loader)
