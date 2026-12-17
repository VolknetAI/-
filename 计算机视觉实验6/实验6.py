import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import Subset
import numpy as np
import matplotlib.pyplot as plt

# 1. 基础配置
batch_size = 16
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# 2. 数据准备: Fashion-MNIST -> 3x299x299, 仅取 1/n
transform = transforms.Compose([
    transforms.Resize(299),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])

train_full = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
test_full = datasets.FashionMNIST('data', train=False, download=True, transform=transform)

n = 100  # 根据硬件实际情况选取不同比例的数据
rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_full), len(train_full) // n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full) // n, replace=False)

train_loader = torch.utils.data.DataLoader(Subset(train_full, train_idx),
                                           batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(Subset(test_full, test_idx),
                                          batch_size=batch_size, shuffle=False)

# 3. 导入官方 Inception-v3 和权重，只替换最后的全连接层 fc
model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 10)
model = model.to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-4)

# 4. 训练 / 测试
epochs = 10
accs, losses = [], []

for epoch in range(epochs):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x).logits
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()

    model.eval()
    correct, total_loss = 0, 0.0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += F.cross_entropy(out, y).item()
            correct += (out.argmax(1) == y).sum().item()

    acc = correct / len(test_loader.dataset)
    avg_loss = total_loss / len(test_loader)
    accs.append(acc)
    losses.append(avg_loss)
    print(f'epoch {epoch}: loss={avg_loss:.4f}, acc={acc:.4f}')

# 5. 绘制 Loss 和 Accuracy 变化曲线
epoch_list = list(range(1, epochs + 1))

plt.figure(figsize=(12, 5))

# 子图 1：Test Loss 曲线
plt.subplot(1, 2, 1)
plt.plot(epoch_list, losses, marker='o', color='tab:red', linewidth=2, label='Test Loss')
plt.title('Inception-v3 Test Loss on Fashion-MNIST')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.xticks(epoch_list)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()

# 子图 2：Test Accuracy 曲线
plt.subplot(1, 2, 2)
plt.plot(epoch_list, accs, marker='s', color='tab:blue', linewidth=2, label='Test Accuracy')
plt.title('Inception-v3 Test Accuracy on Fashion-MNIST')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.ylim(0, 1.05)  # 固定纵坐标范围在 0~1 之间，便于直观观察
plt.xticks(epoch_list)
plt.grid(True, linestyle='--', alpha=0.6)

# 在每个数据点上方标注具体准确率数值
for x_val, y_val in zip(epoch_list, accs):
    plt.text(x_val, y_val + 0.02, f'{y_val:.2f}', ha='center', va='bottom', fontsize=9)

plt.legend(loc='lower right')
plt.tight_layout()

# 保存高清图片到本地（可直接插入实验报告）
plt.savefig('inception_v3_fashion_mnist_result.png', dpi=300)
plt.show()