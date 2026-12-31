import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms, models
from torch.utils.data import Subset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from torchsummary import summary

# 1. 设置超参数、设备与目录
batch_size = 16
epochs = 10
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.makedirs("res", exist_ok=True)
print(f"Using device: {device}")

# 2. 数据预处理与加载（选取 1/10 数据集）
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])

train_full = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
test_full = datasets.FashionMNIST('data', train=False, download=True, transform=transform)

n = 10  # 选取 1/n 的数据
rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_full), len(train_full) // n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full) // n, replace=False)

train_loader = DataLoader(Subset(train_full, train_idx), batch_size=batch_size, shuffle=True)
test_loader = DataLoader(Subset(test_full, test_idx), batch_size=batch_size, shuffle=False)

# 3. 定义训练函数
def train_model(use_pretrained=True):
    """训练 ResNet-18 模型并返回测试结果"""
    if use_pretrained:
        print("\n=== 使用预训练权重 ===")
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        lr = 1e-4
    else:
        print("\n=== 不使用预训练权重 ===")
        model = models.resnet18(weights=None)
        lr = 1e-3

    model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print("\n模型结构摘要:")
    summary(model, input_size=(3, 224, 224))

    accs, losses = [], []
    all_preds, all_labels = [], []

    for epoch in range(epochs):
        # --- 训练 ---
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = F.cross_entropy(out, y)
            loss.backward()
            optimizer.step()

        # --- 测试 ---
        model.eval()
        correct, total_loss = 0, 0.0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                total_loss += F.cross_entropy(out, y).item()
                preds = out.argmax(1)
                correct += (preds == y).sum().item()
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.cpu().numpy())

        acc = correct / len(test_loader.dataset)
        avg_loss = total_loss / len(test_loader)
        accs.append(acc)
        losses.append(avg_loss)

        print(f"Epoch [{epoch + 1}/{epochs}] Loss: {avg_loss:.4f} Acc: {acc:.4f}")

    return accs, losses, model, all_labels, all_preds

# 4. 分别训练两个模型
accs_no_pretrain, losses_no_pretrain, model_no_pretrain, labels_no_pretrain, preds_no_pretrain = train_model(use_pretrained=False)
accs_pretrain, losses_pretrain, model_pretrain, labels_pretrain, preds_pretrain = train_model(use_pretrained=True)

# 5. 绘制对比曲线
plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.plot(losses_pretrain, '-o', label='With Pretrained Weights', color='red')
plt.plot(losses_no_pretrain, '-s', label='Without Pretrained Weights', color='green')
plt.title("Test Loss Curve Comparison", fontsize=14, fontweight='bold')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(accs_pretrain, '-o', label='With Pretrained Weights', color='red')
plt.plot(accs_no_pretrain, '-s', label='Without Pretrained Weights', color='green')
plt.title("Test Accuracy Curve Comparison", fontsize=14, fontweight='bold')
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("res/resnet18_loss_acc_comparison.png")
plt.show()