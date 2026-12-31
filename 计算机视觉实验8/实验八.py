# %% 1. 导入依赖
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

os.makedirs("res", exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# %% 2. 定义自编码器模型
class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        # 编码器：784 -> 128 -> 64
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        # 解码器：64 -> 128 -> 784
        self.decoder = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 28 * 28),
            nn.Sigmoid()  # 输出约束在 [0, 1]，匹配 ToTensor() 后的像素范围
        )

    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out


# %% 3. 实例化模型、损失函数与优化器
model = Autoencoder().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)


# %% 4. 载入 MNIST 数据集
transform = transforms.Compose([transforms.ToTensor()])
train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)


# %% 5. 训练模型
num_epochs = 20
loss_history = []

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0

    for inputs, _ in train_loader:
        inputs = inputs.view(inputs.size(0), -1).to(device)  # [B, 784]

        optimizer.zero_grad()          # 梯度清零
        outputs = model(inputs)        # 前向传播
        loss = criterion(outputs, inputs)
        loss.backward()                # 反向传播
        optimizer.step()               # 参数更新

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)
    loss_history.append(avg_loss)
    print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {avg_loss:.4f}")


# %% 6. 可视化重建图像
def visualize_reconstruction(model, images, rows=5, save_path="res/autoencoder_recon.png"):
    model.eval()
    orig = images[:rows].to(device)
    flattened = orig.view(orig.size(0), -1)

    with torch.no_grad():
        reconstructions = model(flattened).view(rows, 1, 28, 28).cpu()

    orig_cpu = orig.cpu()
    plt.figure(figsize=(15, 4))
    for i in range(rows):
        # 第一行：原始图像
        plt.subplot(2, rows, i + 1)
        plt.imshow(orig_cpu[i].squeeze(0), cmap="gray")
        plt.title(f"Orig {i}")
        plt.axis("off")

        # 第二行：重建图像
        plt.subplot(2, rows, rows + i + 1)
        plt.imshow(reconstructions[i].squeeze(0), cmap="gray")
        plt.title(f"Recon {i}")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()


# %% 7. 从测试集取样本可视化（更客观评估泛化重建能力）
sample_images, _ = next(iter(test_loader))
visualize_reconstruction(model, sample_images, rows=5)