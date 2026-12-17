202410315004-荆爔恺，指导老师：胡政伟

# 实验五：卷积神经网络手写数字识别

## 一、实验目的

掌握基于 PyTorch 构建卷积神经网络（CNN，经典 LeNet-5 结构）的基本方法，理解卷积层、平均池化层、激活函数与全连接层在图像特征提取与分类中的协同作用，掌握特征图（Feature Map）维度变化的计算方法，并通过特征图可视化直观分析卷积神经网络对不同层级图像特征的提取效果。

## 二、数据集加载与预处理

使用 `torchvision` 内置的 MNIST 手写数字数据集。通过 `datasets.MNIST` 分别加载训练集（60,000 张）与测试集（10,000 张），利用 `transforms.Compose([transforms.ToTensor()])` 将 $28 \times 28$ 的灰度图像转换为形状为 $(1, 28, 28)$ 的 Tensor 张量，并将像素值归一化至 $[0, 1]$ 区间。随后使用 `DataLoader` 构建批量数据加载器，设置 `batch_size = 512` 并打乱数据顺序。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

batch_size = 512
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

trainloader = torch.utils.data.DataLoader(
    datasets.MNIST('data', train=True, download=True,
                   transform=transforms.Compose([transforms.ToTensor()])),
    batch_size=batch_size, shuffle=True
)
testloader = torch.utils.data.DataLoader(
    datasets.MNIST('data', train=False, download=True,
                   transform=transforms.Compose([transforms.ToTensor()])),
    batch_size=batch_size, shuffle=True
)
```

## 三、LeNet-5 卷积神经网络模型构建

构建经典的 LeNet-5 卷积神经网络模型 `Net`。网络包含两个“卷积 + Sigmoid 激活 + 平均池化”特征提取模块，以及三层全连接分类模块。各层特征张量维度变化如下：

1. **输入层**：图像尺寸为 $1 \times 28 \times 28$。
2. **第一卷积与池化模块**：`conv1` 采用 $5 \times 5$ 卷积核、`padding=2`、输出 6 通道，输出尺寸保持 $6 \times 28 \times 28$；经 `sigmoid` 激活与 $2 \times 2$（步长为 2）平均池化后，尺寸降采样为 $6 \times 14 \times 14$。
3. **第二卷积与池化模块**：`conv2` 采用 $5 \times 5$ 卷积核、无填充、输出 16 通道，输出尺寸变为 $16 \times 10 \times 10$；经 `sigmoid` 激活与 $2 \times 2$（步长为 2）平均池化后，尺寸降采样为 $16 \times 5 \times 5$。
4. **展平与全连接分类模块**：使用 `torch.flatten(x, 1)` 从第 1 维开始展平为 $16 \times 5 \times 5 = 400$ 维特征向量，依次经过 `fc1`（$400 \to 120$，Sigmoid 激活）、`fc2`（$120 \to 84$，Sigmoid 激活）和输出层 `clf`（$84 \to 10$），输出 10 个类别的预测得分。

```python
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)  # 输入通道1, 输出通道6, 卷积核5x5, padding=2
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)            # 输入通道6, 输出通道16, 卷积核5x5
        self.fc1 = nn.Linear(5 * 5 * 16, 120)                   # 全连接层, 输入5*5*16, 输出120
        self.fc2 = nn.Linear(120, 84)                           # 全连接层, 输入120, 输出84
        self.clf = nn.Linear(84, 10)                            # 分类层, 输入84, 输出10

    def forward(self, x):
        # conv1 + sigmoid + 平均池化(2x2, 步长2)
        x = self.conv1(x)
        x = torch.sigmoid(x)
        x = F.avg_pool2d(x, kernel_size=2, stride=2)

        # conv2 + sigmoid + 平均池化(2x2, 步长2)
        x = self.conv2(x)
        x = torch.sigmoid(x)
        x = F.avg_pool2d(x, kernel_size=2, stride=2)

        # 展平, 从第1维开始展平
        x = torch.flatten(x, 1)

        # 全连接层1 + sigmoid
        x = self.fc1(x)
        x = torch.sigmoid(x)

        # 全连接层2 + sigmoid
        x = self.fc2(x)
        x = torch.sigmoid(x)

        # 分类层
        x = self.clf(x)
        return x

model = Net().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-2)
```

## 四、模型训练与测试

选用自适应矩估计（Adam）优化器，学习率设为 `1e-2`，损失函数采用交叉熵损失函数 `F.cross_entropy`，共训练 30 个 epoch。在每个 epoch 中，模型先在训练集上完成前向传播、损失计算、梯度清零、反向传播与参数更新；随后在 `torch.no_grad()` 上下文中遍历测试集，统计累计测试损失与预测正确的样本数，计算并打印当前轮次的平均测试损失与分类准确率。

```python
epochs = 30
accs, losses = [], []
for epoch in range(epochs):
    model.train()
    for batch_idx, (x, y) in enumerate(trainloader):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()

    model.eval()
    correct = 0
    testloss = 0
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(testloader):
            x, y = x.to(device), y.to(device)
            out = model(x)
            testloss += F.cross_entropy(out, y).item()
            pred = out.max(dim=1, keepdim=True)[1]
            correct += pred.eq(y.view_as(pred)).sum().item()

    acc = correct / len(testloader.dataset)
    testloss = testloss / (batch_idx + 1)
    accs.append(acc)
    losses.append(testloss)
    print('epoch: {}, loss:{:.4f}, acc:{:.4f}'.format(epoch, testloss, acc))
```

终端输出的训练日志如下，随着训练轮次推进，模型测试损失迅速下降，测试准确率稳步收敛至较高水平。

## 五、卷积层特征图可视化

为了直观观察卷积神经网络在不同层级提取的图像特征，选取测试集最后一批数据中的前 $n=5$ 个样本（数字分别为 8、8、2、9、1），分别提取原始输入图像 `img`、第一卷积层激活输出 `feature1`（尺寸 $6 \times 28 \times 28$）以及第二卷积层激活输出 `feature2`（尺寸 $16 \times 24 \times 24$，未经过池化降采样以便直接对比特征空间分布）。将各通道特征图在通道维度求和后，利用 `matplotlib` 绘制 $3 \times 5$ 网格对比图。

```python
feature1 = torch.sigmoid(model.conv1(x))
# feature1 = F.avg_pool2d(feature1, kernel_size=2, stride=2)
feature2 = torch.sigmoid(model.conv2(feature1))
# feature2 = F.avg_pool2d(feature2, kernel_size=2, stride=2)

n = 5
img = x.detach().cpu().numpy()[:n]
feature_map1 = feature1.detach().cpu().numpy()[:n]
feature_map2 = feature2.detach().cpu().numpy()[:n]

fig, ax = plt.subplots(3, n, figsize=(10, 10))
for i in range(n):
    ax[0, i].imshow(img[i].sum(0), cmap='gray')
    # ax[0, i].axis('off')
    ax[1, i].imshow(feature_map1[i].sum(0), cmap='gray')
    # ax[1, i].axis('off')
    ax[2, i].imshow(feature_map2[i].sum(0), cmap='gray')
    # ax[2, i].axis('off')
plt.show()
```

特征图可视化结果如下所示（第一行为原始输入图像，第二行为第一卷积层提取的特征图，第三行为第二卷积层提取的特征图）：

![特征图可视化结果](./Figure_1.png)

## 六、实验结果分析

1. **分类性能分析（对比实验四 MLP）**：与实验四中直接将图像展平为 784 维向量输入全连接层（损失约 0.59、准确率约 86.7%）相比，本实验采用 LeNet-5 卷积神经网络，利用局部感受野与权值共享机制保留了二维图像的空间拓扑结构，并结合 Adam 优化器加速收敛，使模型在 MNIST 测试集上的分类准确率大幅提升（可达 98% 以上），损失显著降低。
2. **层级特征提取规律分析**：从特征图可视化结果（`Figure_1.png`）中可以清晰观察到卷积网络逐层抽象的特征表示过程：
   - **第一行（原始图像，尺寸 $28 \times 28$）**：展示了清晰的原始手写数字轮廓（8、8、2、9、1）。
   - **第二行（`conv1` 特征图，尺寸 $28 \times 28$）**：浅层卷积核主要响应图像的局部边缘、笔画粗细与方向梯度变化，呈现出类似浮雕效果的边缘轮廓特征，数字的整体几何结构依然清晰可辨。
   - **第三行（`conv2` 特征图，尺寸 $24 \times 24$）**：由于未加 padding，特征图尺寸略有缩小；深层卷积层对浅层边缘特征进行组合，抽象程度更高，背景噪声被进一步抑制，高亮区域集中于数字的关键拐点、交叉笔画与结构特征部位，为后续全连接层精准分类提供了高度判别性的特征。

## 七、实验总结

本次实验完成了基于 LeNet-5 卷积神经网络的 MNIST 手写数字识别与特征图可视化分析。

- 掌握了在 PyTorch 中构建经典卷积神经网络（`nn.Conv2d`、`F.avg_pool2d`、`torch.flatten`、`nn.Linear`）的方法，深入理解了卷积核大小、步长、填充（padding）对特征图尺寸的影响。
- 理解了卷积神经网络相比传统多层感知机（MLP）在图像识别任务上的显著优势：局部连接与权值共享不仅减少了参数冗余，还能有效保留并提取图像的二维空间结构特征。
- 学会了提取神经网络中间层的输出张量并将其转换为 NumPy 数组进行可视化，通过对比浅层与深层特征图，直观理解了深度学习“由浅层边缘特征逐步抽象为深层语义结构特征”的工作机理。