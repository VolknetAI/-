# -*- coding:utf-8 -*-
# -*- coding:utf-8 -*-
import os
# 设置MNIST国内镜像
os.environ['TORCHVISION_DATASET_MNIST_URL'] = "https://mirrors.tuna.tsinghua.edu.cn/pytorch-datasets/mnist/"

# -*- coding:utf-8 -*-
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

batch_size = 2048
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

train_loader = torch.utils.data.DataLoader(
    datasets.MNIST('data', train=True, download=True,
                   transform=transforms.Compose([
                       transforms.ToTensor(),
                   ])),
    batch_size=batch_size, shuffle=True
)

test_loader = torch.utils.data.DataLoader(
    datasets.MNIST('data', train=False, download=True,
                   transform=transforms.Compose([
                       transforms.ToTensor(),
                   ])),
    batch_size=batch_size, shuffle=True
)


class mlp(nn.Module):
    def __init__(self):
        super(mlp, self).__init__()
        self.l1 = nn.Linear(784, 128)
        self.l2 = nn.Linear(128, 10)

    def forward(self, x):
        a1 = self.l1(x)
        x1 = F.relu(a1)
        a2 = self.l2(x1)
        return a2


model = mlp().to(device)
optimizer = optim.SGD(model.parameters(), lr=0.01)

epochs = 30
# 用来保存每轮指标
test_loss_list = []
test_acc_list = []
epoch_list = list(range(epochs))

for epoch in range(epochs):
    model.train()
    for batch_idx, (x, y) in enumerate(train_loader):
        x, y = x.view(x.shape[0], -1).to(device), y.to(device)
        optimizer.zero_grad()
        output = model(x)
        loss = F.cross_entropy(output, y)
        loss.backward()
        optimizer.step()

    model.eval()
    correct = 0
    test_loss = 0
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(test_loader):
            x, y = x.view(x.shape[0], -1).to(device), y.to(device)
            output = model(x)
            test_loss += F.cross_entropy(output, y)
            pred = output.max(1, keepdim=True)[1]
            correct += pred.eq(y.view_as(pred)).sum().item()

    test_loss = test_loss / (batch_idx + 1)
    acc = correct / len(test_loader.dataset)

    # 保存数据，注意转为普通python数值
    test_loss_list.append(test_loss.item())
    test_acc_list.append(acc)

    print('epoch:{}, loss:{:.4f}, acc:{:.4f}'.format(epoch, test_loss, acc))

# ----------------------绘制曲线------------------------
plt.figure(figsize=(12, 5))

# 子图1：测试损失
plt.subplot(1, 2, 1)
plt.plot(epoch_list, test_loss_list, 'b-')
plt.xlabel("epoch")
plt.ylabel("test loss")
plt.title("Test Loss Curve")
plt.grid(True)

# 子图2：测试准确率
plt.subplot(1, 2, 2)
plt.plot(epoch_list, test_acc_list, 'r-')
plt.xlabel("epoch")
plt.ylabel("test accuracy")
plt.title("Test Accuracy Curve")
plt.grid(True)

plt.tight_layout()
plt.savefig("mlp_mnist_result.png")  #保存图片到本地，写报告直接用
plt.show()