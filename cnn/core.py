# core.py

from torch import Tensor, nn
from torch.utils.data import DataLoader
from PIL import Image
import torchvision, torch
from torchvision.transforms import functional
import os, random
import matplotlib.pyplot as plt


def img_preprocess(img: Image.Image) -> Tensor:
    img = img.convert('L')
    img = img.resize((28, 28))
    tensor = functional.to_tensor(img)
    tensor = 1.0 - tensor
    return tensor

os.chdir(r'D:\w\python_codes\writing\cnn')

mnist = torchvision.datasets.MNIST(
    root='./dataset',
    train=True,
    transform=img_preprocess
)

dataloader = DataLoader(
    mnist,
    batch_size=64,
    shuffle=True
)

test_mnist = torchvision.datasets.MNIST(
    root='./dataset',
    train=False,
    transform=img_preprocess,
    download=True
)

test_loader = DataLoader(
    test_mnist,
    batch_size=64,
    shuffle=False
)

class CNNMnistModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 16, 3)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(16, 32, 3)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32*5*5, 128)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))

        x = self.flatten(x)
        x = self.relu3(self.fc1(x))
        x = self.fc2(x)
        return x

cnnmodel = CNNMnistModel()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    cnnmodel.parameters(),
    lr=1e-3
)
epoch = 5

def train():
    cnnmodel.train()
    # 让模型进入训练模式，我也不知道具体啥原理，反正这样可以更好的训练
    for e in range(epoch):
        total_loss = 0
        for images, labels in dataloader:
            logits = cnnmodel(images)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()  # 这些都是调试用的
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {e+1}/{epoch}, Loss: {avg_loss:.4f}")  # 把损失print出来

# train()
# # 训练 + 保存参数，用过一次就好了
# torch.save(cnnmodel.state_dict(), 'output.pth')

def test():
    

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            logits = cnnmodel(images)

            predictions = logits.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total * 100

    print(f"测试样本数: {total}")
    print(f"预测正确数: {correct}")
    print(f"测试准确率: {accuracy:.2f}%")

cnnmodel.load_state_dict(
    torch.load('output.pth', weights_only=True)
)

cnnmodel.eval()

# index = random.randint(0, 9999)
# data, label = test_mnist[index]
# data = data.unsqueeze(0)
# output = cnnmodel(data)
# max_index = output.argmax(dim=1).item() 

# print(f"预测结果: {max_index}") 
# print(f"真实标签: {label}")

# plt.imshow(test_mnist.data[index], cmap='gray')
# plt.show()

# image = Image.open('1.png')
# image = image.resize((28, 28))
# data = img_preprocess(image)
# print(data.shape)
# data = torch.zeros(1, 28, 28)
# data = data.unsqueeze(0)
# output = cnnmodel(data)
# max_index = output.argmax(dim=1).item() 

# print(f"预测结果: {max_index}") 

# plt.imshow(image, cmap='gray')
# plt.show()

# test()