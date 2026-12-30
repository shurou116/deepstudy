import torch
import torch.nn as nn
from torchsummary import summary

torch.manual_seed(41)
epochs=20

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(3, 6)
        self.bn1 = nn.BatchNorm1d(6)
        self.linear2 = nn.Linear(6, 5)
        self.bn2 = nn.BatchNorm1d(5)
        self.linear3 = nn.Linear(5, 4)
        self.output = nn.Linear(4, 3)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.4)

        nn.init.kaiming_normal_(self.linear1.weight, nonlinearity="relu")
        nn.init.kaiming_normal_(self.linear2.weight, nonlinearity="relu")
        nn.init.kaiming_normal_(self.linear3.weight, nonlinearity="relu")
        nn.init.zeros_(self.linear1.bias)
        nn.init.zeros_(self.linear2.bias)
        nn.init.zeros_(self.linear3.bias)

    def forward(self, x):
        x = self.relu(self.bn1(self.linear1(x)))
        x = self.relu(self.bn2(self.linear2(x)))
        x = self.dropout(x)
        x = self.relu(self.linear3(x))
        return self.output(x)

def train():
    net = Net()
    summary(net, input_size=(3,), device="cpu")

    data = torch.randn(8, 3)
    labels = torch.randint(0, 3, (8,))          # 8 个样本各自的类别编号，long 型
    criterion = nn.CrossEntropyLoss()           # 吃 logits + 类别编号
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)

    for epoch in range(epochs):
        net.train()
        optimizer.zero_grad()                   # 1. 清零上轮梯度
        logits = net(data)                      # 2. 前向，(8, 3)
        loss = criterion(logits, labels)        # 3. 标量损失
        loss.backward()                         # 4. 反向传播，填 .grad
        optimizer.step()                        # 5. 更新参数
        if (epoch + 1) % 5 == 0:
            print(f"epoch {epoch + 1:2d} | loss {loss.item():.4f}")

    net.eval()
    with torch.no_grad():
        probs = torch.softmax(net(data), dim=1)
        preds = probs.argmax(dim=1)
    print("预测类别:", preds.tolist())
    print("真实标签:", labels.tolist())

if __name__ == "__main__":
    train()
