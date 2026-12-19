import torch
# 从工具包导入 DataLoader：负责把数据集分批、打乱、按批取数据
from torch.utils.data import DataLoader
# 从工具包导入 TensorDataset：把特征和标签按第一条维度配对打包
from torch.utils.data import TensorDataset
# 导入 nn（neural network）：现成的网络层和损失函数，如 nn.Linear、nn.MSELoss
from torch import nn
# 导入 optim（optimizer）：优化器，负责按梯度真正更新参数，如 SGD、Adam
from torch import optim
# 从 sklearn 导入造数据工具：生成 y = x*coef + 噪声 这种回归数据集
from sklearn.datasets import make_regression
# 导入画图库，习惯简写成 plt
import matplotlib.pyplot as plt

# 设置图中文字体为黑体；不设的话中文标题会显示成方块乱码
plt.rcParams['font.sans-serif']=['SimHei']
# 让坐标轴负号正常显示；用黑体时负号有时会变方块，这行专门修它
plt.rcParams['axes.unicode_minus'] = False

def creat_dataset():
    x,y,coef=make_regression(
        n_samples=100,
        n_features=1,
        noise=10,
        coef=True,
        random_state=42,
    )
    return torch.from_numpy(x).type(torch.float32),\
        torch.from_numpy(y).type(torch.float32),\
        torch.from_numpy(coef).type(torch.float32)

def main(x,y,coef):
    dataset=TensorDataset(x,y)
    dataloader=DataLoader(dataset,batch_size=32,shuffle=True)
    model=nn.Linear(in_features=1,out_features=1)
    opti=optim.SGD(model.parameters(),lr=0.01)
    criterion=nn.MSELoss()
    epochs,loss_list,sum_loss,sum_sample=100,[],0.0,0
    for epoch in range(epochs):
        sum_loss=0.0
        sum_sample=0
        for train_x,train_y in dataloader:
            y_pred=model(train_x)
            loss=criterion(y_pred,train_y.reshape(-1,1))
            sum_loss+=loss.item()
            sum_sample+=1
            opti.zero_grad()
            loss.sum().backward()
            opti.step()
        loss_list.append(sum_loss/sum_sample)
    try:
        plt.plot(range(epochs),loss_list,label="损失")
        plt.plot(1,1,label=f"batch_size={dataloader.batch_size}")
        plt.legend()
        plt.grid(True)
        plt.title("损失曲线")
        plt.show()
    except KeyboardInterrupt as e:
        print(e)
    try:
        plt.scatter(x,y)
        plt.grid(True)
        y_pred=torch.tensor(data=[(v*model.weight+model.bias).detach() for v in x])
        y_true=torch.tensor(data=[(v*coef).detach() for v in x])
        plt.plot(x, y_pred, color='red', linestyle=':', linewidth=1.5, label="预测值")
        plt.plot(x, y_true, color='green', label="真实值")
        plt.legend()
        plt.show()
    except KeyboardInterrupt as e:
        print(e)

if __name__=='__main__':
    x,y,coef=creat_dataset()
    main(x,y,coef)

