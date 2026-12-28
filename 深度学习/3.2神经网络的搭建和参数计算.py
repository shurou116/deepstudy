import torch
import torch.nn as nn
from torchsummary import summary

torch.manual_seed(42)
#todo 模型搭建
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1=nn.Linear(5,3)
        self.linear2=nn.Linear(3,2)
        self.output=nn.Linear(2,2)

        nn.init.xavier_normal_(self.linear1.weight)
        nn.init.zeros_(self.linear1.bias)

        nn.init.kaiming_normal_(self.linear2.weight)
        nn.init.zeros_(self.linear2.bias)
#todo 前向传播
    def forward(self,x):
        # x1=torch.sigmoid(self.linear1(x))#激活函数
        # x2=torch.relu(self.linear2(x1))
        # x3=torch.softmax(self.output(x2),dim=-1)
        x4=torch.softmax(self.output(torch.relu(self.linear2(torch.sigmoid(self.linear1(x))))),dim=-1)
        return x4

#todo 模型训练
def train():
    my_model=Model()
    data=torch.randn(5,5)
    output=my_model(data)
    print(output.shape)
    print(output)
    print("-"*100)
    #参1，神经网络模型对象，参2 输入的数据维度
    summary(my_model,input_size=(5,5))
    print("-" * 100)
    for name,param in my_model.named_parameters():
        print(name)
        print(param)

#todo 测试
if __name__=='__main__':
    train()

