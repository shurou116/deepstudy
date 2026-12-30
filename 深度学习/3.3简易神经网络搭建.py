import torch
import torch.nn as nn
import torchsummary
from sympy import true

torch.manual_seed(41)

class Net(nn.Module):
    def __init__(self):
        super(Net,self).__init__()
        self.linear1=nn.Linear(3,6)
        self.linear2=nn.Linear(6,6)
        self.linear3=nn.Linear(6,5)
        self.output=nn.Linear(5,3)

        nn.init.kaiming_normal_(self.linear1.weight)
        nn.init.zeros_(self.linear1.bias)

        nn.init.kaiming_normal_(self.linear2.weight)
        nn.init.zeros_(self.linear2.bias)

        nn.init.kaiming_normal_(self.linear3.weight)
        nn.init.zeros_(self.linear3.bias)
    def forward(self,x):
        x1=torch.relu(self.linear1(x))
        x2=torch.relu(self.linear2(x1))
        x3=torch.relu(self.linear3(x2))
        res=torch.softmax(self.output(x3),dim=-1)
        return res
def train():
    try:
        n1 = Net()
        data = torch.randn(3, 3)
        res = n1(data)
        torchsummary.summary(n1, input_size=(3, 3))
        return True,res
    except:
        return False,None
if __name__=="__main__":
    ret,res=train()


