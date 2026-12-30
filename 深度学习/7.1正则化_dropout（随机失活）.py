import torch
import torch.nn as nn
from torchsummary import summary
torch.manual_seed(1)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1=nn.Linear(4,5)
        self.dropout = nn.Dropout(p=0.4)
        self.linear2 = nn.Linear(5, 3)

        nn.init.kaiming_normal_(self.linear1.weight)
        nn.init.zeros_(self.linear1.bias)
        nn.init.kaiming_normal_(self.linear2.weight)
        nn.init.zeros_(self.linear2.bias)

    def forward(self,x):
        x1=torch.relu(self.linear1(x))
        dropout=self.dropout(x1)
        x2=torch.relu(self.linear2(dropout))
        return x2
def train():
    n1=Net()
    x=torch.randn(4,4)
    ret=n1.forward(x)
    summary(n1,input_size=(4,),device='cpu')
    return ret

if __name__=='__main__':
    print(train())