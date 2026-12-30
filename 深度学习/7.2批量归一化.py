import torch
import torch.nn as nn
from torchsummary import summary

torch.manual_seed(41)
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(3,6)
        self.linear2 = nn.Linear(6,5)
        self.linear3 = nn.Linear(5,4)
        self.output = nn.Linear(4,3)

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.softmax = nn.Softmax(dim=-1)

        self.dropout = nn.Dropout()
        self.batch_norm = nn.BatchNorm1d(num_features=3,eps=1e-05,momentum=0.1,affine=True)

        nn.init.xavier_uniform_(self.linear1.weight)
        nn.init.xavier_uniform_(self.linear2.weight)
        nn.init.xavier_uniform_(self.linear3.weight)

        nn.init.zeros_(self.linear1.bias)
        nn.init.zeros_(self.linear2.bias)
        nn.init.zeros_(self.linear3.bias)
    def forward(self,x):
        x = self.batch_norm(x)
        x = self.relu(self.linear1(x))
        x = self.relu(self.linear2(x))
        x =self.dropout(x)
        x = self.sigmoid(self.linear3(x))

        output=self.softmax(self.output(x))

        return output
def train():
    net = Net()
    data=torch.randn(8,3)
    ret=net.forward(data)
    summary(net,input_size=(3,),device='cpu')

    return ret

if __name__=='__main__':
    print(train())