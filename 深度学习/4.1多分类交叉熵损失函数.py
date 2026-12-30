import torch
import torch.nn as nn

def dm01():
    y_true=torch.tensor([[0,1,0],[1,0,0]],dtype=torch.float)
    y_pred=torch.tensor([[0.1,0.8,0.1],[0.9,0.07,0.03]],dtype=torch.float,requires_grad=True)

    criterion=nn.CrossEntropyLoss() #平均损失
    loss=criterion(y_true,y_pred)
    print(f"loss:{loss:.3f}")
if __name__=='__main__':
    dm01()