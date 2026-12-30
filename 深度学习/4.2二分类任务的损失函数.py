import torch
import torch.nn as nn

def dm01():
    y_pred=torch.tensor([0.3,0.7,0.2],dtype=torch.float,requires_grad=True)
    y_true=torch.tensor([0,1,0],dtype=torch.float,requires_grad=True)

    criterion=nn.BCELoss(reduction='mean')

    loss=criterion(y_true,y_pred)

    print(f"loss:{loss:.3f}")
if __name__=='__main__':
    dm01()