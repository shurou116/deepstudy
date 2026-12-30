import torch
import torch.nn as nn

def dm01():
    y_pred=torch.tensor([1.,1.1,1.7],dtype=torch.float,requires_grad=True)
    y_true=torch.tensor([2.,1.,1.5],dtype=torch.float,requires_grad=True)

    criterion1=nn.L1Loss(reduction='mean')

    loss1=criterion1(y_pred,y_true)
    print(f"loss1:{loss1:.3f}")

    criterion2=nn.MSELoss(reduction='mean')
    loss2=criterion2(y_pred,y_true)
    print(f"loss2:{loss2:.3f}")

    criterion3=nn.SmoothL1Loss(reduction='mean')
    loss3=criterion3(y_pred,y_true)
    print(f"loss3:{loss3:.3f}")

if __name__=='__main__':
    dm01()