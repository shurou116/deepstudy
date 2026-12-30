import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.optim import lr_scheduler


def dm01():
    lr,epochs,iteration=0.1,200,10
    y_true=torch.tensor([0])
    x=torch.tensor([1.0],requires_grad=True,dtype=torch.float32)
    w=torch.tensor([1.0],requires_grad=True,dtype=torch.float32)

    optimizer=optim.SGD([w],lr=lr,momentum=0.9)
    scheduler=lr_scheduler.MultiStepLR(optimizer,milestones=[50,100,150],gamma=0.5)
    lr_list,epoch_list=[],[]
    for epoch in range(epochs):
        epoch_list.append(epoch)
        lr_list.append(scheduler.get_last_lr())
        for batch in range(iteration):
            y_pred=w*x
            loss=(y_pred-y_true)**2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

    plt.plot(epoch_list,lr_list,label="lr",linestyle="-",color="red")
    plt.xlabel("epoch")
    plt.ylabel("lr")
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == '__main__':
    dm01()