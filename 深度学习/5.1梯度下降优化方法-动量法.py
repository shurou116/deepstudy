import torch
import torch.nn as nn

def dm01():
    w=torch.tensor([1.0,1.1],dtype=torch.float,requires_grad=True)
    for _ in range(10):
        criterion = ((w ** 2) / 2.0).sum()
        optimizer = torch.optim.SGD([w], lr=0.01, momentum=0.9)
        optimizer.zero_grad()
        criterion.backward()
        optimizer.step()
        print(f"w:{w}w.grad:{w.grad}")
if __name__=='__main__':
    dm01()