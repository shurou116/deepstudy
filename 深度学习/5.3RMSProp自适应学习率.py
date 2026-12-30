import torch
import torch.optim as optim

def dm01():
    t1=torch.tensor([1.1,100.],requires_grad=True,dtype=torch.float)
    optimizer=optim.RMSprop([t1],lr=0.01,alpha=0.9)
    for _ in range(100):
        optimizer.zero_grad()
        criterion=((t1**2)/2).sum()
        criterion.backward()
        optimizer.step()
        print(t1)

if __name__=='__main__':
    dm01()