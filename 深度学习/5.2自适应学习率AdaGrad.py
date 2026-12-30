import torch
import torch.optim as optim

def dm01():
    t1=torch.tensor([1.5,5.3,143.1212],requires_grad=True,dtype=torch.float)

    optimizer=optim.Adagrad([t1],lr=0.01)
    for _ in range(100):
        criterion = ((t1 ** 2) / 2.0).sum()
        optimizer.zero_grad()
        criterion.backward()
        optimizer.step()
        print(t1)


if __name__=='__main__':
    dm01()