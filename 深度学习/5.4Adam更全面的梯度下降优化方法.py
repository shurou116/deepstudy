import torch
import torch.optim as optim

def dm01():
    w=torch.tensor([1,2,3.5],requires_grad=True,dtype=torch.float)
    optimizer=optim.Adam([w],lr=0.01,betas=(0.9,0.9),eps=1e-5)
    for _ in range(100):
        criterion=((w**2)/2).sum()
        optimizer.zero_grad()
        criterion.backward()
        optimizer.step()
        print(f"w.data:{w.data},w.grad:{w.grad}")



if __name__=='__main__':
    dm01()