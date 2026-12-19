import torch
torch.manual_seed(42)
t1=torch.randint(1,10,(2,3))
print(f"t1:{t1},shape:{t1.shape},row:{t1.shape[0]},col:{t1.shape[1]}")
t2=t1.reshape(3,2)
print(f"t2:{t2},shape:{t2.shape},row:{t2.shape[0]},col:{t2.shape[1]}")
t3=t1.reshape(1,6)
print(f"t3:{t3},shape:{t3.shape},row:{t3.shape[0]},col:{t3.shape[1]}")