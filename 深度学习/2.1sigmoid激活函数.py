import torch
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['SimHei']
plt.rcParams['axes.unicode_minus'] = False
_,axes = plt.subplots(1,2)
x=torch.linspace(-20,20,1000)
y=torch.sigmoid(x)
axes[0].plot(x,y)
axes[0].grid()
axes[0].set_title('sigmoid')
x=torch.linspace(-20,20,1000,requires_grad=True)
torch.sigmoid(x).sum().backward()

axes[1].plot(x.detach(),x.grad)
axes[1].grid()
axes[1].set_title('sigmoid导数')
plt.show()