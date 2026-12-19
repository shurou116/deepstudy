import torch
import numpy as np
torch.manual_seed(42)
def main1():
    w=torch.tensor(10,dtype=torch.float,requires_grad=True)

    for i in range(100):
        if w.grad is not None:
            w.grad.zero_()
        loss = 2 * w ** 2 + 20
        loss.sum().backward()
        w.data = w.data - 0.01 * w.grad
        print(f"w:{w.data},loss:{loss}")
def main2():
    t=torch.tensor(10,dtype=torch.float,requires_grad=True)
    t2=t.detach().numpy()
    print(f"{t.requires_grad}")
    print(f"type:{type(t2)},dtype:{t2.dtype},shape:{t2.shape}")
def main3():
    # 2 个样本、每个 5 维特征；y 是 2 行 3 列的全零标签，和模型输出同形状
    x=torch.ones(2,5)
    print(f"x:{x},shape:{x.shape}")
    y=torch.zeros(2,3)
    print(f"y:{y},shape:{y.shape}")

    # 线性层参数：w 把 5 维映射成 3 维，b 是 3 维偏置
    # requires_grad=True 把它们标记为叶子节点，PyTorch 才会为它们建计算图并回填梯度
    w=torch.randn(5,3,requires_grad=True)
    print(f"w:{w},shape:{w.shape}")
    b=torch.randn(3,requires_grad=True)
    print(f"b:{b},shape:{b.shape}")

    # 前向：x@w 得 (2,3)；b 是 (3,)，广播到结果的每一行，即 2 个样本共用同一偏置
    # 由叶子节点算出的 z 会带上 grad_fn，成为计算图里的中间节点
    z = x @ w + b
    print(f"z:{z},shape:{z.shape}")
    # MSELoss 默认 reduction='mean'，把 6 个元素压成一个标量，所以能直接 backward()
    criterion = torch.nn.MSELoss()
    loss = criterion(z, y)

    # backward() 沿计算图用链式法则回传，把梯度累加进叶子节点的 .grad
    # sum() 是保险写法：backward 只能从标量出发，MSELoss 已返回标量，sum 不改变数值
    loss.sum().backward()
    # 梯度形状与参数一致：w.grad (5,3)、b.grad (3,)；注意这里没有更新 w、b
    print(f"w.grad:{w.grad},b.grad:{b.grad}")

def main4(lr=0.01, steps=100):
    # main3 只求梯度不更新；这里补上循环、梯度清零和参数更新，才是完整的训练
    # y 全 0，最优解就是 z 全 0；收敛公比为 1 - 4 * lr，要求 0 < lr < 0.5
    x = torch.ones(2, 5)
    y = torch.zeros(2, 3)
    torch.manual_seed(42)
    w = torch.randn(5, 3, requires_grad=True)
    b = torch.randn(3, requires_grad=True)
    criterion = torch.nn.MSELoss()

    for i in range(steps):
        # backward 是累加梯度，不清零下一步就会叠加旧值
        if w.grad is not None:
            w.grad.zero_()
            b.grad.zero_()
        # 每轮重新前向建图，不能复用上一轮的 z
        z = x @ w + b
        loss = criterion(z, y)
        loss.backward()
        # 原地改叶子节点必须包 no_grad，否则更新操作本身会被记进计算图
        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad
        if i in (0, 1, 9, 49, steps - 1):
            print(f"step {i}, z[0]:{[round(v, 4) for v in z[0].detach().tolist()]}, loss:{loss.item():.4f}")

    # 循环里的 z 是更新前算的，最终值必须用更新后的 w、b 再前向一次
    z = x @ w + b
    print(f"final z:{z.detach()}")

if __name__ == "__main__":
    # main1()
    # main2()
    #main3()
    main4()