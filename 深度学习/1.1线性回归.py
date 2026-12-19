# =============================================================================
# 1.1 线性回归：用 PyTorch 训练一条直线，去拟合「带噪声」的数据
#
# 整份脚本分四步：造数据 -> 打包分批 -> 循环训练 -> 画两张图
#   第一张图：损失曲线，看训练有没有收敛
#   第二张图：散点 + 拟合直线 + 真实直线，看拟合得好不好
#
# 先记住三个形状，后面每一行都跟它们有关：
#   x    形状 (100, 1)：100 条样本，每条 1 个特征
#   y    形状 (100, )：100 个标签，就是想预测的答案
#   coef 形状 (1, )  ：数据生成时的「标准答案」斜率，约 27.478
#
# 几个名词（有一点基础就够用）：
#   张量 tensor      ：可以理解成能自动算梯度的多维数组
#   参数 parameter   ：模型要学的东西，这里只有权重 W 和偏置 b 两个
#   前向 forward     ：拿 x 算出预测值 y_pred
#   损失 loss        ：预测值和真实答案差多少，一个数，越小越好
#   梯度 grad        ：损失对每个参数的偏导数，告诉我们「参数该往哪边调」
#   反向 backward    ：沿计算图用链式法则把梯度算出来，填进 .grad
#   epoch            ：把全部 100 条数据完整过一遍，叫一轮
#   batch            ：一轮里分成若干小批，这里每批 16 条
#   学习率 lr        ：每次沿梯度方向迈多大一步，这里是 0.01
# =============================================================================

# 导入 PyTorch 主库：张量、自动求导、神经网络层全在这里
import torch
# 从工具包导入 DataLoader：负责把数据集分批、打乱、按批取数据
from torch.utils.data import DataLoader
# 从工具包导入 TensorDataset：把特征和标签按第一条维度配对打包
from torch.utils.data import TensorDataset
# 导入 nn（neural network）：现成的网络层和损失函数，如 nn.Linear、nn.MSELoss
from torch import nn
# 导入 optim（optimizer）：优化器，负责按梯度真正更新参数，如 SGD、Adam
from torch import optim
# 从 sklearn 导入造数据工具：生成 y = x*coef + 噪声 这种回归数据集
from sklearn.datasets import make_regression
# 导入画图库，习惯简写成 plt
import matplotlib.pyplot as plt

# 设置图中文字体为黑体；不设的话中文标题会显示成方块乱码
plt.rcParams['font.sans-serif']=['SimHei']
# 让坐标轴负号正常显示；用黑体时负号有时会变方块，这行专门修它
plt.rcParams['axes.unicode_minus'] = False

# 固定 PyTorch 的随机种子：模型初始权重、每轮打乱顺序都固定，结果才能复现
# 注意它管不到 sklearn，造数据那边的随机性由下面的 random_state=3 单独控制
torch.manual_seed(42)

# 定义造数据的函数，不用传参数，返回 x、y、coef 三个张量
def creat_dataset():
    # 调用 sklearn 生成数据，一次拿回三个 numpy 数组：特征 x、标签 y、真实斜率 coef
    x,y,coef=make_regression(
        # 100 条样本，也就是散点图上的 100 个点
        n_samples=100,      #100条样本
        # 每条样本只有 1 个特征，所以是一元线性回归，画出来是平面上的一条直线
        n_features=1,      #1个特征点
        # 给 y 加标准差为 10 的随机噪声，点会散开
        # 这是「拟合永远到不了 0 误差」的根本原因，不是模型不行
        noise=10,      #噪声，噪声越大，样本点越散，越小，则越集中
        # 额外把真实系数也返回回来（默认 False 不返回），方便最后和训练结果对比
        coef=True,     #是否返回系数，默认为False
        # sklearn 侧的随机种子，保证每次运行生成的是同一批数据
        random_state=3 #随机种子
    # 多行参数写法的收尾括号，到这里函数调用结束
    )
    # sklearn 给的是 numpy 数组，PyTorch 用的是张量，torch.from_numpy 负责转换
    # .type(torch.float32) 转成 32 位浮点：nn.Linear 默认就是 float32，不转会因类型不匹配报错
    # 逗号分隔一次返回三个张量：x (100,1)、y (100,)、coef (1,)
    return torch.from_numpy(x).type(torch.float32) , torch.from_numpy(y).type(torch.float32) , torch.from_numpy(coef).type(torch.float32)

# 定义训练函数；coef 只在最后画「真实直线」当参照，训练过程完全不用它
def train(x,y,coef):
    # 把 x 和 y 按第 0 维配对：第 i 个样本就是 (x[i], y[i])
    # 要求两者第 0 维长度一样，这里都是 100
    dataset=TensorDataset(x,y)
    # 造一个按批取数据的迭代器：每批 16 条，每轮开始前 shuffle=True 打乱顺序
    # 100 条会分成 6 批 16 条 + 1 批 4 条 = 每轮 7 批
    dataloader=DataLoader(dataset,batch_size=16,shuffle=True)
    # 定义模型：一层线性层，内部做的就是 y = x @ W.T + b
    # in_features=1 表示输入 1 维，out_features=1 表示输出 1 维
    # 它自动创建两个待学参数 W (1,1) 和 b (1,)，初值随机，且 requires_grad=True
    model=nn.Linear(in_features=1,out_features=1)
    # 定义损失函数：MSELoss 是均方误差，criterion(预测, 真实) = mean((预测-真实)^2)
    # 注意 criterion 是个「可调用的对象」，不是普通函数；默认把一堆差值压成一个标量
    criterion = nn.MSELoss()
    # 定义优化器 SGD：告诉它要更新 model.parameters()（即 W 和 b），学习率 0.01
    # 更新公式是 参数 = 参数 - lr * 参数.grad，这一步由后面的 optimizer.step() 执行
    optimizer=optim.SGD(model.parameters(),lr=0.01)
    # 一行同时给 4 个变量赋值（元组解包），等价于写 4 行：
    #   epochs=100      总训练轮数
    #   loss_list=[]    存每一轮的平均损失，画曲线用
    #   total_loss=0.0  当前轮的累计损失
    #   total_sample=0  当前轮过了多少批
    epochs,loss_list,total_loss,total_sample=100,[],0.0,0
    # 外层循环：跑 100 轮，每轮把全部数据完整过一遍
    for epoch in range(epochs):
        # 每轮开始把两个累计器清零，否则上一轮的数会混进这一轮
        total_loss, total_sample=0.0,0
        # 内层循环：每次从 dataloader 拿一批，train_x 形状 (16,1)，train_y 形状 (16,)
        for train_x,train_y in dataloader:
            # 前向传播：把这一批 x 送进模型，得到预测 y_pred，形状 (16,1)
            # 这一步 PyTorch 会偷偷把运算记成计算图，结果带 grad_fn，之后才能反向求导
            y_pred=model(train_x)
            # 算损失：train_y 是 (16,)，reshape(-1,1) 变成 (16,1) 才能和 y_pred 对齐
            # -1 表示「这一维自己算」，这里自动算成 16
            # 不 reshape 会触发广播，把 16×16 个差值全算进去，损失直接是错的
            loss=criterion(y_pred,train_y.reshape(-1,1))
            # .item() 把只有一个元素的张量取成普通 Python 数字，只为记录/打印
            # 它不参与求导，也千万别拿它去 backward；这里累加这一批的损失
            total_loss+=loss.item()
            # 批次数加 1，后面用 累计损失 / 批次数 得到这一轮的平均损失
            total_sample+=1
            # 清空 W 和 b 的 .grad：backward 是「累加」梯度，不清就会叠加上一批的旧值
            # 这是新手最容易漏的一行，漏了训练会乱跳
            optimizer.zero_grad()
            # 反向传播：从 loss 出发沿计算图用链式法则回传，把梯度填进 W.grad、b.grad
            # sum() 是保险写法（backward 只能从标量出发），MSELoss 本就是标量，sum 不改数值
            # 到这里只是「算出该往哪调」，参数还没动
            loss.sum().backward()
            # 真正执行更新：按刚算出的梯度改 W 和 b
            # 只有 backward 没有 step，参数就一直不变（那是演示脚本 main3 的做法）
            optimizer.step()
        # 一轮结束，把这一轮的平均损失记进列表；100 轮后列表里就有 100 个数
        loss_list.append(total_loss/total_sample)
    # 给下面的打印循环设个下标，从 -1 开始是为了进循环后先 i+=1 变成 0
    i=-1
    # 无限循环，靠下标越界来退出（写法比较绕，用 for 遍历 loss_list 更直白）
    while True:
        # 下标往前走一格
        i+=1
        # 试着访问 loss_list[i]；越界时会抛出 IndexError，被下面的 except 接住
        try:
            # f-string 格式化输出：i 从 0 开始，所以显示成第 i+1 轮
            print(f"第{i+1}轮的平均损失分别为{loss_list[i]}")
        # 裸 except 接住任何异常，这里实际接的就是下标越界
        except:
            # 说明 100 轮都打印完了，跳出 while
            break
    # 打印练完的参数，和真实答案对比：真实斜率 coef 约 27.478、真实截距是 0
    # 打印出来带 requires_grad=True、grad_fn 等字样是正常的，说明它们是待求导的参数
    print(f"权重{model.weight}，偏置{model.bias}")

    # 第一张图：横轴 0 到 99 轮，纵轴每轮平均损失；理想情况是下降后趋于平稳
    plt.plot(range(epochs),loss_list)
    # 画一条红色水平虚线当参照；total_loss 是最后一轮的累计损失，除以 2 只是随便定个高度
    # 这行没有数学含义，删掉不影响训练
    plt.axhline(y=total_loss/2,color='r',linestyle='--',linewidth=1.5)
    # 图标题（前面设了 SimHei 才能正常显示中文）
    plt.title("损失值曲线变化图")
    # 显示网格线，方便读数
    plt.grid()
    # 弹窗显示第一张图；多数环境里它会阻塞，关掉窗口才继续执行下面代码
    plt.show()

    # 第二张图先画散点：100 个真实数据点，因为 noise=10 会围绕真实直线散开
    plt.scatter(x,y)
    # 用练好的 W、b 手算每个 x 对应的预测值，组成 (100,) 张量，用来画拟合直线
    # v 是 (1,)，v*model.weight 得 (1,1)，加 b (1,) 后仍是 (1,1)
    # .detach() 把张量从计算图上摘下来：否则 torch.tensor 把带梯度的张量转标量会报警告
    # 这一行等价于更简洁的 model(x).squeeze(-1).detach()
    y_pred=torch.tensor(data=[(v *model.weight + model.bias).detach() for v in x])
    # 用「标准答案」coef 算真实直线；make_regression 默认 bias=0，所以没有截距项
    # 它只用来画图做参照，不参与训练，也不参与求导
    y_true=torch.tensor(data =[(v *coef).detach() for v in x])
    # 画红色点线：模型拟合出来的直线，label 是图例文字
    plt.plot(x,y_pred,color='red',linestyle=':',linewidth=1.5,label="预测值")
    # 画绿色实线：数据生成时的真实直线；拟合得好时它和红线几乎重合
    plt.plot(x,y_true,color='green',label="真实值")
    # 显示图例，对应上面两行的 label
    plt.legend()
    # 显示网格线
    plt.grid()
    # 弹窗显示第二张图
    plt.show()

# 只有直接运行本文件时才执行下面两行；被别的文件 import 时不会自动训练、不会弹图
if __name__ == "__main__":
    # 造数据，把返回的三个张量分别赋给 x、y、coef
    x,y,coef=creat_dataset()
    # 调用训练函数：训练 100 轮并画出两张图
    train(x,y,coef)
    print("end")
