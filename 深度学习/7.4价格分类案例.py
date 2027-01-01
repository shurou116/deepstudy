import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from torchsummary import summary
import numpy as np
import pandas as pd
import time


class Net(nn.Module):
    def __init__(self,input_dim,output_dim):
        super().__init__()
        self.linear1=nn.Linear(input_dim,256)
        self.linear2=nn.Linear(256,256)
        self.output=nn.Linear(256,output_dim)

        self.relu = nn.ReLU()

    def forward(self,y_pred):
        y_pred=self.relu(self.linear1(y_pred))
        y_pred=torch.dropout(y_pred,p=0.2,train=self.training)
        y_pred=self.relu(self.linear2(y_pred))
        y_pred = self.output(y_pred)
        return y_pred

def creat_dataset():
    data_train=pd.read_csv(r'D:\PyCharm_Surroundings\深度学习\train.csv')
    data_test=pd.read_csv(r'D:\PyCharm_Surroundings\深度学习\test.csv')

    x_train,y_train=data_train.iloc[:,:-1],data_train.iloc[:,-1]
    x_test,y_test=data_test.iloc[:,:-1],data_test.iloc[:,-1]

    x_train,x_test=x_train.astype(np.float32),x_test.astype(np.float32)
    y_train,y_test=y_train.astype(np.int64),y_test.astype(np.int64)
    #封装训练集，测试集
    train_dataset=TensorDataset(torch.tensor(x_train.values),torch.tensor(y_train.values))
    test_dataset=TensorDataset(torch.tensor(x_test.values),torch.tensor(y_test.values))

    y_len=len(np.unique(y_train))

    return train_dataset,test_dataset,x_train.shape[1],y_len

def train(train_dataset,input_dim,output_dim):
    train_loader = DataLoader(train_dataset,batch_size=16,shuffle=True)
    net = Net(input_dim,output_dim)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(),lr=0.001,betas=(0.9,0.999))
    epochs,total_list=50,[]
    for epoch in range(epochs):
        total_loss,batch_num=0.0,0
        start_time = time.time()
        for x,y in train_loader:
            net.train()
            y_pred=net(x)
            loss=criterion(y_pred,y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            #数据统计
            total_loss+=loss.item()
            total_list.append(loss.item())
            batch_num+=1
            print(f"epoch:{epoch+1},loss:{total_loss/batch_num:.4f},time:{time.time()-start_time}")
        print(f"\n\n模型的参数信息是{net.state_dict()}\n\n")
        torch.save(net.state_dict(),r"D:\PyCharm_Surroundings\深度学习\model\phone.model.pth")
def evaluate(val_dataset, input_dim, output_dim):
    net = Net(input_dim, output_dim)
    net.load_state_dict(torch.load(r'.\model\phone.model.pth'))
    net.eval()
    test_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in test_loader:
            y_pred = net(x)
            y_pred = torch.argmax(y_pred, dim=-1)
            correct += (y_pred == y).sum().item()
            total += y.size(0)
    print(f"逐样本正确率: {correct / total:.4f}")



if __name__ == "__main__":
    train_dataset,test_dataset,input_dim,output_dim=creat_dataset()
    net = Net(input_dim,output_dim)
    evaluate(test_dataset,input_dim,output_dim)
    #train(train_dataset,input_dim,output_dim)
    #summary(net,input_size=(input_dim,),device='cpu')

