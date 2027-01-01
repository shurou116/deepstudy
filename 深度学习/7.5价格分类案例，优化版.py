import random
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader

BASE_DIR = 'D:/PyCharm_Surroundings/深度学习'
TRAIN_PATH = BASE_DIR + '/train.csv'
TEST_PATH = BASE_DIR + '/test.csv'
MODEL_PATH = BASE_DIR + '/model/phone.model.pth'
SUBMIT_PATH = BASE_DIR + '/model/prediction.csv'

HIDDEN_DIM = 128
DROPOUT = 0.1
BATCH_SIZE = 32
LR = 0.001
EPOCHS = 50
SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Net(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=HIDDEN_DIM, dropout=DROPOUT):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.drop(self.relu(self.fc1(x)))
        x = self.relu(self.fc2(x))
        return self.out(x)


def creat_dataset():
    data = pd.read_csv(TRAIN_PATH)
    feature_names = list(data.columns[:-1])
    x = data[feature_names].astype(np.float32)
    y = data.iloc[:, -1].astype(np.int64)

    # 从 train.csv 分层切验证集；test.csv 没有标签，不能拿来评估
    x_tr, x_val, y_tr, y_val = train_test_split(
        x, y, test_size=0.2, random_state=SEED, stratify=y
    )

    # 用训练集统计量标准化，避免测试/验证集信息泄漏
    mean = x_tr.mean(axis=0)
    std = x_tr.std(axis=0).replace(0, 1.0)
    x_tr = (x_tr - mean) / std
    x_val = (x_val - mean) / std

    train_dataset = TensorDataset(torch.tensor(x_tr.values), torch.tensor(y_tr.values))
    val_dataset = TensorDataset(torch.tensor(x_val.values), torch.tensor(y_val.values))
    return train_dataset, val_dataset, x.shape[1], len(y.unique()), mean, std, feature_names


def accuracy(net, dataset):
    net.eval()
    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            pred = torch.argmax(net(x), dim=-1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total


def train(train_dataset, val_dataset, input_dim, output_dim):
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, generator=generator)
    net = Net(input_dim, output_dim)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(), lr=LR)

    best_acc = 0.0
    for epoch in range(EPOCHS):
        net.train()
        total_loss, batch_num = 0.0, 0
        for x, y in train_loader:
            loss = criterion(net(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            batch_num += 1

        val_acc = accuracy(net, val_dataset)
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(net.state_dict(), MODEL_PATH)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f'epoch {epoch + 1:02d} | loss {total_loss / batch_num:.4f} | val_acc {val_acc:.4f} | best {best_acc:.4f}')

    net.load_state_dict(torch.load(MODEL_PATH))
    print(f'验证集最优逐样本正确率: {accuracy(net, val_dataset):.4f}')
    return net


def predict_test(mean, std, feature_names, output_dim):
    data = pd.read_csv(TEST_PATH)
    ids = data['id']
    # 关键校验：test.csv 比 train.csv 多一列 id，去掉后列名顺序必须与训练特征完全一致
    x = data.drop(columns=['id'])[feature_names].astype(np.float32)
    x = (x - mean) / std

    net = Net(x.shape[1], output_dim)
    net.load_state_dict(torch.load(MODEL_PATH))
    net.eval()
    with torch.no_grad():
        pred = torch.argmax(net(torch.tensor(x.values)), dim=-1).numpy()

    print('测试集预测分布:', dict(Counter(pred.tolist())))
    pd.DataFrame({'id': ids, 'price_range': pred}).to_csv(SUBMIT_PATH, index=False)
    print('预测结果已保存:', SUBMIT_PATH)


if __name__ == '__main__':
    set_seed()
    train_dataset, val_dataset, input_dim, output_dim, mean, std, feature_names = creat_dataset()
    print(f'训练样本 {len(train_dataset)} | 验证样本 {len(val_dataset)} | 特征 {input_dim} | 类别 {output_dim}')
    train(train_dataset, val_dataset, input_dim, output_dim)
    predict_test(mean, std, feature_names, output_dim)
