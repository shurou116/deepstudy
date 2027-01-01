import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import TensorDataset, DataLoader

CSV_PATH = 'D:/PyCharm_Surroundings/深度学习/vigo_model_vs_real.csv'
MODEL_PATH = 'D:/PyCharm_Surroundings/深度学习/model/vigo_weather.pth'

# True: 合并成 3 个物理上可分的粗类；False: 保留原来 10 个细类做对照
BROAD_CLASSES = True
FINE_NAMES = ['无显著天气', '雷暴', '中到大雨', '小雨', '毛毛雨', '雾', '浅雾', '轻雾霾尘', '雪冰', '其他']
BROAD_NAMES = ['无显著天气', '雾/霾', '降水']
# 细类到粗类的映射：雷暴/雨/毛毛雨/雪冰/其他归降水，雾/浅雾/轻雾霾尘归雾霾
BROAD_MAP = [0, 2, 2, 2, 2, 1, 1, 1, 2, 2]
CLASS_NAMES = BROAD_NAMES if BROAD_CLASSES else FINE_NAMES
NUM_CLASSES = len(CLASS_NAMES)
TRAIN_RATIO = 0.8
BATCH_SIZE = 128
LR = 0.001
EPOCHS = 30
DROPOUT = 0.1
SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def classify_weather(code):
    """把 METAR 天气现象代码按显著性优先归成 10 类；组合码取最显著的一种现象。"""
    s = (code if isinstance(code, str) else '').strip().upper()
    if not s or s == 'M':
        return 0
    tokens = s.split()
    if any('TS' in t for t in tokens):
        return 1
    if any(any(k in t for k in ('SN', 'SG', 'IC', 'PL', 'GR', 'GS')) for t in tokens):
        return 8
    if any(('RA' in t and 'DZ' not in t and not t.startswith('-')) or t.startswith('+SHRA') for t in tokens):
        return 2
    if any(t.startswith('-RA') or t.startswith('-SHRA') for t in tokens):
        return 3
    if any('DZ' in t for t in tokens):
        return 4
    if any('FG' in t and 'BCFG' not in t for t in tokens):
        return 5
    if any('BCFG' in t for t in tokens):
        return 6
    if any(any(k in t for k in ('BR', 'HZ', 'FU', 'DU', 'SA', 'PO', 'SQ', 'FC')) for t in tokens):
        return 7
    return 9


def to_label(fine):
    return BROAD_MAP[fine] if BROAD_CLASSES else fine


class Net(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128, dropout=DROPOUT):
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


def load_dataset():
    df = pd.read_csv(CSV_PATH)
    df = df.sort_values('datetime').reset_index(drop=True)

    # 只用 4km 模式预报的 39 个纯数值列作为输入，与 36km 列高度冗余、与 _o 列哨兵值多
    feature_names = [c for c in df.columns if c.endswith('_4K')]
    x = df[feature_names].replace(-1.0, np.nan).astype(np.float32)
    y = df['wxcodes_o'].map(lambda c: to_label(classify_weather(c))).astype(np.int64).values

    # 逐小时时间序列必须按时间切，随机切分会让相邻小时同时进训练/验证造成泄漏
    split = int(len(df) * TRAIN_RATIO)
    x_tr, x_val = x.iloc[:split].copy(), x.iloc[split:].copy()
    y_tr, y_val = y[:split], y[split:]

    # 实测 _4K 无缺失；这里保留兜底，用训练集均值填充
    fill = x_tr.mean(axis=0)
    x_tr = x_tr.fillna(fill)
    x_val = x_val.fillna(fill)

    mean = x_tr.mean(axis=0)
    # 常数列（如 snow_prec_4K 的 std 约 3e-13）必须当 1 处理，否则会把浮点噪声放大几百倍
    std = x_tr.std(axis=0)
    std = std.where(std > 1e-6, 1.0)
    x_tr = (x_tr - mean) / std
    x_val = (x_val - mean) / std

    train_dataset = TensorDataset(torch.tensor(x_tr.values), torch.tensor(y_tr))
    val_dataset = TensorDataset(torch.tensor(x_val.values), torch.tensor(y_val))

    # 类别极不均衡：平方根加权并限幅，避免仅 1 条的雪类拿到几千倍权重把训练带崩
    counts = np.bincount(y_tr, minlength=NUM_CLASSES)
    weights = np.clip((len(y_tr) / (NUM_CLASSES * np.maximum(counts, 1))) ** 0.5, 0.5, 10.0)
    class_weights = torch.tensor(weights, dtype=torch.float32)
    return train_dataset, val_dataset, len(feature_names), class_weights, counts


def evaluate(net, dataset, detailed=False):
    net.eval()
    loader = DataLoader(dataset, batch_size=256, shuffle=False)
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            pred = torch.argmax(net(x), dim=-1)
            y_true.extend(y.tolist())
            y_pred.extend(pred.tolist())

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=list(range(NUM_CLASSES)), average='macro', zero_division=0)
    if detailed:
        print(f'总准确率: {acc:.4f} | 宏平均 F1: {macro_f1:.4f}')
        print(classification_report(y_true, y_pred, labels=list(range(NUM_CLASSES)), target_names=CLASS_NAMES, digits=3, zero_division=0))
    return acc, macro_f1


def train(train_dataset, val_dataset, input_dim, class_weights):
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, generator=generator)
    net = Net(input_dim, NUM_CLASSES)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(net.parameters(), lr=LR)

    best_f1 = 0.0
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

        # 类别不均衡时以宏平均 F1 选峰值，不能看总准确率（全猜无天气就有 76.6%）
        acc, macro_f1 = evaluate(net, val_dataset)
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            torch.save(net.state_dict(), MODEL_PATH)
        if (epoch + 1) % 2 == 0 or epoch == 0:
            print(f'epoch {epoch + 1:02d} | loss {total_loss / batch_num:.4f} | val_acc {acc:.4f} | macro_F1 {macro_f1:.4f} | best {best_f1:.4f}')

    net.load_state_dict(torch.load(MODEL_PATH))
    print()
    print('验证集最优模型详细报告:')
    evaluate(net, val_dataset, detailed=True)
    return net


if __name__ == '__main__':
    set_seed()
    train_dataset, val_dataset, input_dim, class_weights, counts = load_dataset()
    print(f'训练样本 {len(train_dataset)} | 验证样本 {len(val_dataset)} | 特征 {input_dim} | 类别 {NUM_CLASSES}')
    print('训练集各类别样本数:', dict(zip(CLASS_NAMES, counts.tolist())))
    train(train_dataset, val_dataset, input_dim, class_weights)
