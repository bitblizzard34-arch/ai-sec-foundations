"""长度 20 的数字序列中是否出现相邻的 7、5。"""

import math
from copy import deepcopy

import torch
from torch import nn

INPUT_SIZE, HIDDEN_SIZE, NUM_CLASSES = 1, 64, 2


class RNNClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.RNN(INPUT_SIZE, HIDDEN_SIZE, batch_first=True)
        self.fc = nn.Linear(HIDDEN_SIZE, NUM_CLASSES)
        nn.init.orthogonal_(self.rnn.weight_hh_l0)
        nn.init.zeros_(self.rnn.bias_ih_l0)
        nn.init.zeros_(self.rnn.bias_hh_l0)

    def forward(self, x):
        _, hidden = self.rnn(x)
        return self.fc(hidden[-1])


def training_set(digits, labels, regular, hard_count=40_000):
    """传入原训练集与公开生成器得到的普通样本 (x, y)，仅在训练时构造困难正例。"""
    x = torch.cat([torch.as_tensor(a).reshape(-1, 20) for a in (digits, regular[0])])
    y = torch.cat([torch.as_tensor(a).reshape(-1) for a in (labels, regular[1])])
    if not len(x) or len(x) != len(y) or len(digits) != len(labels):
        raise ValueError("Expected aligned training pairs")
    # 保留普通序列的后缀分布，确保第一个匹配发生在位置 0。
    hard = x[torch.randint(len(x), (hard_count,))].clone()
    hard[:, 0], hard[:, 1] = 7, 5
    return torch.utils.data.TensorDataset(
        torch.cat((x, hard)).float().unsqueeze(-1),
        torch.cat((y, y.new_ones(hard_count))).long(),
    )


def fit_rnn(dataset, epochs=100, batch_size=512, device="cpu", decay=0.999):
    """预热、余弦退火及梯度裁剪。返回按步做指数滑动平均的网络。"""
    if epochs < 1 or not 0 <= decay < 1:
        raise ValueError("Invalid epochs or decay")
    model = RNNClassifier().to(device)
    ema = deepcopy(model).requires_grad_(False).eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0)
    warmup = min(epochs, 3)
    for epoch in range(epochs):
        progress = max(0, epoch + 1 - warmup) / max(1, epochs - warmup)
        factor = min(1, (epoch + 1) / warmup) * (1 + math.cos(math.pi * progress)) / 2
        opt.param_groups[0]["lr"] = 2e-3 * factor
        for x, y in loader:
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x.to(device)), y.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for avg, param in zip(ema.parameters(), model.parameters()):
                    avg.lerp_(param, 1 - decay)
    return ema
