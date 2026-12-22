"""B12 · Transformer 新闻分类"""

import math

import torch
from torch import nn

EMBED_DIM, MAX_LEN, NUM_HEADS = 128, 64, 4
HIDDEN_DIM, NUM_LAYERS, NUM_CLASSES = 256, 2, 4


class MultiHeadAttention(nn.Module):

    def __init__(self, embed_dim, num_heads):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        assert self.head_dim * num_heads == embed_dim

        self.q_linear = nn.Linear(embed_dim, embed_dim)
        self.k_linear = nn.Linear(embed_dim, embed_dim)
        self.v_linear = nn.Linear(embed_dim, embed_dim)
        self.out_linear = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        batch_size = x.size(0)

        Q = self.q_linear(x)
        K = self.k_linear(x)
        V = self.v_linear(x)

        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        attention = torch.matmul(Q, K.transpose(-2, -1))
        attention /= math.sqrt(self.head_dim)
        attention = nn.functional.softmax(attention, dim=-1)

        output = torch.matmul(attention, V)

        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, -1, self.embed_dim)

        return self.out_linear(output)


class TransformerEncoderLayer(nn.Module):

    def __init__(self, embed_dim, num_heads, hidden_dim, dropout=0.15):
        super().__init__()

        self.dropout = nn.Dropout(dropout)
        self.attention = MultiHeadAttention(embed_dim, num_heads)

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, x):
        attn = self.attention(x)
        x = self.norm1(x + self.dropout(attn))   # 残差连接 + LayerNorm

        output = self.ffn(x)
        x = self.norm2(x + self.dropout(output))  # 残差连接 + LayerNorm

        return x


class TransformerEncoder(nn.Module):

    def __init__(self, vocab_size, dropout=0.15):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, EMBED_DIM)
        self.position_embedding = nn.Embedding(MAX_LEN, EMBED_DIM)
        self.layers = nn.ModuleList([TransformerEncoderLayer(EMBED_DIM, NUM_HEADS, HIDDEN_DIM, dropout)
                                     for _ in range(NUM_LAYERS)])
        self.classifier = nn.Linear(EMBED_DIM, NUM_CLASSES)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        x = self.embedding(x) + self.position_embedding(positions)
        for layer in self.layers:
            x = layer(x)
        return self.classifier(x.mean(dim=1))


def fit_encoder(model, train_loader, *, pad_id, unk_id, epochs=16, lr=3e-4,
                embedding_decay=0.0, weight_decay=0.01):
    """仅替换训练批中的非填充词。词表及特殊标记编号由调用者提供。"""
    if pad_id == unk_id or epochs < 1:
        raise ValueError("Use distinct PAD and UNK ids and positive epochs")
    device = model.embedding.weight.device
    opt = torch.optim.AdamW([
        {"params": [model.embedding.weight], "weight_decay": embedding_decay},
        {"params": [p for p in model.parameters() if p is not model.embedding.weight],
         "weight_decay": weight_decay},
    ], lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    history = []
    for _ in range(epochs):
        model.train()
        total, count = 0.0, 0
        for ids, labels in train_loader:
            ids, labels = ids.to(device), labels.to(device)
            replace = (ids != pad_id) & (torch.rand(ids.shape, device=device) < 0.1)
            opt.zero_grad(set_to_none=True)
            logits = model(ids.masked_fill(replace, unk_id))
            loss = nn.functional.cross_entropy(logits, labels, label_smoothing=0.1)
            loss.backward()
            opt.step()
            total += loss.item() * len(ids)
            count += len(ids)
        if not count:
            raise ValueError("Empty training data")
        history.append(total / count)
        schedule.step()
    model.eval()
    return history
