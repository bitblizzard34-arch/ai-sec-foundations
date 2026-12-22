"""BERT 池化输出连接四分类头。支持外部预训练权重及离线构造。"""

import torch
from torch import nn
from torch.utils.data import Dataset

MODEL_NAME = "google-bert/bert-base-uncased"


class BertClassifier(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.bert = backbone
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(backbone.config.hidden_size, 4)

    @classmethod
    def from_pretrained(cls, name=MODEL_NAME):
        from transformers import BertModel

        return cls(BertModel.from_pretrained(name))

    def forward(self, input_ids, attention_mask):
        pooled = self.bert(input_ids=input_ids, attention_mask=attention_mask).pooler_output
        return self.classifier(self.dropout(pooled))


class NewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts, self.labels = texts, labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        encoded = self.tokenizer(
            self.texts[index], truncation=True, padding="max_length",
            max_length=self.max_length, return_tensors="pt",
        )
        return (
            encoded["input_ids"].squeeze(0),
            encoded["attention_mask"].squeeze(0),
            torch.tensor(self.labels[index], dtype=torch.long),
        )


def finetune_epoch(model, train_loader, lr=3e-5, warmup_ratio=0.1, bf16=False):
    """执行一轮预热和余弦衰减。接收 NewsDataset 对应的 DataLoader。"""
    import math

    device = next(model.parameters()).device
    steps = len(train_loader)
    if not steps or not 0 <= warmup_ratio < 1:
        raise ValueError("Check loader size and warmup ratio")
    warmup = int(steps * warmup_ratio)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    total, count = 0.0, 0
    for step, (ids, mask, labels) in enumerate(train_loader):
        progress = max(0, step - warmup) / (steps - warmup)
        factor = (step + 1) / warmup if step < warmup else (1 + math.cos(math.pi * progress)) / 2
        opt.param_groups[0]["lr"] = lr * factor
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            logits = model(ids.to(device), mask.to(device))
            loss = nn.functional.cross_entropy(logits, labels.to(device))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += loss.item() * len(ids)
        count += len(ids)
    model.eval()
    return total / count
