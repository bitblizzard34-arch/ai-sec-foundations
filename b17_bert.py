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
