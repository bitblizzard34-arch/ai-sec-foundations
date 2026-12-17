"""字符级语言模型。"""

import torch
from torch import nn

EMBED_SIZE, HIDDEN_SIZE = 64, 128


class LSTMTextGenerator(nn.Module):

    def __init__(self, vocab_size: int, embed_size: int = EMBED_SIZE,
                 hidden_size: int = HIDDEN_SIZE):
        super().__init__()
        self.vocab_size = vocab_size

        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        output, _ = self.lstm(self.embedding(x))
        return self.fc(output)


@torch.inference_mode()
def generate_text(model, prompt, char_to_idx, length=200, temperature=0.8):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    idx_to_char = {index: char for char, index in char_to_idx.items()}
    indices = [char_to_idx[char] for char in prompt if char in char_to_idx]
    if not indices:
        indices = [char_to_idx.get("\n", 0)]
    device = model.embedding.weight.device
    tokens = torch.tensor([indices], device=device)
    model.eval()
    hidden, state = model.lstm(model.embedding(tokens))
    generated = []
    for _ in range(length):
        probabilities = (model.fc(hidden[:, -1]) / temperature).softmax(-1)
        tokens = torch.multinomial(probabilities, 1)
        generated.append(idx_to_char[tokens.item()])
        hidden, state = model.lstm(model.embedding(tokens), state)
    return prompt + "".join(generated)


def character_windows(text, vocabulary, length=100):
    """返回右移一字符的输入与目标窗口。"""
    indices = torch.tensor([vocabulary[c] for c in text], dtype=torch.long)
    windows = indices.unfold(0, length + 1, 1)
    return windows[:, :-1], windows[:, 1:]
