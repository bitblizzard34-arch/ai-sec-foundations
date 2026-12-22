"""B06 · LSTM 文本生成"""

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
    for step in range(length):
        probabilities = (model.fc(hidden[:, -1]) / temperature).softmax(-1)
        tokens = torch.multinomial(probabilities, 1)
        generated.append(idx_to_char[tokens.item()])
        if step + 1 < length:
            hidden, state = model.lstm(model.embedding(tokens), state)
    return prompt + "".join(generated)


def character_windows(text, vocabulary, length=100):
    """返回右移一字符的输入与目标窗口。"""
    indices = torch.tensor([vocabulary[c] for c in text], dtype=torch.long)
    windows = indices.unfold(0, length + 1, 1)
    return windows[:, :-1], windows[:, 1:]

def fit_text(model, train_text, valid_text, vocabulary, epochs=10, lr=0.001,
             batch_size=64, seed=42, length=100):
    """接受字符串或文本块列表，窗口不跨块，返回逐轮验证交叉熵并恢复最优参数。"""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    device = model.embedding.weight.device

    def batches(text, stride, size, shuffle):
        blocks = [text] if isinstance(text, str) else text
        parts = []
        for block in blocks:
            if len(block) > length:
                x, y = character_windows(block, vocabulary, length)
                parts.append(torch.utils.data.TensorDataset(x[::stride], y[::stride]))
        if not parts:
            raise ValueError("At least one text block must exceed the window length")
        data = torch.utils.data.ConcatDataset(parts)
        return torch.utils.data.DataLoader(
            data, batch_size=size, shuffle=shuffle,
            generator=torch.Generator().manual_seed(seed))

    train = batches(train_text, 25, batch_size, True)
    valid = batches(valid_text, 20, 64, False)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00025)
    history, best, weights = [], float("inf"), None
    for _ in range(epochs):
        model.train()
        for x, y in train:
            opt.zero_grad()
            features = nn.functional.dropout(model.embedding(x.to(device)), p=0.10)
            hidden, _ = model.lstm(features)
            logits = model.fc(nn.functional.dropout(hidden, p=0.20))
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), y.to(device).flatten())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        schedule.step()
        model.eval()
        total = count = 0
        with torch.no_grad():
            for x, y in valid:
                logits = model(x.to(device)).flatten(0, 1)
                total += nn.functional.cross_entropy(
                    logits, y.to(device).flatten(), reduction="sum").item()
                count += y.numel()
        history.append(total / count)
        if history[-1] < best:
            best = history[-1]
            weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if weights is None:
        raise FloatingPointError("No finite validation loss")
    model.load_state_dict(weights)
    return history
