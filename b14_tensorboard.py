"""B14 · CNN 训练与 TensorBoard 日志"""

import torch
from torch import nn


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def log_epoch(writer, epoch, model, train_loss, eval_accuracy, images):
    writer.add_scalar("Train/Loss", train_loss, epoch)
    writer.add_scalar("Eval/Accuracy", eval_accuracy, epoch)
    for name, parameter in model.named_parameters():
        writer.add_histogram(name, parameter.detach().cpu(), epoch)
    writer.add_images("MNIST/Samples", images[:16].detach().cpu().clamp(0, 1), epoch)


def image_transform(training=False):
    """输入 28×28 灰度 PIL 图片，仅训练时做随机仿射变换。"""
    from torchvision import transforms

    steps = []
    if training:
        steps.append(transforms.RandomAffine(
            degrees=10, translate=(2 / 28, 2 / 28), scale=(0.9, 1.1)))
    return transforms.Compose([*steps, transforms.ToTensor()])


def fit_cnn(train_loader, valid_loader, writer, epochs=100, lr=1e-3, device="cpu"):
    """对滑动平均模型做独立验证。writer 由调用者打开和关闭。"""
    from copy import deepcopy

    if epochs < 1:
        raise ValueError("Expected positive epochs")
    model = CNN().to(device)
    ema = deepcopy(model).requires_grad_(False).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, state = -1, None
    for epoch in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for images, labels in train_loader:
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(
                model(images.to(device)), labels.to(device), label_smoothing=0.05)
            loss.backward()
            opt.step()
            with torch.no_grad():
                for avg, param in zip(ema.parameters(), model.parameters()):
                    avg.lerp_(param, 0.0005)
            total += loss.item() * len(images)
            seen += len(images)
        if not seen:
            raise ValueError("Empty training data")
        schedule.step()
        correct, count = 0, 0
        with torch.inference_mode():
            for x, y in valid_loader:
                pred = ema(x.to(device)).argmax(1)
                correct += (pred == y.to(device)).sum().item()
                count += len(y)
        if not count:
            raise ValueError("Empty validation data")
        accuracy = correct / count
        log_epoch(writer, epoch, ema, total / seen, accuracy, images)
        if accuracy > best:
            best, state = accuracy, deepcopy(ema.state_dict())
    ema.load_state_dict(state)
    return ema, best
