"""CNN 分类器及 TensorBoard 日志。"""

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
