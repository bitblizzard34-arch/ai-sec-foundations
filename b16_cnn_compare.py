"""小型 CNN 结构比较。"""

from torch import nn

from b03_lenet import LeNet


class AlexNetMini(nn.Module):

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((3, 3)))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(1152, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, 10))

    def forward(self, x):
        return self.classifier(self.features(x))


class VGGNetMini(nn.Module):

    def __init__(self):
        super().__init__()
        blocks = []
        for c_in, c_out in [(1, 32), (32, 64), (64, 128)]:
            blocks.extend([nn.Conv2d(c_in, c_out, 3, padding=1), nn.ReLU(),
                           nn.Conv2d(c_out, c_out, 3, padding=1), nn.ReLU()])
            if c_out != 128:
                blocks.append(nn.MaxPool2d(2, 2))
        blocks.append(nn.AdaptiveAvgPool2d((3, 3)))
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(1152, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 10))

    def forward(self, x):
        return self.classifier(self.features(x))
