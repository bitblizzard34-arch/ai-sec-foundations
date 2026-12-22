"""使用相同 LeNet 对比 MNIST 原图与仿射增强。"""

from copy import deepcopy

from torchvision import transforms

from b03_lenet import LeNet


def training_transform(augment=False):
    steps = []
    if augment:
        steps.append(transforms.RandomAffine(
            degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)
        ))
    steps.extend([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    return transforms.Compose(steps)


def build_comparison():
    baseline = LeNet()
    return {"baseline": baseline, "augmented": deepcopy(baseline)}
