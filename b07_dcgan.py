"""28×28 卷积生成对抗网络。"""

from torch import nn

NOISE_DIM = 100


class Generator(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(NOISE_DIM, 256, 7), nn.BatchNorm2d(256), nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 1, 3, 1, 1), nn.Tanh())

    def forward(self, x):
        return self.net(x)


class Discriminator(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 1, 7), nn.Sigmoid())

    def forward(self, x):
        return self.net(x).view(-1)

def dcgan_step(generator, discriminator, real, noise, optimizers):
    """先更新判别器，再用同一批生成图更新生成器。返回 D、G 损失。"""
    opt_g, opt_d = optimizers
    bce = nn.BCELoss()
    real_target = real.new_ones(real.size(0))
    fake_target = real.new_zeros(real.size(0))
    opt_d.zero_grad()
    fake = generator(noise)
    loss_d = bce(discriminator(real), real_target) + bce(discriminator(fake.detach()), fake_target)
    loss_d.backward()
    opt_d.step()

    discriminator.requires_grad_(False)
    try:
        opt_g.zero_grad()
        loss_g = bce(discriminator(fake), real_target)
        loss_g.backward()
        opt_g.step()
    finally:
        discriminator.requires_grad_(True)
    return loss_d.item(), loss_g.item()
