"""全连接 GAN 与梯度惩罚。"""

import torch
from torch import nn

LATENT_DIM, IMAGE_SIZE = 100, 28


class Generator(nn.Module):

    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(LATENT_DIM, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(True),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(True),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(True),
            nn.Linear(1024, IMAGE_SIZE * IMAGE_SIZE),
            nn.Tanh(),  # 输出映射到 [-1,1]
        )

    def forward(self, z):
        x = self.model(z)
        return x.view(z.size(0), 1, IMAGE_SIZE, IMAGE_SIZE)


class Discriminator(nn.Module):

    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(IMAGE_SIZE * IMAGE_SIZE, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid(),  # 输出真假概率 [0,1]
        )

    def forward(self, img):
        img = img.view(img.size(0), -1)
        return self.model(img)


def gradient_penalty(discriminator, real, fake, *, rng=None):
    mixing_shape = (real.shape[0],) + (1,) * (real.ndim - 1)
    alpha = torch.rand(mixing_shape, device=real.device, dtype=real.dtype, generator=rng)
    mixed = (alpha * real.detach() + (1 - alpha) * fake.detach()).requires_grad_()
    probability = discriminator(mixed)
    gradient, = torch.autograd.grad(probability.sum(), mixed, create_graph=True)
    return (gradient.flatten(1).norm(dim=1) - 1).square().mean()


def adversarial_step(generator, discriminator, real, noise, optimizers,
                     method="vanilla", penalty_weight=10.0, *, noise_rng=None, penalty_rng=None):
    """更新一批样本，支持卷积和全连接的生成器、判别器。"""
    if method not in {"vanilla", "smoothing", "gp"}:
        raise ValueError(f"Unknown strategy {method!r}")
    optimizer_g, optimizer_d = optimizers
    loss_fn = nn.BCELoss()
    fake = generator(noise)
    discriminator.requires_grad_(True)
    optimizer_d.zero_grad()
    score_real = discriminator(real)
    score_fake = discriminator(fake.detach())
    label = 0.9 if method == "smoothing" else 1.0
    loss_d = 0.5 * (
        loss_fn(score_real, torch.full_like(score_real, label))
        + loss_fn(score_fake, torch.zeros_like(score_fake))
    )
    if method == "gp":
        loss_d = loss_d + penalty_weight * gradient_penalty(discriminator, real, fake, rng=penalty_rng)
    loss_d.backward()
    optimizer_d.step()

    discriminator.requires_grad_(False)
    try:
        optimizer_g.zero_grad()
        fresh = torch.randn(noise.shape, device=noise.device, dtype=noise.dtype, generator=noise_rng)
        score = discriminator(generator(fresh))
        loss_g = loss_fn(score, torch.full_like(score, label))
        loss_g.backward()
        optimizer_g.step()
    finally:
        discriminator.requires_grad_(True)
    return float(loss_d.detach()), float(loss_g.detach())


@torch.no_grad()
def update_ema(average, current, parameter_rate=0.004, buffer_rate=0.02):
    for target, source in zip(average.parameters(), current.parameters()):
        target.lerp_(source, parameter_rate)
    for target, source in zip(average.buffers(), current.buffers()):
        if target.is_floating_point():
            target.lerp_(source, buffer_rate)
        else:
            target.copy_(source)


def warm_start(images, epochs=10, batch_size=256):
    """用 VAE 在同一份 MNIST 训练图上初始化全连接生成器。"""
    generator = Generator().to(images.device)
    encoder = nn.Sequential(
        nn.Flatten(), nn.Linear(784, 512), nn.BatchNorm1d(512), nn.LeakyReLU(0.2),
        nn.Linear(512, 256), nn.BatchNorm1d(256), nn.LeakyReLU(0.2),
        nn.Linear(256, 2 * LATENT_DIM),
    ).to(images.device)
    optimizer = torch.optim.Adam(
        [*generator.parameters(), *encoder.parameters()], lr=0.0015
    )
    for epoch in range(epochs):
        for batch in torch.randperm(len(images), device=images.device).split(batch_size):
            if len(batch) < 2:
                continue
            real = images[batch]
            mean, log_var = encoder(real).chunk(2, dim=1)
            log_var = log_var.clamp(-8, 5)
            latent = mean + torch.randn_like(mean) * (0.5 * log_var).exp()
            reconstruction = (generator(latent) - real).flatten(1).square().sum(1)
            kl = 0.5 * (mean.square() + log_var.exp() - log_var - 1).sum(1)
            loss = (reconstruction + min(1.0, 0.2 * (epoch + 2)) * kl).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return generator