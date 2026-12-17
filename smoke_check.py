"""检查 17 个实验模块的关键前向、数值和更新接口。"""

import math
from types import SimpleNamespace

import torch
from torch import nn
from PIL import Image

from b01_mlp import FeedForwardNN
from b02_activations import sigmoid, tanh, relu, leaky_relu
from b03_lenet import LeNet
from b04_object_detection import filter_predictions
from b05_rnn import RNNClassifier
from b06_lstm import LSTMTextGenerator, generate_text
import b07_dcgan as dcgan
import b08_gan_stability as gan
from b09_q_learning import QLearningAgent
from b10_dqn import DQN, ReplayMemory, optimize_model
from b11_gcn import GCN, normalize_adjacency, train_step
from b12_transformer import TransformerEncoder
from b13_attention import MultiHeadAttention
from b14_tensorboard import CNN, log_epoch
from b15_augmentation import build_comparison, training_transform
from b16_cnn_compare import AlexNetMini, VGGNetMini
from b17_bert import BertClassifier


def check_finite(tensor, shape):
    assert tuple(tensor.shape) == shape, tensor.shape
    assert tensor.isfinite().all()


def check_gan(generator, discriminator, shape, method):
    real = torch.rand(4, 1, 28, 28).mul(2).sub(1)
    noise = torch.randn(shape)
    sample = generator(noise)
    check_finite(sample, (4, 1, 28, 28))
    assert sample.abs().max() <= 1
    optimizer_g = torch.optim.Adam(generator.parameters())
    optimizer_d = torch.optim.Adam(discriminator.parameters())
    result = gan.adversarial_step(
        generator, discriminator, real, noise, (optimizer_g, optimizer_d), method
    )
    assert all(math.isfinite(loss) for loss in result)


class RecordingWriter:
    def __init__(self):
        self.tags = set()

    def add_scalar(self, tag, *args):
        self.tags.add(tag)

    add_histogram = add_scalar
    add_images = add_scalar


class ToyBackbone(nn.Module):
    config = SimpleNamespace(hidden_size=16)

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(32, self.config.hidden_size)

    def forward(self, input_ids, attention_mask):
        masked = self.embedding(input_ids) * attention_mask.unsqueeze(-1)
        pooled = masked.sum(1) / attention_mask.sum(1, keepdim=True).clamp_min(1)
        return SimpleNamespace(pooler_output=pooled)


def main():
    torch.manual_seed(42)
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    images = torch.rand(4, 1, 28, 28)

    check_finite(FeedForwardNN()(torch.randn(4, 4)), (4, 3))
    x = torch.linspace(-30, 30, 401, requires_grad=True)
    for fn, reference in (
        (sigmoid, torch.sigmoid), (tanh, torch.tanh),
        (relu, nn.functional.relu), (leaky_relu, nn.functional.leaky_relu),
    ):
        y, expected = fn(x), reference(x)
        torch.testing.assert_close(y, expected)
        torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0],
                                   torch.autograd.grad(expected.sum(), x)[0])
    check_finite(LeNet()(images), (4, 10))

    detections = filter_predictions({
        "boxes": torch.tensor([[0., 0., 10., 10.], [0., 0., 5., 5.]]),
        "scores": torch.tensor([0.85, 0.3]),
        "labels": torch.tensor([2, 1]),
    })
    assert len(detections) == 1 and detections[0]["label_id"] == 2
    check_finite(RNNClassifier()(torch.randn(4, 10, 1)), (4, 2))
    lstm = LSTMTextGenerator(8)
    check_finite(lstm(torch.zeros(4, 5, dtype=torch.long)), (4, 5, 8))
    assert len(generate_text(lstm, "a", {c: i for i, c in enumerate("abcdefgh")},
                             length=4)) == 5

    check_gan(dcgan.Generator(), dcgan.Discriminator(), (4, 100, 1, 1), "vanilla")
    for method in ("vanilla", "smoothing", "gp"):
        check_gan(gan.Generator(), gan.Discriminator(), (4, 100), method)
    check_finite(gan.warm_start(images.mul(2).sub(1), epochs=1).eval()(
        torch.randn(4, 100)), (4, 1, 28, 28))

    agent = QLearningAgent(2, 2, learning_rate=1.0)
    agent.update(0, 1, 3, 1, done=True)
    assert agent.choose_action(0, training=False) == 1 and agent.q_table[0, 1] == 3
    memory = ReplayMemory(64)
    for i in range(8):
        state = torch.randn(4).numpy()
        memory.push(state, i % 2, 1., state, i == 0)
    policy, target = DQN(4, 2), DQN(4, 2)
    assert math.isfinite(optimize_model(
        memory, policy, target, torch.optim.Adam(policy.parameters()), batch_size=8
    ))

    graph = GCN(6, 8, 3)
    adj = normalize_adjacency(torch.ones(4, 4) - torch.eye(4))
    assert math.isfinite(train_step(
        graph, torch.optim.Adam(graph.parameters()), torch.randn(4, 6), adj,
        torch.tensor([0, 1, 2, -1]), torch.tensor([True, True, True, False])
    ))
    ids = torch.randint(0, 32, (4, 10))
    check_finite(TransformerEncoder(32)(ids), (4, 4))
    hidden, attention = MultiHeadAttention(128, 4)(torch.randn(4, 10, 128))
    check_finite(hidden, (4, 10, 128))
    check_finite(attention, (4, 4, 10, 10))
    torch.testing.assert_close(attention.sum(-1), torch.ones(4, 4, 10))

    cnn = CNN()
    check_finite(cnn(images), (4, 10))
    writer = RecordingWriter()
    log_epoch(writer, 0, cnn, 0.1, 0.98, images)
    assert {"Train/Loss", "Eval/Accuracy", "MNIST/Samples"} <= writer.tags
    for name, model in build_comparison().items():
        image = training_transform(name == "augmented")(Image.new("L", (28, 28)))
        check_finite(model(image.unsqueeze(0)), (1, 10))
    for model in (LeNet(), AlexNetMini(), VGGNetMini()):
        check_finite(model.eval()(images), (4, 10))
    check_finite(BertClassifier(ToyBackbone())(ids, torch.ones_like(ids)), (4, 4))
    print("B01-B17 smoke checks passed.")


if __name__ == "__main__":
    main()
