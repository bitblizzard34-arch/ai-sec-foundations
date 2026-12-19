# AI-SEC 人工智能基础实验

本仓库整理了 [AI 安全教学实验平台](https://www.rgznaq.com/) 基础题库 B01–B17 的核心实现，覆盖分类、生成、强化学习、图学习与文本建模。每题对应一个 Python 模块。公开版使用独立的运行入口，保留与原实验一致的主要模型结构和计算步骤。

[阅读中文开源报告](OPEN_SOURCE_REPORT.md)

## 实验索引

| 题号 | 内容 | 实现 |
| --- | --- | --- |
| B01 | Iris 前馈网络 | [b01_mlp.py](b01_mlp.py) |
| B02 | Sigmoid、Tanh、ReLU 和 LeakyReLU | [b02_activations.py](b02_activations.py) |
| B03 | LeNet 手写数字识别 | [b03_lenet.py](b03_lenet.py) |
| B04 | Faster R-CNN 目标检测 | [b04_object_detection.py](b04_object_detection.py) |
| B05 | RNN 序列模式分类 | [b05_rnn.py](b05_rnn.py) |
| B06 | 字符级 LSTM 文本生成 | [b06_lstm.py](b06_lstm.py) |
| B07 | DCGAN 图像生成 | [b07_dcgan.py](b07_dcgan.py) |
| B08 | GAN 标签平滑与梯度惩罚 | [b08_gan_stability.py](b08_gan_stability.py) |
| B09 | 表格型 Q-Learning | [b09_q_learning.py](b09_q_learning.py) |
| B10 | CartPole DQN 与经验回放 | [b10_dqn.py](b10_dqn.py) |
| B11 | GCN 节点分类 | [b11_gcn.py](b11_gcn.py) |
| B12 | Transformer 编码器分类 | [b12_transformer.py](b12_transformer.py) |
| B13 | 多头注意力与权重矩阵 | [b13_attention.py](b13_attention.py) |
| B14 | CNN 与 TensorBoard 日志 | [b14_tensorboard.py](b14_tensorboard.py) |
| B15 | MNIST 仿射数据增强 | [b15_augmentation.py](b15_augmentation.py) |
| B16 | LeNet、AlexNetMini、VGGNetMini 对比 | [b16_cnn_compare.py](b16_cnn_compare.py) |
| B17 | BERT 新闻分类微调 | [b17_bert.py](b17_bert.py) |

## 快速检查

Python 3.10–3.12。建议用独立虚拟环境。

```bash
python -m pip install -r requirements.txt
python smoke_check.py
```

检查使用人工构造的数据，验证张量形状、激活值和梯度、注意力归一化、Bellman 更新、判别器梯度惩罚、文本生成和记录接口。运行时无需平台账号或私有题包。B04 的检查覆盖候选框筛选，B17 使用小型模拟骨干网络检验分类接口。完整推理与训练分别按下述方式进行。

## 运行示例

B04 使用自己的图片。首次运行从 torchvision 下载 COCO 预训练权重。

```bash
python b04_object_detection.py path/to/image.jpg --threshold 0.5
```

B06–B08 的[训练设置](OPEN_SOURCE_REPORT.md#生成模型的复现设置)和以下示例使用相同的接口。在仓库根目录运行，使用短文本和模拟图像检查训练流程。真实实验需要自行准备独立的训练与验证文本，以及归一化到 [-1, 1] 的灰度图像。

```python
import torch
import b06_lstm as text
import b07_dcgan as dc
import b08_gan_stability as gan

torch.manual_seed(42)
train, valid = "abc cab " * 40, "bac abc " * 20
vocab = {c: i for i, c in enumerate(sorted(set(train)))}
model = text.LSTMTextGenerator(len(vocab))
print(text.fit_text(model, train, valid, vocab, epochs=2))
print(text.generate_text(model, "ab", vocab, length=20))

real = torch.rand(4, 1, 28, 28) * 2 - 1
for method in ("dcgan", "vanilla", "smoothing", "gp"):
    torch.manual_seed(42)
    module = dc if method == "dcgan" else gan
    g, d = module.Generator(), module.Discriminator()
    opts = tuple(torch.optim.Adam(net.parameters(), lr=2e-4, betas=(0.5, 0.999))
                 for net in (g, d))
    rng = torch.Generator().manual_seed(43)
    if module is dc:
        z = torch.randn(4, 100, 1, 1, generator=rng)
        losses = dc.dcgan_step(g, d, real, z, opts)
    else:
        z = torch.randn(4, 100, generator=rng)
        losses = gan.adversarial_step(
            g, d, real, z, opts, method=method, noise_rng=rng,
            penalty_rng=torch.Generator().manual_seed(44))
    print(method, losses)  # 判别器损失、生成器损失
```

B10 在本地 Gymnasium 环境训练。每回合使用不同的确定性种子。

```bash
python -m pip install "gymnasium[classic-control]"
python -c "from b10_dqn import train_cartpole; _, rewards = train_cartpole(); print(rewards[-10:])"
```

B17 可以从 Hugging Face 加载 BERT，按新闻文本长度补齐并传递 attention mask。微调时将标签设为 (0) 到 (3)，使用交叉熵训练分类头和需要更新的骨干层。

```bash
python -m pip install "transformers>=4.40,<4.50"
python - <<'PY'
import torch
from transformers import AutoTokenizer
from b17_bert import BertClassifier, MODEL_NAME

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = BertClassifier.from_pretrained().eval()
batch = tokenizer(["The team won the final."], return_tensors="pt")
with torch.inference_mode():
    print(model(batch["input_ids"], batch["attention_mask"]).shape)
PY
```

公开版包含核心模型、部分训练与评估函数以及接口检查。完整复跑各题需要按开源报告准备数据、划分样本与配置训练入口。原平台题面、脚手架、数据包、正式测试样本、账号信息与训练权重未随仓库分发。官方评测需使用平台规定的提交文件和参数格式。

本仓库的自有代码采用 [MIT 许可](LICENSE)。第三方模型、软件和数据适用其各自的许可及使用条款。
