"""序列模式二分类。"""

from torch import nn

INPUT_SIZE, HIDDEN_SIZE, NUM_CLASSES = 1, 64, 2


class RNNClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.rnn = nn.RNN(INPUT_SIZE, HIDDEN_SIZE, batch_first=True)
        self.fc = nn.Linear(HIDDEN_SIZE, NUM_CLASSES)

    def forward(self, x):
        _, hidden = self.rnn(x)
        return self.fc(hidden[-1])
