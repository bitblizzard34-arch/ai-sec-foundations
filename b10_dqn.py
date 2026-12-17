"""经验回放与目标网络。"""

from collections import deque
import random

import numpy as np
import torch
from torch import nn


class DQN(nn.Module):

    def __init__(self, state_dim, action_dim):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(state_dim, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, action_dim)

        )

    def forward(self, x):

        return self.network(x)


class ReplayMemory:

    def __init__(self, capacity):

        self.memory = deque(
            maxlen=capacity
        )

    def push(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        self.memory.append(
            (
                state,
                action,
                reward,
                next_state,
                done
            )
        )

    def sample(self, batch_size):

        batch = random.sample(
            self.memory,
            batch_size
        )

        state, action, reward, next_state, done = zip(*batch)

        return (
            np.array(state),
            np.array(action),
            np.array(reward),
            np.array(next_state),
            np.array(done)
        )

    def __len__(self):

        return len(self.memory)


def optimize_model(memory, policy, target, optimizer, batch_size=64, gamma=0.99):
    if len(memory) < batch_size:
        return None
    state, action, reward, next_state, terminal = memory.sample(batch_size)
    device = next(policy.parameters()).device
    state = torch.as_tensor(state, dtype=torch.float32, device=device)
    next_state = torch.as_tensor(next_state, dtype=torch.float32, device=device)
    action = torch.as_tensor(action, dtype=torch.long, device=device)
    reward = torch.as_tensor(reward, dtype=torch.float32, device=device)
    terminal = torch.as_tensor(terminal, dtype=torch.bool, device=device)
    current = policy(state).gather(1, action[:, None]).squeeze(1)
    with torch.no_grad():
        expected = reward + gamma * target(next_state).amax(1) * (~terminal)
    loss = nn.functional.mse_loss(current, expected)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


def train_cartpole(episodes=180, seed=42):
    import math
    import gymnasium as gym

    random.seed(seed)
    torch.manual_seed(seed)
    env = gym.make("CartPole-v1")
    policy, target = DQN(4, 2), DQN(4, 2)
    target.load_state_dict(policy.state_dict())
    target.eval()
    memory = ReplayMemory(10_000)
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.001)
    steps = 0
    rewards = []
    try:
        for episode in range(episodes):
            state, _ = env.reset(seed=seed + episode)
            total = 0.0
            while True:
                epsilon = 0.05 + 0.95 * math.exp(-steps / 200)
                with torch.no_grad():
                    action = (random.randrange(2) if random.random() < epsilon
                              else int(policy(torch.from_numpy(state)).argmax()))
                next_state, reward, terminal, truncated, _ = env.step(action)
                memory.push(state, action, reward, next_state, terminal)
                optimize_model(memory, policy, target, optimizer)
                state = next_state
                steps += 1
                total += reward
                if terminal or truncated:
                    break
            if (episode + 1) % 10 == 0:
                target.load_state_dict(policy.state_dict())
            rewards.append(total)
    finally:
        env.close()
    return policy, rewards
