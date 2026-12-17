"""表格型 Q-Learning。"""

import numpy as np


class QLearningAgent:

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
    ) -> None:
        self.num_states = int(num_states)
        self.num_actions = int(num_actions)

        self.learning_rate = float(learning_rate)
        self.discount_factor = float(discount_factor)

        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)

        self.q_table = np.zeros(
            (self.num_states, self.num_actions),
            dtype=np.float64,
        )

    def choose_action(self, state: int, training: bool = True) -> int:
        if training and np.random.random() < self.epsilon:
            return int(np.random.randint(self.num_actions))
        q_values = self.q_table[state]
        best_actions = np.flatnonzero(np.isclose(q_values, q_values.max()))
        return int(np.random.choice(best_actions))

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
    ) -> None:
        current_q = self.q_table[state, action]
        target_q = reward if done else reward + self.discount_factor * np.max(self.q_table[next_state])
        self.q_table[state, action] = current_q + self.learning_rate * (target_q - current_q)

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
