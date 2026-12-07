"""Полносвязная Q-сеть, выбор действий и обучение по опыту."""

from collections import deque

import numpy as np

from runner import ACTIONS, OBSERVATION_SIZE

HIDDEN = 48
GAMMA = 0.99
BATCH = 64
RETURN_STEPS = 6


class Network:
    """Два скрытых слоя ReLU и отдельный линейный выход на каждое действие."""

    def __init__(self, rng):
        sizes = (OBSERVATION_SIZE, HIDDEN, HIDDEN, len(ACTIONS))
        self.params = []
        # Масштаб He помогает сохранять полезный разброс значений после ReLU.
        for fan_in, fan_out in zip(sizes, sizes[1:]):
            weight = rng.normal(0, (2 / fan_in) ** 0.5, (fan_in, fan_out)).astype(np.float32)
            self.params.extend((weight, np.zeros(fan_out, dtype=np.float32)))
        # Adam хранит средние первого и второго моментов по каждому параметру.
        self.first = [np.zeros_like(p) for p in self.params]
        self.second = [np.zeros_like(p) for p in self.params]
        self.updates = 0

    def forward(self, x):
        w1, b1, w2, b2, w3, b3 = self.params
        # Две нелинейности позволяют учитывать сочетания типа, скорости и времени.
        h1 = np.maximum(x @ w1 + b1, 0)
        h2 = np.maximum(h1 @ w2 + b2, 0)
        return h1, h2, h2 @ w3 + b3

    def fit(self, x, actions, targets):
        h1, h2, predictions = self.forward(x)
        rows = np.arange(len(x))
        # Меняем прогноз для выполненного действия. Huber ограничивает большие градиенты.
        error = predictions[rows, actions] - targets
        grad_out = np.zeros_like(predictions)
        grad_out[rows, actions] = np.clip(error, -1, 1) / len(x)
        # Производная ReLU пропускает градиент только через положительные активации.
        grad_h2 = (grad_out @ self.params[4].T) * (h2 > 0)
        grad_h1 = (grad_h2 @ self.params[2].T) * (h1 > 0)
        gradients = (
            x.T @ grad_h1, grad_h1.sum(axis=0),
            h1.T @ grad_h2, grad_h2.sum(axis=0),
            h2.T @ grad_out, grad_out.sum(axis=0),
        )
        # Adam служит только для обучения. В файл модели уходят веса и смещения.
        self.updates += 1
        correction1 = 1 - 0.9 ** self.updates
        correction2 = 1 - 0.999 ** self.updates
        for param, first, second, grad in zip(self.params, self.first, self.second, gradients):
            first *= 0.9
            first += 0.1 * grad
            second *= 0.999
            second += 0.001 * grad ** 2
            param -= 0.00035 * (first / correction1) / (np.sqrt(second / correction2) + 1e-8)

    def copy_from(self, source):
        for target, trained in zip(self.params, source.params):
            target[:] = trained

    def save(self, path):
        # NPZ сохраняет только числовые массивы. Временный файл защищает старую модель.
        original = path.with_suffix(".tmp.npz")
        np.savez_compressed(original, *self.params)
        original.replace(path)

    def load(self, path):
        with np.load(path, allow_pickle=False) as data:
            values = [data[f"arr_{i}"] for i in range(len(self.params))]
            if any(a.shape != b.shape or not np.isfinite(a).all()
                   for a, b in zip(values, self.params)):
                raise ValueError("Форма или значения весов несовместимы с сетью.")
            for current, stored in zip(self.params, values):
                current[:] = stored

    def action(self, observation):
        x = np.asarray(observation, dtype=np.float32)
        # Индекс максимальной оценки соответствует порядку действий в runner.py.
        return int(self.forward(x)[2].argmax())


class Agent:
    """Собирает переходы и периодически обучает основную и обновляет целевую сеть."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.online = Network(self.rng)
        self.target = Network(self.rng)
        self.target.copy_from(self.online)
        self.history = deque(maxlen=40_000)
        self.pending = deque()
        self.steps = 0

    def choose(self, observation, epsilon):
        # С вероятностью epsilon изучаем случайное действие, иначе доверяем сети.
        if self.rng.random() < epsilon:
            return int(self.rng.integers(len(ACTIONS)))
        return self.online.action(observation)

    def learn(self, state, action, reward, next_state, crashed, episode_end):
        # Награды нескольких кадров быстрее связывают ранний прыжок с его итогом.
        self.pending.append((state, action, reward))
        if len(self.pending) == RETURN_STEPS or episode_end:
            while self.pending:
                first_state, first_action, _ = self.pending[0]
                total = sum(GAMMA ** i * row[2] for i, row in enumerate(self.pending))
                discount = 0.0 if crashed else GAMMA ** len(self.pending)
                self.history.append((first_state, first_action, total, next_state, discount))
                self.pending.popleft()
                if not episode_end:
                    break
        self.steps += 1
        if len(self.history) < 512 or self.steps % 2:
            return
        # Перемешанный пакет сочетает опыт разных эпизодов и типов препятствий.
        indices = self.rng.integers(len(self.history), size=BATCH)
        states, actions, rewards, successors, discounts = zip(*(self.history[i] for i in indices))
        x = np.asarray(states, dtype=np.float32)
        future = self.target.forward(np.asarray(successors, dtype=np.float32))[2].max(axis=1)
        # После столкновения будущая награда равна нулю. Иначе используем Q цели.
        targets = np.asarray(rewards, dtype=np.float32) + future * np.asarray(discounts, dtype=np.float32)
        self.online.fit(x, actions, targets)
        if self.online.updates % 250 == 0:
            self.target.copy_from(self.online)
