"""Outreach policies. Each exposes select(x, balance) -> arm and update(x, balance, arm, reward).

Rewards are in rupees and scale with the balance, so the contextual models learn the
reward per rupee of balance (reward / balance) and multiply back when choosing. This keeps
one linear model per channel well-conditioned across small and large accounts.
"""
import numpy as np

from collections_lab.simulator import CONTACT_COST, D


class RandomPolicy:
    name = "random"

    def __init__(self, n_arms, rng):
        self.n, self.rng = n_arms, rng

    def select(self, x, balance):
        return int(self.rng.integers(self.n))

    def update(self, x, balance, arm, reward):
        pass


class EpsilonGreedy:
    """Non-contextual baseline: tracks each channel's average reward, explores with prob epsilon."""
    name = "epsilon_greedy"

    def __init__(self, n_arms, rng, epsilon=0.1):
        self.rng, self.eps = rng, epsilon
        self.count = np.zeros(n_arms)
        self.mean = np.zeros(n_arms)

    def select(self, x, balance):
        if self.rng.random() < self.eps or self.count.min() == 0:
            return int(self.rng.integers(len(self.count)))
        return int(self.mean.argmax())

    def update(self, x, balance, arm, reward):
        self.count[arm] += 1
        self.mean[arm] += (reward - self.mean[arm]) / self.count[arm]


class _LinearArms:
    """Shared ridge-regression state: one (A, b) pair per channel, on reward per rupee."""

    def __init__(self, n_arms, reg=1.0):
        self.A = np.stack([reg * np.eye(D) for _ in range(n_arms)])
        self.b = np.zeros((n_arms, D))
        self.A_inv = np.linalg.inv(self.A)

    def update(self, x, balance, arm, reward):
        y = (reward + CONTACT_COST[arm]) / balance  # gross recovery per rupee of balance
        self.A[arm] += np.outer(x, x)
        self.b[arm] += y * x
        # Sherman-Morrison rank-one update of the inverse
        Ai = self.A_inv[arm]
        Ax = Ai @ x
        self.A_inv[arm] = Ai - np.outer(Ax, Ax) / (1.0 + x @ Ax)

    def theta(self):
        return np.einsum("kij,kj->ki", self.A_inv, self.b)


class LinUCB(_LinearArms):
    """Disjoint LinUCB (Li et al., 2010): optimistic estimate = mean + alpha * uncertainty."""
    name = "linucb"

    def __init__(self, n_arms, rng, alpha=0.05, reg=1.0):
        super().__init__(n_arms, reg)
        self.alpha = alpha

    def select(self, x, balance):
        mean = self.theta() @ x
        width = np.sqrt(np.einsum("i,kij,j->k", x, self.A_inv, x))
        ucb = (mean + self.alpha * width) * balance - CONTACT_COST
        return int(ucb.argmax())


class LinearThompson(_LinearArms):
    """Linear Thompson Sampling: sample weights from the Gaussian posterior, act greedily."""
    name = "thompson"

    def __init__(self, n_arms, rng, v=0.05, reg=1.0):
        super().__init__(n_arms, reg)
        self.rng, self.v = rng, v

    def select(self, x, balance):
        theta = self.theta()
        sampled = np.array([
            self.rng.multivariate_normal(theta[k], self.v ** 2 * self.A_inv[k]) for k in range(len(theta))
        ])
        return int(((sampled @ x) * balance - CONTACT_COST).argmax())


POLICIES = {p.name: p for p in (RandomPolicy, EpsilonGreedy, LinUCB, LinearThompson)}
