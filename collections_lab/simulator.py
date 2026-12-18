"""Simulated borrowers for a debt-collection outreach problem.

Each round one overdue borrower arrives with a feature vector. The policy picks one of
three channels (SMS, email, call). The borrower responds with a channel-specific,
feature-dependent probability that the policy never sees, and a response recovers part
of the overdue balance. Reward = amount recovered minus the channel's contact cost.

Ground truth differs by segment on purpose: calls work best for large, recently overdue
balances, SMS for small balances of younger borrowers, email for long-tenure customers.
No single channel is best for everyone, which is what makes the problem contextual.
"""
from dataclasses import dataclass

import numpy as np

CHANNELS = ["sms", "email", "call"]
CONTACT_COST = np.array([4.0, 1.0, 45.0])  # INR per attempt

FEATURES = [
    "bias",
    "log_balance",      # log of overdue balance, standardised
    "days_past_due",    # standardised
    "age",              # standardised
    "tenure",           # years as a customer, standardised
    "prior_response",   # responded to outreach before (0/1)
    "digital_active",   # used the app in the last 30 days (0/1)
]
D = len(FEATURES)

# Hidden logit weights per channel (rows follow FEATURES order).
TRUE_W = np.array([
    #  bias  bal   dpd   age   ten   prior digital
    [-1.6, -0.6, -0.4, -0.7,  0.0,  0.9,  0.8],   # sms
    [-2.2, -0.2, -0.3,  0.3,  0.9,  0.6,  0.5],   # email
    [-1.1,  0.9, -0.9,  0.2,  0.1,  0.8, -0.2],   # call
])


@dataclass
class Borrower:
    x: np.ndarray        # features, shape (D,)
    balance: float       # overdue amount in INR


class BorrowerSimulator:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def sample(self) -> Borrower:
        r = self.rng
        log_bal = r.normal(0, 1)
        balance = float(np.exp(8.5 + 0.8 * log_bal))  # median about 4,900 INR
        x = np.array([
            1.0,
            log_bal,
            r.normal(0, 1),
            r.normal(0, 1),
            r.normal(0, 1),
            float(r.random() < 0.35),
            float(r.random() < 0.55),
        ])
        return Borrower(x=x, balance=balance)

    @staticmethod
    def response_prob(b: Borrower) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(TRUE_W @ b.x)))

    @staticmethod
    def expected_reward(b: Borrower) -> np.ndarray:
        """Expected net recovery per channel; used only for the oracle and regret."""
        return BorrowerSimulator.response_prob(b) * 0.30 * b.balance - CONTACT_COST

    def contact(self, b: Borrower, arm: int) -> float:
        responded = self.rng.random() < self.response_prob(b)[arm]
        recovered = 0.0
        if responded:
            # a response pays back 10-50% of the balance (mean 30%)
            recovered = b.balance * self.rng.uniform(0.10, 0.50)
        return recovered - CONTACT_COST[arm]
