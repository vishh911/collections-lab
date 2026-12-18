import unittest

import numpy as np

from collections_lab.policies import POLICIES
from collections_lab.run import run_policy
from collections_lab.simulator import CHANNELS, BorrowerSimulator


class TestSimulator(unittest.TestCase):
    def test_same_seed_same_borrowers(self):
        a, b = BorrowerSimulator(3), BorrowerSimulator(3)
        for _ in range(5):
            np.testing.assert_array_equal(a.sample().x, b.sample().x)

    def test_no_single_channel_dominates(self):
        sim = BorrowerSimulator(0)
        best = [int(BorrowerSimulator.expected_reward(sim.sample()).argmax()) for _ in range(2000)]
        shares = np.bincount(best, minlength=len(CHANNELS)) / len(best)
        self.assertTrue((shares > 0.05).all(), shares)


class TestPolicies(unittest.TestCase):
    def test_contextual_beats_random(self):
        _, reg_rand, _ = run_policy(lambda rng: POLICIES["random"](3, rng), 0, 3000)
        _, reg_ucb, _ = run_policy(lambda rng: POLICIES["linucb"](3, rng), 0, 3000)
        self.assertLess(reg_ucb.sum(), 0.5 * reg_rand.sum())

    def test_policies_return_valid_arms(self):
        sim = BorrowerSimulator(1)
        for cls in POLICIES.values():
            pol = cls(3, np.random.default_rng(0))
            b = sim.sample()
            self.assertIn(pol.select(b.x, b.balance), range(3))


if __name__ == "__main__":
    unittest.main()
