import unittest

from collections_lab.ope import estimate, log_data, train_target, true_value


class TestOPE(unittest.TestCase):
    def test_doubly_robust_close_to_truth(self):
        target = train_target(0, n_rounds=3000)
        log = log_data(0, 5000, epsilon=0.3)
        truth = true_value(log, target)
        est = estimate(log, target)
        self.assertLess(abs(est["DR"] - truth) / abs(truth), 0.10)
        self.assertLess(abs(est["SNIPS"] - truth) / abs(truth), 0.10)


if __name__ == "__main__":
    unittest.main()
