"""Off-policy evaluation: estimate a new outreach policy's value from logs of an old one.

Setup, repeated per seed:
1. Train a contextual policy (LinUCB) on one stream of borrowers, then freeze it as the
   *target* (greedy on its learned model, no further learning).
2. Run a different *logging* policy (epsilon-greedy, epsilon = 0.3) on a fresh stream and
   record context, chosen channel, its propensity (probability of that choice) and reward.
   This plays the role of last quarter's real campaign data.
3. Estimate the target's average net recovery per borrower from the log alone with:
   - DM   direct method: fit a reward model on the log, average its prediction for the target's choice
   - IPS  inverse propensity scoring: reweight logged rewards where log and target agree
   - SNIPS self-normalised IPS
   - DR   doubly robust: DM plus an IPS correction of the reward model's error
4. Compare with the target's true value, computed from the simulator's hidden expected rewards
   on the same borrowers.

    python -m collections_lab.ope
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

from collections_lab.policies import EpsilonGreedy, LinUCB, _LinearArms
from collections_lab.simulator import CHANNELS, CONTACT_COST, BorrowerSimulator

K = len(CHANNELS)
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def train_target(seed, n_rounds=20_000):
    """Learns LinUCB online, then returns a frozen greedy policy x, balance -> arm."""
    sim, outcomes = BorrowerSimulator(seed + 50_000), BorrowerSimulator(seed + 60_000)
    pol = LinUCB(K, np.random.default_rng(seed))
    for _ in range(n_rounds):
        b = sim.sample()
        arm = pol.select(b.x, b.balance)
        pol.update(b.x, b.balance, arm, [outcomes.contact(b, k) for k in range(K)][arm])
    theta = pol.theta().copy()
    return lambda x, balance: int(((theta @ x) * balance - CONTACT_COST).argmax())


def log_data(seed, n_rounds, epsilon):
    """Runs epsilon-greedy and records (borrower, arm, propensity, reward)."""
    sim, outcomes = BorrowerSimulator(seed), BorrowerSimulator(seed + 10_000)
    pol = EpsilonGreedy(K, np.random.default_rng(seed + 20_000), epsilon=epsilon)
    log = []
    for _ in range(n_rounds):
        b = sim.sample()
        if pol.count.min() == 0:
            probs = np.full(K, 1.0 / K)
        else:
            probs = np.full(K, epsilon / K)
            probs[int(pol.mean.argmax())] += 1 - epsilon
        arm = pol.select(b.x, b.balance)
        reward = [outcomes.contact(b, k) for k in range(K)][arm]
        pol.update(b.x, b.balance, arm, reward)
        log.append((b, arm, probs[arm], reward))
    return log


def reward_model(log):
    """Ridge model per channel fit on the log (same form the policies use)."""
    m = _LinearArms(K)
    for b, arm, _, r in log:
        m.update(b.x, b.balance, arm, r)
    theta = m.theta()
    return lambda b: (theta @ b.x) * b.balance - CONTACT_COST


def estimate(log, target):
    model = reward_model(log)
    dm, ips_terms, w_list, dr = [], [], [], []
    for b, arm, p, r in log:
        a_t = target(b.x, b.balance)
        pred = model(b)
        w = float(a_t == arm) / p
        dm.append(pred[a_t])
        ips_terms.append(w * r)
        w_list.append(w)
        dr.append(pred[a_t] + w * (r - pred[arm]))
    return {
        "DM": float(np.mean(dm)),
        "IPS": float(np.mean(ips_terms)),
        "SNIPS": float(np.sum(ips_terms) / np.sum(w_list)),
        "DR": float(np.mean(dr)),
    }


def true_value(log, target):
    return float(np.mean([BorrowerSimulator.expected_reward(b)[target(b.x, b.balance)] for b, _, _, _ in log]))


def ci(v):
    v = np.asarray(v, dtype=float)
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return {"mean": float(v.mean()), "lo": float(v.mean() - half), "hi": float(v.mean() + half)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--log-sizes", type=int, nargs="+", default=[1000, 5000, 20000])
    p.add_argument("--epsilon", type=float, default=0.3)
    args = p.parse_args()

    rows = []
    for s in range(args.seeds):
        target = train_target(s)
        full_log = log_data(s, max(args.log_sizes), args.epsilon)
        logging_value = float(np.mean([r for _, _, _, r in full_log]))
        for n in args.log_sizes:
            log = full_log[:n]
            truth = true_value(log, target)
            est = estimate(log, target)
            rows.append({"seed": s, "n": n, "truth": truth, "logging_value": logging_value,
                         **{f"{k}_err_pct": 100 * abs(v - truth) / abs(truth) for k, v in est.items()},
                         **{f"{k}_est": v for k, v in est.items()}})
        print(f"seed {s}: truth {truth:.1f} INR/borrower, logging policy earned {logging_value:.1f}, "
              + ", ".join(f"{k} err {rows[-1][k + '_err_pct']:.1f}%" for k in ("DM", "IPS", "SNIPS", "DR")), flush=True)

    summary = {"config": vars(args), "by_log_size": {}}
    for n in args.log_sizes:
        sub = [r for r in rows if r["n"] == n]
        summary["by_log_size"][str(n)] = {k: ci([r[f"{k}_err_pct"] for r in sub]) for k in ("DM", "IPS", "SNIPS", "DR")}
    sub = [r for r in rows if r["n"] == max(args.log_sizes)]
    summary["target_true_value"] = ci([r["truth"] for r in sub])
    summary["logging_policy_value"] = ci([r["logging_value"] for r in sub])
    summary["rows"] = rows
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "ope.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\nabsolute error vs true value (% , mean over seeds)")
    print("log size " + "".join(f"{k:>16s}" for k in ("DM", "IPS", "SNIPS", "DR")))
    for n, d in summary["by_log_size"].items():
        print(f"{n:>8s} " + "".join(f"{d[k]['mean']:9.2f} ({d[k]['lo']:.1f}-{d[k]['hi']:.1f})" for k in ("DM", "IPS", "SNIPS", "DR")))


if __name__ == "__main__":
    main()
