"""Benchmarks the outreach policies on the same simulated borrowers.

Every policy sees the same borrower sequence and the same response randomness for a given
seed (common random numbers), so differences come from the policy, not from luck.

    python -m collections_lab.run                     # 10 seeds x 20,000 borrowers
    python -m collections_lab.run --sweep             # also sweep LinUCB alpha and TS scale
"""
import argparse
import json
import os
import time

import numpy as np
from scipy import stats

from collections_lab.policies import POLICIES, LinearThompson, LinUCB
from collections_lab.simulator import CHANNELS, BorrowerSimulator

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def run_policy(make_policy, seed, n_rounds):
    """Returns per-round net reward, expected-reward regret, and chosen arms."""
    borrowers = BorrowerSimulator(seed)          # borrower stream
    outcomes = BorrowerSimulator(seed + 10_000)  # response draws, shared across policies
    policy = make_policy(np.random.default_rng(seed + 20_000))
    rewards, regret, arms = np.zeros(n_rounds), np.zeros(n_rounds), np.zeros(n_rounds, dtype=int)
    for t in range(n_rounds):
        b = borrowers.sample()
        arm = policy.select(b.x, b.balance)
        # draw every channel's outcome so the stream does not depend on the chosen arm
        outcome = [outcomes.contact(b, k) for k in range(len(CHANNELS))][arm]
        policy.update(b.x, b.balance, arm, outcome)
        exp = BorrowerSimulator.expected_reward(b)
        rewards[t], regret[t], arms[t] = outcome, exp.max() - exp[arm], arm
    return rewards, regret, arms


def ci(values):
    v = np.asarray(values, dtype=float)
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return {"mean": float(v.mean()), "lo": float(v.mean() - half), "hi": float(v.mean() + half)}


def oracle_and_fixed(seed, n_rounds):
    borrowers = BorrowerSimulator(seed)
    oracle, fixed = 0.0, np.zeros(len(CHANNELS))
    for _ in range(n_rounds):
        exp = BorrowerSimulator.expected_reward(borrowers.sample())
        oracle += exp.max()
        fixed += exp
    return oracle, fixed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--rounds", type=int, default=20_000)
    p.add_argument("--sweep", action="store_true")
    args = p.parse_args()
    seeds = list(range(args.seeds))

    makers = {name: (lambda rng, cls=cls: cls(len(CHANNELS), rng)) for name, cls in POLICIES.items()}
    results = {name: [] for name in makers}
    t0 = time.time()
    for s in seeds:
        oracle, fixed = oracle_and_fixed(s, args.rounds)
        for name, make in makers.items():
            r, reg, arms = run_policy(make, s, args.rounds)
            results[name].append({
                "net_recovery": float(r.sum()),
                "regret": float(reg.sum()),
                "pct_of_oracle": float(100 * (oracle - reg.sum()) / oracle),
                "late_regret_per_round": float(reg[-2000:].mean()),
                "arm_share": np.bincount(arms, minlength=len(CHANNELS)).tolist(),
                "best_fixed_channel": CHANNELS[int(fixed.argmax())],
                "best_fixed_pct_of_oracle": float(100 * fixed.max() / oracle),
            })
        print(f"seed {s} done ({time.time() - t0:.0f}s)", flush=True)

    rand = np.array([x["net_recovery"] for x in results["random"]])
    eg = np.array([x["net_recovery"] for x in results["epsilon_greedy"]])
    summary = {"config": vars(args), "policies": {}}
    for name, rows in results.items():
        nr = np.array([x["net_recovery"] for x in rows])
        summary["policies"][name] = {
            "net_recovery_inr": ci(nr),
            "pct_of_oracle": ci([x["pct_of_oracle"] for x in rows]),
            "uplift_vs_random_pct": ci(100 * (nr / rand - 1)),
            "uplift_vs_epsilon_greedy_pct": ci(100 * (nr / eg - 1)),
            "late_regret_per_round": ci([x["late_regret_per_round"] for x in rows]),
            "paired_p_vs_epsilon_greedy": float(stats.ttest_rel(nr, eg).pvalue) if name != "epsilon_greedy" else None,
            "arm_share": np.mean([x["arm_share"] for x in rows], axis=0).tolist(),
        }
    summary["best_fixed_channel"] = results["random"][0]["best_fixed_channel"]
    summary["best_fixed_pct_of_oracle"] = ci([x["best_fixed_pct_of_oracle"] for x in results["random"]])

    if args.sweep:
        sweep = {}
        for label, cls, key, values in [("linucb_alpha", LinUCB, "alpha", [0.0, 0.01, 0.05, 0.2, 1.0]),
                                        ("thompson_v", LinearThompson, "v", [0.01, 0.05, 0.2, 1.0])]:
            sweep[label] = {}
            for v in values:
                pct = []
                for s in seeds[:5]:
                    oracle, _ = oracle_and_fixed(s, args.rounds)
                    _, reg, _ = run_policy(lambda rng, v=v: cls(len(CHANNELS), rng, **{key: v}), s, args.rounds)
                    pct.append(100 * (oracle - reg.sum()) / oracle)
                sweep[label][str(v)] = ci(pct)
                print(f"{label}={v}: {np.mean(pct):.2f}% of oracle", flush=True)
        summary["sweep"] = sweep

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "benchmark.json"), "w") as f:
        json.dump(summary, f, indent=2)
    for name, s in summary["policies"].items():
        print(f"{name:15s} {s['pct_of_oracle']['mean']:6.2f}% of oracle  "
              f"uplift vs random {s['uplift_vs_random_pct']['mean']:7.1f}%  "
              f"vs eps-greedy {s['uplift_vs_epsilon_greedy_pct']['mean']:6.1f}%  arms {np.round(s['arm_share']).astype(int)}")
    print("best fixed channel:", summary["best_fixed_channel"], f"{summary['best_fixed_pct_of_oracle']['mean']:.2f}% of oracle")


if __name__ == "__main__":
    main()
