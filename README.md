# Collections Lab

Which channel should a lender use to contact each overdue borrower: SMS, email or a call?
Calls recover the most but cost about 45x an email, and what works depends on the
borrower. Collections Lab treats this as a **contextual bandit**: each borrower is a
round, the borrower's features are the context, the channel is the action, and net
recovery (amount recovered minus contact cost) is the reward.

## What's here

- `collections_lab/simulator.py`: simulated borrowers with 7 features (balance, days
  past due, age, tenure, prior response, app activity). Each channel has a hidden,
  feature-dependent response model, so no single channel is best for everyone.
- `collections_lab/policies.py`: four policies:
  - **Random** channel
  - **Epsilon-greedy** (non-contextual: learns each channel's average reward)
  - **LinUCB** (Li et al., 2010): per-channel ridge regression plus an uncertainty bonus
  - **Linear Thompson Sampling**: samples weights from each channel's Gaussian posterior
- `collections_lab/run.py`: benchmark. Every policy sees the same borrowers and the same
  response draws per seed (common random numbers), so differences come from the policy.

## Results (10 seeds x 20,000 borrowers, mean and 95% CI)

"% of oracle" is net recovery as a share of what a policy that knew the true response
models would expect to recover.

| Policy | % of oracle | Net recovery vs epsilon-greedy |
|---|---|---|
| Random | 56.2 (55.9-56.5) | -31.9% |
| Epsilon-greedy | 82.1 (81.8-82.4) | - |
| Best single channel in hindsight (always call) | 85.2 (85.1-85.4) | - |
| **LinUCB** | **99.5 (99.4-99.6)** | **+21.4% (20.8-22.0)** |
| **Linear Thompson Sampling** | **99.4 (99.3-99.5)** | **+21.4% (20.8-22.0)** |

- Both contextual policies beat epsilon-greedy on every seed (paired t-test p < 1e-14).
- They split traffic across channels (about 47% SMS, 12% email, 40% call), while
  epsilon-greedy converges to calling almost everyone. Matching the channel to the
  borrower is where the gain comes from.
- By the last 2,000 borrowers, LinUCB's regret is about 1.3 INR per borrower, against
  185 for epsilon-greedy.

## Sensitivity (5 seeds)

| LinUCB alpha | 0 | 0.01 | 0.05 | 0.2 | 1.0 |
|---|---|---|---|---|---|
| % of oracle | 99.49 | 99.38 | 99.54 | 99.49 | 99.11 |

| Thompson scale v | 0.01 | 0.05 | 0.2 | 1.0 |
|---|---|---|---|---|
| % of oracle | 99.52 | 99.43 | 98.86 | 90.09 |

LinUCB is insensitive to its exploration bonus here, and even alpha = 0 (pure greedy)
does well: borrower features vary enough that the greedy policy explores naturally.
Thompson Sampling degrades when its posterior is scaled too wide (v = 1.0), because it
keeps paying for exploratory calls it no longer needs.

## Off-policy evaluation (`collections_lab/ope.py`)

A lender can't run every new policy live to see whether it works. Off-policy evaluation
estimates a new policy's value from data logged by the old one. Here the old policy is
epsilon-greedy (epsilon = 0.3, with its propensities logged), and the new policy is a
frozen LinUCB model trained on separate data. Four standard estimators score the new
policy from the log alone, and each estimate is compared with its true value from the
simulator.

Absolute error vs true value (%, mean and 95% CI over 10 seeds):

| Log size | Direct method | IPS | SNIPS | Doubly robust |
|---|---|---|---|---|
| 1,000 | 3.8 (1.5-6.1) | 9.1 (4.1-14.0) | 6.5 (3.0-10.0) | 5.6 (2.2-9.1) |
| 5,000 | 2.8 (1.7-4.0) | 2.4 (0.7-4.0) | 2.2 (1.5-2.8) | 2.5 (1.3-3.6) |
| 20,000 | 2.7 (1.7-3.6) | 2.0 (1.3-2.8) | **1.0 (0.4-1.6)** | **1.5 (0.8-2.3)** |

- With 20,000 logged borrowers, SNIPS and doubly robust estimate the new policy's value
  within about 1-1.5%, enough to see from old logs alone that it earns about 30% more per
  borrower than the logging policy.
- The direct method stalls near 2.7% error however much data it gets: its linear reward
  model can't fit the true logistic response, so its bias does not shrink. The IPS-based
  estimators are unbiased but noisy on small logs (9% error at 1,000 borrowers).
- Doubly robust sits between the two, which is the reason it is the usual default.

Run it: `python -m collections_lab.ope` (about 15 seconds).

## Limitations

The borrowers are simulated, and the true response model is logistic while the policies
fit linear models, so real data would be noisier and the oracle unknown. The off-policy
evaluation above also assumes logged propensities are exact, which real campaign logs
often lack.

## Run

```bash
pip install numpy scipy
python -m collections_lab.run            # about 40 seconds
python -m collections_lab.run --sweep    # adds the sensitivity tables, about 2.5 minutes
python -m unittest discover tests
```
