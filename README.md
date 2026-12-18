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

## Limitations

The borrowers are simulated, and the true response model is logistic while the policies
fit linear models, so real data would be noisier and the oracle unknown. A production
version would need off-policy evaluation on logged outreach data before going live.

## Run

```bash
pip install numpy scipy
python -m collections_lab.run            # about 40 seconds
python -m collections_lab.run --sweep    # adds the sensitivity tables, about 2.5 minutes
python -m unittest discover tests
```
