#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Near-optimal treatment levels from the stochastic value iteration (XSR_value_iter_stoch.py samples).

Re-runs value iteration from the saved samples (as the solve step does), then in each state screens the 21 treatment
levels for the subset that contains the best one with confidence 1 - alpha. Screening procedure of Nelson, Swann,
Goldsman & Song (2001, Operations Research 49:950-963), valid with common random numbers:

    keep action a if  Qbar_a >= Qbar_b - W_ab  for every other action b,
    W_ab = t_{1 - alpha/(k-1), K-1} * S_ab / sqrt(K),   S_ab = SD over samples of the paired difference Q_a - Q_b

(k = 21 actions, K samples per state-action pair). The value of the next state is the converged value function,
treated as fixed (plug-in).

Writes, per state: best action (highest mean), the near-optimal set (its lowest and highest level, size, and the
levels themselves) and the least-treatment action in the set (the stewardship tie-break).

Usage:
    python stoch_near_optimal.py --fit_cost 0.2 --fit_benefit 0.8 --samples 300 --sample_dir <stoch_samples_... folder>
Output: policies/value_iter_stoch_near_optimal_fc=..._fb=..._gamma=..._dt=5_K=..._alpha=0.05.csv
"""
import argparse, glob, os
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser()
parser.add_argument("--fit_cost", type=float, required=True)
parser.add_argument("--fit_benefit", type=float, required=True)
parser.add_argument("--samples", type=int, required=True)
parser.add_argument("--gamma", type=float, default=0.8)
parser.add_argument("--alpha", type=float, default=0.05, help="1 - confidence that the set contains the best action")
parser.add_argument("--sample_dir", type=str, required=True)
parser.add_argument("--out_dir", type=str, default=os.path.join(HERE, 'policies'))
args = parser.parse_args()

# Same grid as XSR_value_iter_stoch.py
x_states = np.round(np.arange(0.30, 0.601, 0.05), 6)
r_states = np.array([0.0, 0.001, 0.002, 0.005, 0.01, 0.02] + list(np.round(np.arange(0.05, 0.951, 0.05), 6))
                    + [0.98, 0.99, 0.995, 0.998, 0.999, 1.0])
action_space = np.round(np.linspace(0., 1., 21), 6)
states = [(x, r) for x in x_states for r in r_states]
n_s, n_a, n_r, K = len(states), len(action_space), len(r_states), args.samples

def grid_neighbours(grid, values):
    v = np.clip(values, grid[0], grid[-1])
    idx = np.clip(np.searchsorted(grid, v, side='right') - 1, 0, len(grid) - 2)
    return idx, (v - grid[idx]) / (grid[idx + 1] - grid[idx])

# Value iteration from the samples (as in the solve step of XSR_value_iter_stoch.py)
files = sorted(glob.glob(os.path.join(args.sample_dir, 'samples_task*_of*.npy')))
data = np.vstack([np.load(f) for f in files])
assert len(data) == n_s * n_a * K, f'expected {n_s * n_a * K} samples, found {len(data)}'
data = data[np.lexsort((data[:, 2], data[:, 1], data[:, 0]))]
reward = data[:, 3].reshape(n_s, n_a, K)
x_next = data[:, 4].reshape(n_s, n_a, K)
r_next = np.nan_to_num(data[:, 5].reshape(n_s, n_a, K))
extinct = data[:, 6].reshape(n_s, n_a, K).astype(bool)
i, wi = grid_neighbours(x_states, x_next)
j, wj = grid_neighbours(r_states, r_next)
V = np.zeros(n_s)
while True:
    V_next = ((1-wi)*(1-wj)*V[i*n_r + j] + wi*(1-wj)*V[(i+1)*n_r + j]
              + (1-wi)*wj*V[i*n_r + j+1] + wi*wj*V[(i+1)*n_r + j+1])
    Q_samples = reward + args.gamma * np.where(extinct, 1.0 / (1.0 - args.gamma), V_next)
    V_new = Q_samples.mean(axis=2).max(axis=1)
    delta = np.max(np.abs(V_new - V))
    V = V_new
    if delta < 1e-8:
        break
Q = Q_samples.mean(axis=2)
best = Q.argmax(axis=1)

# Screening (Nelson et al. 2001): pairwise paired-difference thresholds
t = stats.t.ppf(1 - args.alpha / (n_a - 1), K - 1)
keep = np.ones((n_s, n_a), dtype=bool)
for a in range(n_a):
    d = Q_samples[:, a:a+1, :] - Q_samples # (state, b, sample): Q_a - Q_b
    W = t * d.std(axis=2, ddof=1) / np.sqrt(K)
    ok = d.mean(axis=2) >= -W
    ok[:, a] = True
    keep[:, a] = ok.all(axis=1)
assert keep[np.arange(n_s), best].all() # the best action always survives its own screen

least = np.array([np.flatnonzero(k).min() for k in keep])
df = pd.DataFrame({'x_state': [s[0] for s in states], 'r_state': [s[1] for s in states],
                   'best_action': action_space[best], 'least_action': action_space[least],
                   'set_min': action_space[least], 'set_max': [action_space[np.flatnonzero(k).max()] for k in keep],
                   'n_near_optimal': keep.sum(axis=1),
                   'contiguous': [np.flatnonzero(k).ptp() + 1 == k.sum() for k in keep],
                   'near_optimal_set': [' '.join(f'{a:g}' for a in action_space[k]) for k in keep],
                   'value': V, 'value_least': Q[np.arange(n_s), least]})
os.makedirs(args.out_dir, exist_ok=True)
out = os.path.join(args.out_dir, f'value_iter_stoch_near_optimal_fc={args.fit_cost}_fb={args.fit_benefit}_gamma={args.gamma}'
                   f'_dt=5_K={K}_alpha={args.alpha}.csv')
df.to_csv(out, index=False)
print(f'fc={args.fit_cost} fb={args.fit_benefit} K={K}: median {np.median(df.n_near_optimal):.0f} near-optimal levels per state; '
      f'{(df.n_near_optimal == 1).mean():.0%} of states have a single clear best; '
      f'{(~df.contiguous).sum()} states with a non-contiguous set. Wrote {out}')
