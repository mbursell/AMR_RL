#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Does the learned agent sample more when it is more uncertain, and how does the cost of sampling change that?

Plotting surveillance against the entropy of the beliefs visited in evaluation is confounded
(beliefs are uncertain *because* the agent did not sample), so instead each trained policy is queried directly:

    1. Take belief means the policy actually visited in evaluation (testing_visited_beliefs.csv, t > 0)
    2. Build a sharp belief at each mean (point mass split between the two nearest rho grid values;
       visited beliefs are nearly this sharp, median normalized entropy ~0.02 at low cost)
    3. Spread it by applying the belief filter's drift step k times with no observations,
       i.e. exactly the belief the agent would hold after k steps without sampling (same mean, more uncertainty)
    4. Record the deterministic surveillance action at each k

Outputs (in --results_dir):
    surveil_vs_uncertainty_fc=<fc>_fb=<fb>.csv   per run x k: normalized entropy, surveillance, treatment
    surveil_vs_uncertainty_fc=<fc>_fb=<fb>.png/.pdf
        one panel per sampling cost: surveillance vs belief entropy (y-axis from 0, scaled per cost),
        mean and individual replicates, dashed line = median entropy of beliefs visited in evaluation

Usage:
    python plot_surveil_vs_uncertainty.py                               # fc=0.2, fb=0.8
    python plot_surveil_vs_uncertainty.py --fit_cost 0.8 --fit_benefit 0.2

@author: maddybursell
"""

# [Final_Manuscript] find the repo root (the folder holding Simulation/) and make its shared modules importable from any working directory
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while _d != _os.path.dirname(_d) and not _os.path.isdir(_os.path.join(_d, 'Simulation')): _d = _os.path.dirname(_d)
for _p in ('Simulation', 'Fixed_Treatment', 'RL/Model_2'): _sys.path.insert(0, _os.path.join(_d, _p))
import os
import shutil
import glob
import re
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--results_dir", type=str, default="results_surveil_cost_sweep")
parser.add_argument("--fit_cost", type=float, default=0.2)
parser.add_argument("--fit_benefit", type=float, default=0.8)
parser.add_argument("--n_beliefs", type=int, default=1000, help="visited belief means sampled per run")
parser.add_argument("--no_snap", action="store_true", help="keep the exact visited belief means (a split between two grid values, entropy floor ~0.16) instead of snapping them to the nearest grid value (a true point mass, entropy 0, so the probes reach the whole visited entropy range)")
parser.add_argument("--belief_drift_sd", type=float, default=0.05, help="must match the value used in training")
parser.add_argument("--replot", action="store_true", help="re-draw from the saved csv without querying the policies again")
args = parser.parse_args()

tag = f'fc={args.fit_cost}_fb={args.fit_benefit}'
csv_file = os.path.join(args.results_dir, f'surveil_vs_uncertainty_{tag}.csv')
# drift steps without sampling. Fractional k (< 1) are a partial step: the same Gaussian kernel with sd = drift_sd * sqrt(k)
# (what k random-walk steps add up to), which fills in the entropy range between the sharp belief (k = 0) and one full step.
ks = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.85, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 30, 50, 100]

if args.replot and os.path.exists(csv_file):
    df = pd.read_csv(csv_file)
else:
    # ---- Query every trained policy for this fitness combo ----
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    from Final_OO_SAC_XSR_surveil_rho import SAC  # [Final_Manuscript] was OO_SAC_XSR_surveil_rho (see run_surveil_vs_uncertainty_final.py in the working repo)

    run_dirs = []
    for d in sorted(glob.glob(os.path.join(args.results_dir, '*_rep=*'))):
        m = re.search(r'fc=([\d.]+)_fb=([\d.]+)_cost=([\d.]+)_.*rep=(\d+)', d)
        if m and float(m[1]) == args.fit_cost and float(m[2]) == args.fit_benefit:
            run_dirs.append((float(m[3]), int(m[4]), d))
    if not run_dirs:
        raise SystemExit(f'No runs for {tag} in {args.results_dir}')

    sac = SAC(seed=0, belief_drift_sd=args.belief_drift_sd, output_dir=os.path.join(args.results_dir, '_policy_query_tmp'))
    vals = sac.belief_vals
    def drift_kernel(k):

        if float(k).is_integer():
            return np.linalg.matrix_power(sac.belief_kernel, int(k))
        d = vals[:, None] - vals[None, :]
        ker = np.exp(-0.5 * d ** 2 / (args.belief_drift_sd ** 2 * k))
        return ker / ker.sum(axis=0, keepdims=True)
    kernel_pow = {k: drift_kernel(k) for k in ks}

    def sharp_beliefs(means):

        """ Point mass at each mean, split between the two nearest grid values so the mean is preserved """

        b = np.zeros((len(means), len(vals)))
        pos = np.clip(means, 0, 1) * (len(vals) - 1)
        lo = np.floor(pos).astype(int).clip(0, len(vals) - 2)
        w = pos - lo
        b[np.arange(len(means)), lo] = 1 - w
        b[np.arange(len(means)), lo + 1] += w
        return b

    def norm_entropy(b):

        with np.errstate(divide='ignore', invalid='ignore'):
            return np.nansum(-b * np.log(b), axis=1) / np.log(len(vals))

    rng = np.random.default_rng(0)
    rows = []
    for cost, rep, d in run_dirs:
        sac.actor_model.load_weights(os.path.join(d, 'actor.weights.h5'))
        # Use this run's surveillance scale (runs from before the log-scale option have none recorded = linear)
        ql = pd.read_csv(os.path.join(d, 'QL_params.csv'), dtype=str).set_index('param')['value']
        sac.surveil_scale = ql.get('surveil_scale', 'linear')
        sac.surveil_min = float(ql.get('surveil_min', 1e-4))
        visited = pd.read_csv(os.path.join(d, 'testing_visited_beliefs.csv'))
        visited = visited[visited.time > 0] # drop the uniform starting belief
        means = rng.choice(visited.belief_mean.values, min(args.n_beliefs, len(visited)), replace=False)
        if not args.no_snap:
            means = vals[np.abs(vals[None, :] - means[:, None]).argmin(axis=1)] # nearest grid value: point mass, entropy 0
        base = sharp_beliefs(means)
        for k in ks:
            beliefs = base @ kernel_pow[k].T
            actions = sac.env_actions(sac.policy(beliefs.astype(np.float32), deterministic=True)[0].numpy()) # surveillance as fraction sampled
            rows.append({'fit_cost': args.fit_cost, 'fit_benefit': args.fit_benefit, 'surveil_cost': cost, 'rep': rep, 'k': k,
                         'entropy': norm_entropy(beliefs).mean(), 'surveil': actions[:, 0].mean(), 'treat': actions[:, 1].mean(),
                         'visited_entropy_median': visited.belief_entropy.median(), 'visited_surveil_mean': visited.surveil.mean()})
    df = pd.DataFrame(rows)
    df['surveil_increase'] = df['surveil'] - df.groupby(['surveil_cost', 'rep'])['surveil'].transform(lambda s: s.iloc[0])
    df.to_csv(csv_file, index=False)
    shutil.rmtree(sac.output_dir, ignore_errors=True) # only holds the param csvs SAC() writes

# ---- Plot: one panel per sampling cost, y-axis from 0 so the rise reads in proportion ----
TEXT, TEXT2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
BLUE, BLUE_LIGHT = '#2a78d6', '#86b6ef'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'font.size': 8.5,
                     'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2, 'ytick.color': TEXT2,
                     'axes.spines.top': False, 'axes.spines.right': False})

costs = sorted(df.surveil_cost.unique())
ncols = 4
nrows = int(np.ceil(len(costs) / ncols))
fig, axs = plt.subplots(nrows, ncols, figsize=(2.55 * ncols, 2.35 * nrows + 0.6), sharex=True, squeeze=False)
for ax, c in zip(axs.flat, costs):
    sub = df[df.surveil_cost == c]
    for rep, r in sub.groupby('rep'):
        ax.plot(r.entropy, r.surveil, color=BLUE_LIGHT, linewidth=1, alpha=0.9) # each replicate
    m = sub.groupby('k')[['entropy', 'surveil']].mean()
    ax.plot(m.entropy, m.surveil, color=BLUE, linewidth=2.2) # mean of replicates
    typical = sub.visited_entropy_median.mean()
    ax.axvline(typical, color=TEXT2, linewidth=1, linestyle=(0, (3, 2)))
    top = sub.surveil.max() * 1.25
    ax.set_ylim(0, top)
    ax.set_xlim(0, 0.9)
    pct = 100 * (m.surveil.iloc[-1] / m.surveil.iloc[0] - 1)
    ax.set_title(f'Sampling cost {c:g}', fontsize=9, color=TEXT, loc='left')
    ax.text(0.97, 0.06, f'{m.surveil.iloc[0]:.3f} → {m.surveil.max():.3f}', transform=ax.transAxes,
            ha='right', va='bottom', fontsize=7.5, color=TEXT2)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
for ax in axs.flat[len(costs):]:
    ax.set_visible(False)
for ax in axs[:, 0]:
    ax.set_ylabel('Surveillance action')
for ax in axs[-1, :]:
    ax.set_xlabel('Belief uncertainty (norm. entropy)')

# Legend for the line types, shown once
from matplotlib.lines import Line2D
handles = [Line2D([], [], color=BLUE, linewidth=2.2, label=f'mean of {df.rep.nunique()} replicates'),
           Line2D([], [], color=BLUE_LIGHT, linewidth=1, label='single replicate'),
           Line2D([], [], color=TEXT2, linewidth=1, linestyle=(0, (3, 2)), label='typical uncertainty in evaluation (median)')]
fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=8)
fig.suptitle(f'As sampling cost rises the agent samples less; up to a cost of 0.1 it still samples more when its belief is more uncertain\n'
             f'(fitness cost {args.fit_cost}, benefit {args.fit_benefit}; each panel\'s y-axis starts at 0 and is scaled to that cost)',
             fontsize=9.5, color=TEXT)
fig.tight_layout(rect=(0, 0.06, 1, 1))
for ext in ['png', 'pdf']:
    fig.savefig(os.path.join(args.results_dir, f'surveil_vs_uncertainty_{tag}.{ext}'), dpi=300)
print('Wrote', csv_file.replace('.csv', '.png/.pdf'), 'and', csv_file)
