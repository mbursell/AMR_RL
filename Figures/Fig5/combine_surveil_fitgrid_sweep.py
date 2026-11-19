#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Combine the runs of the fitness cost x fitness benefit grid sweep (run_surveil_fitgrid_sweep.sh; single-belief POMDP, Final_OO_SAC_XSR_surveil_rho.py) into
heatmaps over the (fitness cost, fitness benefit) plane.

Each run folder in --results_dir holds summary.csv. Its diff_reward is the reward gain of that learned agent over the equilibrium-optimal fixed treatment of its
fitness combination (fixed_treat of the params file; no surveillance): learned reward (NET of the sampling cost) minus fixed reward, on the same 100 seeded
evaluation sims. For every combination the replicates (agents) are summarized by
    mean gain       mean of diff_reward over the agents
    variance        sample variance (n - 1) of diff_reward over the agents; sd is also written
and the heatmaps are drawn with the fitness cost on the x axis and the fitness benefit on the y axis.

Outputs (in --out_dir, default --results_dir):
    fitgrid_table.csv                 one row per combination: n agents, fixed treatment, fixed reward, learned reward, mean / variance / sd of the gain, gross gain
                                      (gain before paying for sampling), mean surveillance level, mean treatment, number of agents whose gain CI excludes 0
    fitgrid_gain_by_agent.csv         one row per run
    fitgrid_mean_gain.png/.pdf        heatmap of the mean gain
    fitgrid_gain_variance.png/.pdf    heatmap of the variance of the gain between agents
    fitgrid_gain_panels.png/.pdf      both side by side, plus the mean surveillance level
Missing runs (with --params_file) are listed.

Usage:
    python combine_surveil_fitgrid_sweep.py --results_dir results_surveil_fitgrid_cost0.01_T200_gamma0.8 --params_file params_surveil_fitgrid_sweep.csv

@author: maddybursell
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

parser = argparse.ArgumentParser()
parser.add_argument("--results_dir", type=str, required=True)
parser.add_argument("--params_file", type=str, default=None, help="params csv of the job array, used to report missing runs")
parser.add_argument("--out_dir", type=str, default=None)
parser.add_argument("--surveil_cost", type=float, default=0.01, help="keep only runs at this sampling cost")
parser.add_argument("--values", type=float, nargs='+', default=[0.0, 0.2, 0.4, 0.6, 0.8], help="grid of fitness costs and benefits (cells without runs stay blank)")
parser.add_argument("--log_gain", action="store_true", help="logarithmic colour scale for the mean gain (positive gains only)")
args = parser.parse_args()
out_dir = args.out_dir or args.results_dir
os.makedirs(out_dir, exist_ok=True)

files = sorted(glob.glob(os.path.join(args.results_dir, '*', 'summary.csv')))
if not files:
    raise SystemExit('No summary.csv files found in ' + args.results_dir)
runs = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
runs = runs[np.isclose(runs.surveil_cost, args.surveil_cost)].copy()
runs['fit_cost'] = runs.fit_cost.round(4)
runs['fit_benefit'] = runs.fit_benefit.round(4)
runs['gain'] = runs.diff_reward
runs['gross_gain'] = runs.diff_reward + runs.surveil_cost * runs.dynamic_surveillance # gain before paying for sampling
runs['gain_sig'] = (runs.diff_ci_low > 0).astype(int) # gain CI (over the evaluation sims) excludes 0, above
runs.to_csv(os.path.join(out_dir, 'fitgrid_gain_by_agent.csv'), index=False)

g = runs.groupby(['fit_benefit', 'fit_cost'])
table = g.agg(n_agents=('gain', 'size'), fixed_treat=('fixed_treat', 'first'), fixed_reward=('fixed_reward', 'mean'), learned_reward=('dynamic_reward', 'mean'),
              mean_gain=('gain', 'mean'), var_gain=('gain', lambda x: x.var(ddof=1) if len(x) > 1 else np.nan), sd_gain=('gain', lambda x: x.std(ddof=1) if len(x) > 1 else np.nan),
              mean_gross_gain=('gross_gain', 'mean'), mean_surveillance=('dynamic_surveillance', 'mean'), mean_treatment=('dynamic_treatment', 'mean'),
              n_agents_gain_above_0=('gain_sig', 'sum')).reset_index()
table.to_csv(os.path.join(out_dir, 'fitgrid_table.csv'), index=False)
print(table.round(4).to_string(index=False))

if args.params_file:
    exp = pd.read_csv(args.params_file)
    exp = exp[np.isclose(exp.surveil_cost, args.surveil_cost)]
    have = set(zip(runs.fit_cost, runs.fit_benefit, runs.rep.astype(int)))
    missing = pd.DataFrame([(r.fit_cost, r.fit_benefit, int(r.rep)) for r in exp.itertuples()
                            if (round(r.fit_cost, 4), round(r.fit_benefit, 4), int(r.rep)) not in have], columns=['fit_cost', 'fit_benefit', 'rep'])
    print(f'\n{len(have)} of {len(exp)} runs found')
    if len(missing):
        print('missing replicates by combination (fit_cost, fit_benefit: reps):')
        for (fc, fb), m in missing.groupby(['fit_cost', 'fit_benefit']):
            print(f'  {fc:g}, {fb:g}: {sorted(m.rep)}')
        missing.to_csv(os.path.join(out_dir, 'fitgrid_missing_runs.csv'), index=False)

costs = sorted(set(np.round(args.values, 4)) | set(table.fit_cost))
bens = sorted(set(np.round(args.values, 4)) | set(table.fit_benefit))
def grid(col):
    z = np.full((len(bens), len(costs)), np.nan)
    for r in table.itertuples():
        z[bens.index(r.fit_benefit), costs.index(r.fit_cost)] = getattr(r, col)
    return z

TEXT, BG = '#262626', '#eaeaf2'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'font.size': 9, 'axes.edgecolor': BG, 'axes.labelcolor': TEXT,
                     'xtick.color': TEXT, 'ytick.color': TEXT})

def heat(ax, z, title, cbar_label, fmt, cmap='viridis', log=False, vmin=None, vmax=None, fs=1.0):
    ax.set_facecolor(BG)
    zm = np.ma.masked_invalid(z)
    kw = dict(norm=LogNorm(vmin=np.nanmin(z[z > 0]), vmax=np.nanmax(z))) if log and np.any(z > 0) else dict(vmin=vmin, vmax=vmax)
    pc = ax.imshow(zm, origin='lower', cmap=cmap, aspect='auto', interpolation='nearest', **kw)
    ax.set_xticks(range(len(costs)))
    ax.set_xticklabels([f'{c:g}' for c in costs])
    ax.set_yticks(range(len(bens)))
    ax.set_yticklabels([f'{b:g}' for b in bens])
    ax.set_xlabel('Fitness cost of resistance ($f_c$)', fontsize=9 * fs)
    ax.set_ylabel('Fitness benefit of resistance ($f_b$)', fontsize=9 * fs)
    ax.set_title(title, loc='left', fontsize=9.5 * fs, color=TEXT)
    for i in range(len(bens)):
        for j in range(len(costs)):
            if np.isfinite(z[i, j]):
                ax.text(j, i, fmt.format(z[i, j]), ha='center', va='center', fontsize=7.5 * fs,
                        color='black' if np.dot(pc.cmap(pc.norm(z[i, j]))[:3], [0.299, 0.587, 0.114]) > 0.55 else 'white')
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, labelsize=9 * fs)
    cb = plt.colorbar(pc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(cbar_label, fontsize=8.5 * fs)
    cb.ax.tick_params(labelsize=8 * fs, length=0)
    cb.outline.set_visible(False)

sub = f'single-belief POMDP, sampling cost $\\omega$ = {args.surveil_cost:g}; agents per cell: {int(table.n_agents.min())}' + ('' if table.n_agents.min() == table.n_agents.max() else f'-{int(table.n_agents.max())}')
specs = [('fitgrid_mean_gain', 'mean_gain', 'Mean reward gain over equilibrium-optimal fixed treatment', 'Mean gain (net of sampling cost)', '{:.3f}', 'viridis', args.log_gain),
         ('fitgrid_gain_variance', 'var_gain', 'Variance of the reward gain between agents', 'Variance of gain between agents', '{:.1e}', 'viridis', False)]
for name, col, title, lab, fmt, cmap, log in specs:
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    heat(ax, grid(col), title, lab, fmt, cmap, log)
    fig.suptitle(sub, fontsize=8.5, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(out_dir, f'{name}.{ext}'), dpi=300)
    plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
heat(axs[0], grid('mean_gain'), '$\\bf{A}$  Mean reward gain', 'Mean gain (net of sampling cost)', '{:.3f}', 'viridis', args.log_gain)
heat(axs[1], grid('var_gain'), '$\\bf{B}$  Variance of the gain between agents', 'Variance of gain between agents', '{:.1e}', 'viridis')
heat(axs[2], grid('mean_surveillance'), '$\\bf{C}$  Mean surveillance level', 'Fraction of infections sampled', '{:.3f}', 'viridis')
fig.suptitle('Learned vs equilibrium-optimal fixed treatment; ' + sub, fontsize=9, color=TEXT)
fig.tight_layout(rect=(0, 0, 1, 0.95))
for ext in ['png', 'pdf']:
    fig.savefig(os.path.join(out_dir, f'fitgrid_gain_panels.{ext}'), dpi=300)

# manuscript version: no title inside the image (the caption carries it), full-page width, smaller type
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.5))
heat(axs[0], grid('mean_gain'), '$\\bf{A}$  Mean gain', 'Mean reward gain', '{:.3f}', 'viridis', args.log_gain, fs=0.72)
heat(axs[1], grid('var_gain'), '$\\bf{B}$  Variance of gain', 'Variance across agents', '{:.0e}', 'viridis', fs=0.72)
heat(axs[2], grid('mean_surveillance'), '$\\bf{C}$  Surveillance', 'Fraction of infections sampled', '{:.3f}', 'viridis', fs=0.72)
fig.tight_layout(w_pad=0.6)
for ext in ['png', 'pdf']:
    fig.savefig(os.path.join(out_dir, f'fitgrid_gain_panels_manuscript.{ext}'), dpi=600 if ext == 'png' else None)
print('\nWrote tables and heatmaps to', out_dir)
