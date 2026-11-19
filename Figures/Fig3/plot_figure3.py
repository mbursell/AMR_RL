#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Assemble Figure 3: Q-value heatmaps with value iteration diamonds (A-C, from plot_overlay_vi.py) and the
population dynamics under each learned policy (D-F), for one chosen replicate per fitness regime.

D-F: fraction of the population in X, S and R over the 100 seeded evaluation episodes of the learned policy
(testing_population_trajectories.csv in each SAC run folder); line = mean, band = +/- 1 SD. Same colours and
SD bands as plot_dynamics in Final_OO_SAC_XSR_infinite.py, on a seaborn darkgrid as in the manuscript.

Usage:
    python plot_figure3.py --sac_root ~/Desktop/results_mdp_sweep --gamma 0.8 --reps 0 2 2 \
        --heatmap_dir figure3_gamma0.8_stochastic --out_dir figure3_gamma0.8_stochastic

@author: maddybursell
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import seaborn as sns

HERE = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser()
parser.add_argument("--sac_root", type=str, required=True, help="folder with the SAC run folders")
parser.add_argument("--gamma", type=str, default="0.8")
parser.add_argument("--reps", type=int, nargs=3, default=[0, 2, 2], help="replicate for panels A/D, B/E, C/F")
parser.add_argument("--heatmap_dir", type=str, default=os.path.join(HERE, "figure3_gamma0.8_stochastic"))
parser.add_argument("--heatmap_tag", type=str, default="vi-capped", help="vi-capped or vi-uncapped heatmaps")
parser.add_argument("--run_tag", type=str, default="", help="extra text in the run folder name before _rep= (e.g. _determ)")
parser.add_argument("--time_label", type=str, default="Time", help="x-axis label of the dynamics panels")
parser.add_argument("--out_dir", type=str, default=os.path.join(HERE, "figure3_gamma0.8_stochastic"))
args = parser.parse_args()

# Panel order as in the manuscript: A/D low cost & benefit, B/E high cost, C/F high benefit
regimes = [('fc=0.2_fb=0.2', 0.2, 0.2), ('fc=0.8_fb=0.2', 0.8, 0.2), ('fc=0.2_fb=0.8', 0.2, 0.8)]
heat_suffix = 'stoch' if args.run_tag == '' else args.run_tag.strip('_')

def run_dir(reg, rep):
    hits = glob.glob(os.path.join(args.sac_root, f'*_{reg}_gamma={args.gamma}_*{args.run_tag}_rep={rep}'))
    assert len(hits) == 1, f'expected one run folder for {reg} gamma={args.gamma} rep={rep}, found {hits}'
    return hits[0]

def plot_dynamics(ax, traj_csv, title):

    """ Mean +/- 1 SD of the X, S, R fractions across evaluation episodes """

    t = pd.read_csv(traj_csv)
    N = t.X + t.S + t.R
    t = t.assign(X=t.X / N, S=t.S / N, R=t.R / N)
    stats = t.groupby('time')[['X', 'S', 'R']].agg(['mean', 'std'])
    times = stats.index.values
    rocket_colors = sns.color_palette("rocket", 3)
    for comp, color in [('X', rocket_colors[0]), ('S', rocket_colors[2]), ('R', rocket_colors[1])]:
        m, s = stats[(comp, 'mean')].values, stats[(comp, 'std')].values
        ax.plot(times, m, label=comp, color=color)
        ax.fill_between(times, np.maximum(m - s, 0), m + s, alpha=0.2, color=color)
    ax.set_xlabel(args.time_label, fontsize=11)
    ax.set_ylabel('Mean Fraction of Population', fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.tick_params(labelsize=9)
    ax.legend(fontsize=9)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
os.makedirs(args.out_dir, exist_ok=True)
fig = plt.figure(figsize=(13.5, 8.8))
for col, ((reg, fc, fb), rep) in enumerate(zip(regimes, args.reps)):
    title = f'$f_b$ = {fb}; $f_c$ = {fc}; $\\gamma$ = {args.gamma}'

    # A-C: heatmap with value iteration diamonds (already rendered)
    ax = fig.add_subplot(2, 3, col + 1)
    heat = os.path.join(args.heatmap_dir, f'heatmap_{args.heatmap_tag}_{reg}_gamma={args.gamma}_{heat_suffix}_rep={rep}.png')
    ax.imshow(mpimg.imread(heat))
    ax.axis('off')
    ax.set_title(title, fontsize=12)
    ax.text(-0.02, 1.04, 'ABC'[col], transform=ax.transAxes, fontsize=15, fontweight='bold')

    # D-F: dynamics under the learned policy for the same replicate
    with sns.axes_style('darkgrid'):
        ax = fig.add_subplot(2, 3, col + 4)
        plot_dynamics(ax, os.path.join(run_dir(reg, rep), 'testing_population_trajectories.csv'), title)
    ax.text(-0.18, 1.06, 'DEF'[col], transform=ax.transAxes, fontsize=15, fontweight='bold')

    # Single dynamics panel too
    with sns.axes_style('darkgrid'):
        f1, a1 = plt.subplots(figsize=(4.5, 4))
        plot_dynamics(a1, os.path.join(run_dir(reg, rep), 'testing_population_trajectories.csv'), title)
        f1.tight_layout()
        f1.savefig(os.path.join(args.out_dir, f'dynamics_{reg}_gamma={args.gamma}_{heat_suffix}_rep={rep}.png'), dpi=300)
        plt.close(f1)

fig.tight_layout()
reps = '_'.join(f'{p}{r}' for p, r in zip('ABC', args.reps))
out = os.path.join(args.out_dir, f'figure3_{heat_suffix}_gamma={args.gamma}_reps={reps}_{args.heatmap_tag}.png')
fig.savefig(out, dpi=200)
fig.savefig(out.replace('.png', '.pdf'))
print('Wrote', out, 'and .pdf')
