#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Surveillance over the course of an evaluation episode: every episode starts from a uniform belief
(maximal uncertainty), so the first decision shows how the learned policy responds to not knowing rho.

Copy of plot_surveil_over_episode.py with the axis label updated to 5-unit decisions and a neutral S1 title (the original title states the
result of an earlier setup). Use --t_max 195 --late_from 100 for the 200-unit episodes.

Uses testing_visited_beliefs.csv (deterministic learned policy, 100 seeded evaluation sims per run).
    Top:    surveillance relative to the same run's later-episode level (mean over decisions at t >= --late_from),
            averaged over replicates, one line per sampling cost
    Bottom: normalized entropy of the belief the decision was made from

Outputs (in --results_dir):
    surveil_over_episode_fc=<fc>_fb=<fb>.png/.pdf
    surveil_over_episode_absolute_fc=<fc>_fb=<fb>.png/.pdf   supplementary: actual surveillance level, one panel per
                                               sampling cost (all costs), y-axis from 0 scaled per panel
    surveil_over_episode_fc=<fc>_fb=<fb>.csv   per cost x rep x time: surveillance, relative surveillance, entropy

@author: maddybursell
"""

import os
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
parser.add_argument("--late_from", type=float, default=100, help="decisions at t >= this define the later-episode level")
parser.add_argument("--t_max", type=float, default=100, help="last decision time shown")
parser.add_argument("--costs", type=float, nargs='+', default=[0.0, 0.01, 0.1, 0.4], help="sampling costs to plot (csv has all)")
args = parser.parse_args()
tag = f'fc={args.fit_cost}_fb={args.fit_benefit}'

rows = []
for d in glob.glob(os.path.join(args.results_dir, '*_rep=*')):
    m = re.search(r'fc=([\d.]+)_fb=([\d.]+)_cost=([\d.]+)_.*rep=(\d+)', d)
    if not m or float(m[1]) != args.fit_cost or float(m[2]) != args.fit_benefit:
        continue
    v = pd.read_csv(os.path.join(d, 'testing_visited_beliefs.csv'))
    late = v[v.time >= args.late_from].surveil.mean()
    by_t = v.groupby('time').agg(surveil=('surveil', 'mean'), entropy=('belief_entropy', 'mean')).reset_index()
    by_t['relative_surveil'] = by_t.surveil / late
    by_t['late_surveil'] = late
    by_t['surveil_cost'], by_t['rep'] = float(m[3]), int(m[4])
    rows.append(by_t)
if not rows:
    raise SystemExit(f'No runs for {tag} in {args.results_dir}')
df = pd.concat(rows, ignore_index=True)
df.to_csv(os.path.join(args.results_dir, f'surveil_over_episode_{tag}.csv'), index=False)

shown = df[(df.time <= args.t_max) & (df.surveil_cost.isin(args.costs))]
mean = shown.groupby(['surveil_cost', 'time'])[['relative_surveil', 'entropy', 'surveil']].mean().reset_index()
first = df[df.time == 0].groupby('surveil_cost').relative_surveil.agg(['mean', 'min', 'max'])
print('First decision relative to later level (mean, min, max over replicates):')
print(first.round(3).to_string())

# ---- Plot ----
TEXT, TEXT2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
BLUES = ['#86b6ef', '#3987e5', '#1c5cab', '#0d366b'] # sequential light -> dark, spaced so 4 costs stay distinguishable
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'font.size': 8.5,
                     'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2, 'ytick.color': TEXT2,
                     'axes.spines.top': False, 'axes.spines.right': False})
costs = sorted(shown.surveil_cost.unique())
colors = {c: BLUES[round(i * (len(BLUES) - 1) / max(1, len(costs) - 1))] for i, c in enumerate(costs)} # darker = costlier

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.6, 5.4), sharex=True, gridspec_kw={'height_ratios': [1.5, 1], 'hspace': 0.12})
ax1.axhline(1, color=TEXT2, linewidth=1)
for c in costs:
    m = mean[mean.surveil_cost == c]
    ax1.plot(m.time, m.relative_surveil, color=colors[c], linewidth=2, marker='o', markersize=3.5, label=f'{c:g}')
    ax2.plot(m.time, m.entropy, color=colors[c], linewidth=2, marker='o', markersize=3.5)
ax1.set_ylabel('Surveillance relative to\nlater-episode level')
ax1.grid(axis='y', color=GRID, linewidth=0.8)
ax1.set_axisbelow(True)
ax1.legend(title='Sampling cost', frameon=False, fontsize=7.5, title_fontsize=8, loc='upper right')
ax2.set_ylim(0, 1.05)
ax2.set_ylabel('Belief uncertainty\n(norm. entropy)')
ax2.set_xlabel('Time in episode (decision every 5 time units)')
ax2.set_xlim(-3, args.t_max + 3)
ax2.grid(axis='y', color=GRID, linewidth=0.8)
ax2.set_axisbelow(True)
fig.suptitle('Surveillance relative to the later-episode level', fontsize=10, color=TEXT)
fig.subplots_adjust(left=0.17, right=0.97, top=0.92, bottom=0.1)
for ext in ['png', 'pdf']:
    fig.savefig(os.path.join(args.results_dir, f'surveil_over_episode_{tag}.{ext}'), dpi=300)
print('Wrote', os.path.join(args.results_dir, f'surveil_over_episode_{tag}.png/.pdf'))

# ---- Supplementary: actual surveillance level, one panel per cost (y from 0 so changes read in proportion) ----
BLUE, BLUE_LIGHT = '#2a78d6', '#86b6ef'
all_costs = sorted(df.surveil_cost.unique())
early = df[df.time <= args.t_max]
ncols = 4
nrows = int(np.ceil(len(all_costs) / ncols))
fig, axs = plt.subplots(nrows, ncols, figsize=(2.55 * ncols, 2.3 * nrows + 0.75), sharex=True, squeeze=False)
for ax, c in zip(axs.flat, all_costs):
    sub = early[early.surveil_cost == c]
    for rep, r in sub.groupby('rep'):
        ax.plot(r.time, r.surveil, color=BLUE_LIGHT, linewidth=1) # each replicate
    m = sub.groupby('time').surveil.mean()
    ax.plot(m.index, m.values, color=BLUE, linewidth=2.2, marker='o', markersize=2.5) # mean of replicates
    later = df[df.surveil_cost == c].groupby('rep').late_surveil.first().mean()
    ax.axhline(later, color=TEXT2, linewidth=1, linestyle=(0, (3, 2)))
    ax.set_ylim(0, sub.surveil.max() * 1.25)
    ax.set_xlim(-3, args.t_max + 3)
    ax.set_title(f'Sampling cost {c:g}', fontsize=9, color=TEXT, loc='left')
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
for ax in axs.flat[len(all_costs):]:
    ax.set_visible(False)
for ax in axs[:, 0]:
    ax.set_ylabel('Surveillance action')
for ax in axs[-1, :]:
    ax.set_xlabel('Time in episode')

from matplotlib.lines import Line2D
handles = [Line2D([], [], color=BLUE, linewidth=2.2, marker='o', markersize=2.5, label=f'mean of {df.rep.nunique()} replicates'),
           Line2D([], [], color=BLUE_LIGHT, linewidth=1, label='single replicate'),
           Line2D([], [], color=TEXT2, linewidth=1, linestyle=(0, (3, 2)), label=f'later-episode level (t ≥ {args.late_from:g})')]
fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=8)
fig.suptitle('Surveillance level over an evaluation episode', fontsize=10, color=TEXT)
fig.tight_layout(rect=(0, 0.06, 1, 0.96))
for ext in ['png', 'pdf']:
    fig.savefig(os.path.join(args.results_dir, f'surveil_over_episode_absolute_{tag}.{ext}'), dpi=300)
print('Wrote', os.path.join(args.results_dir, f'surveil_over_episode_absolute_{tag}.png/.pdf'))
