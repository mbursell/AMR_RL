#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SAC Q-value heatmap with the stochastic value iteration policy and its near-optimal treatment levels.

Same layout as plot_overlay_vi.py (silver diamonds = value iteration action, averaged over uninfected fractions in
[--x_min, --x_max]; blue outlines = SAC's best action per column), using the near-optimal CSV from
stoch_near_optimal.py. --diamond picks which action the diamond shows:
    best  : the stochastic best action (highest mean value)
    least : the least treatment among the near-optimal levels (stewardship tie-break)
--show_set draws the near-optimal levels as white vertical segments in each column (one segment per run of
consecutive levels; the union over the uninfected fractions averaged).

Usage:
    python plot_overlay_vi_near_optimal.py --results_dir <SAC run> --near_csv policies/value_iter_stoch_near_optimal_...csv \
        --x_min 0.34 --x_max 0.40 --diamond best --show_set --out <png>
"""
import argparse, os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from matplotlib.patches import Rectangle

parser = argparse.ArgumentParser()
parser.add_argument("--results_dir", type=str, required=True, help="SAC results folder with learned-q-values.csv")
parser.add_argument("--near_csv", type=str, required=True, help="output of stoch_near_optimal.py")
parser.add_argument("--x_min", type=float, default=0.0)
parser.add_argument("--x_max", type=float, default=1.0)
parser.add_argument("--diamond", choices=['best', 'least'], default='best')
parser.add_argument("--show_set", action="store_true")
parser.add_argument("--out", type=str, required=True)
args = parser.parse_args()

df_q = pd.read_csv(os.path.join(args.results_dir, 'learned-q-values.csv'), index_col=0)
fig, ax = plt.subplots(1, 1, figsize=(4.5, 4))
ax = sns.heatmap(df_q.astype(float), cbar_kws={'label': 'Q-values'})
ax.invert_yaxis()
ax.set_xlabel('State (Resistant fraction)')
ax.set_ylabel('Action (Treatment level)')
max_x = ax.get_xlim()[1] - 1
max_y = ax.get_ylim()[1] - 1

# SAC's best action in each column
for j, state in enumerate(df_q.columns):
    i = int(np.argmax(df_q[state].values))
    ax.add_patch(Rectangle((j, i), 1, 1, fill=False, edgecolor='deepskyblue', lw=2.0, zorder=3))

df = pd.read_csv(args.near_csv)
x_vals = df.x_state.round(6)
df = df[(x_vals >= args.x_min) & (x_vals <= args.x_max)]
heat_states = df_q.columns.astype(float).values
r_grid = np.sort(df.r_state.unique())
r_cols = r_grid[[np.abs(r_grid - s).argmin() for s in heat_states]] # value iteration state nearest each heatmap column

# Near-optimal levels: union over the uninfected fractions averaged, drawn as runs of consecutive 0.05 levels
if args.show_set:
    step = 0.05
    for col, r in enumerate(r_cols):
        levels = sorted({float(a) for s in df[df.r_state == r].near_optimal_set for a in str(s).split()})
        idx = np.round(np.array(levels) / step).astype(int)
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        xc = (col + 0.5)
        for run in runs:
            lo, hi = run[0] * step, run[-1] * step
            y0, y1 = lo * max_y + 0.5, hi * max_y + 0.5
            if y1 - y0 < 0.3: # single level: short tick
                y0, y1 = y0 - 0.15, y1 + 0.15
            ax.plot([xc, xc], [y0, y1], color='white', lw=2.2, solid_capstyle='round', zorder=4)

# Diamonds: chosen action averaged over the uninfected fractions in range
col = 'best_action' if args.diamond == 'best' else 'least_action'
means = df.groupby('r_state')[col].mean()
acts = means.loc[r_cols].values
sns.scatterplot(x=(heat_states + 0.05) * max_x, y=(acts + 0.05) * max_y, s=50, color="silver", marker="D", ax=ax,
                zorder=5, edgecolor='black', linewidth=0.4)

fig.tight_layout()
fig.savefig(args.out, dpi=200)
print('Wrote', args.out)
