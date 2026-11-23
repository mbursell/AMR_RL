#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Main figure for the partial-information (POMDP) section, one fitness combo (default fc=0.2, fb=0.8):

    A     Learned policies vs resistant fraction: treatment of the fully observed agent (MDP, gamma sweep), and the
          treatment and surveillance of the POMDP agents at one sampling cost (--policy_cost, default 0.01) for a
          belief concentrated at each resistant fraction
    B-E   Surveillance vs belief uncertainty at four sampling costs (one panel each, y-axis from 0),
          from surveil_vs_uncertainty_fc=<fc>_fb=<fb>.csv written by plot_surveil_vs_uncertainty.py

Reads saved results only (no tensorflow). Run plot_surveil_vs_uncertainty.py first for panels B-E.

Copy of plot_pomdp_main_figure_v2.py (as plot_pomdp_main_figure_v2_visited.py, then plot_pomdp_main_figure_v2_visited_norm.py) with the entropy axis rescaled in panels B-E so that 0 = the smallest and 1 = the largest entropy that agent
visits in evaluation at that sampling cost (per agent and cost); the mean line averages the rescaled curves of the agents at each drift step k. The range the agents actually visit marked in panels B-E: entropies of the beliefs held in evaluation
(decisions after the first, pooled over the agents; testing_visited_beliefs.csv of the runs in --pomdp_dir) are drawn as a rug along the bottom of each
panel, and curve points outside [0, 1] (below the smallest or above the largest visited entropy) are dropped. The mean line is the mean of the agents' curves interpolated onto a common axis, over the range every agent's kept curve covers.

Output: <out_dir>/pomdp_main_figure_v2_visited_norm_minmax_fc=<fc>_fb=<fb>.png/.pdf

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
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

parser = argparse.ArgumentParser()
parser.add_argument("--fit_cost", type=float, default=0.2)
parser.add_argument("--fit_benefit", type=float, default=0.8)
parser.add_argument("--mdp_dir", type=str, default="results_gamma_sweep")
parser.add_argument("--mdp_gamma", type=float, default=0.8)
parser.add_argument("--pomdp_dir", type=str, default="results_surveil_cost_sweep")
parser.add_argument("--policy_cost", type=float, default=0.01, help="POMDP sampling cost in panel A")
parser.add_argument("--surveil_costs", type=float, nargs=4, default=[0.0, 0.01, 0.1, 0.4], help="sampling costs in panels B-E")
parser.add_argument("--spread", choices=['band', 'lines'], default='band', help="panels B-E: shaded min-max band across agents around the mean, or one thin line per agent")
parser.add_argument("--band", choices=['minmax', 'sd'], default='sd', help="what the shaded bands show: min-max across agents, or mean +/- 1 SD across agents (clipped at 0)")
parser.add_argument("--out_dir", type=str, default="results_surveil_cost_sweep")
args = parser.parse_args()
fc, fb = args.fit_cost, args.fit_benefit
tag = f'fc={fc}_fb={fb}'

# ---- Panel A data: treatment policies ----
mdp = []
for f in glob.glob(os.path.join(args.mdp_dir, '*', 'actor-policy.csv')):
    m = re.search(r'fc=([\d.]+)_fb=([\d.]+)_gamma=([\d.]+)_.*rep=(\d+)', f)
    if m and float(m[1]) == fc and float(m[2]) == fb and float(m[3]) == args.mdp_gamma:
        d = pd.read_csv(f).rename(columns={'R_frac': 'rho', 'action': 'treat'})
        d['rep'] = int(m[4])
        mdp.append(d)
if not mdp:
    raise SystemExit(f'No MDP policies for {tag}, gamma={args.mdp_gamma} in {args.mdp_dir}')
mdp = pd.concat(mdp, ignore_index=True)
mdp['rho'] = mdp.rho.round(2)
def agg(g):
    a = g.agg(['mean', 'min', 'max', 'std']).reset_index()
    if args.band == 'sd':
        sd = a['std'].fillna(0)
        a['min'], a['max'] = (a['mean'] - sd).clip(lower=0), a['mean'] + sd
    return a
mdp = agg(mdp.groupby('rho').treat)

pomdp = []
for d in glob.glob(os.path.join(args.pomdp_dir, '*_rep=*')):
    m = re.search(r'fc=([\d.]+)_fb=([\d.]+)_cost=([\d.]+)_.*rep=(\d+)', d)
    if not m or float(m[1]) != fc or float(m[2]) != fb or float(m[3]) != args.policy_cost:
        continue
    p = pd.read_csv(os.path.join(d, 'actor-policy.csv'))
    p = p[p.belief_rho != 'uniform'].copy()
    p['rho'] = p.belief_rho.astype(float).round(2)
    pomdp.append(p[['rho', 'treat', 'surveil']])
pomdp = pd.concat(pomdp, ignore_index=True)
pomdp_treat = agg(pomdp.groupby('rho').treat)
pomdp_surv = agg(pomdp.groupby('rho').surveil)

# ---- Panels B-E data: surveillance vs uncertainty ----
unc_file = os.path.join(args.pomdp_dir, f'surveil_vs_uncertainty_{tag}.csv')
if not os.path.exists(unc_file):
    raise SystemExit(f'{unc_file} not found: run plot_surveil_vs_uncertainty.py first')
unc = pd.read_csv(unc_file)
n_agents = unc[unc.surveil_cost.isin(args.surveil_costs)].rep.nunique() # number of trained agents (replicates) in panels B-E

# visited belief entropies per sampling cost (decisions after the first, pooled over agents)
visited = {}
for cost in args.surveil_costs:
    ents = {}
    for d in glob.glob(os.path.join(args.pomdp_dir, '*_rep=*')):
        m = re.search(r'fc=([\d.]+)_fb=([\d.]+)_cost=([\d.]+)_.*rep=(\d+)', d)
        if m and float(m[1]) == fc and float(m[2]) == fb and np.isclose(float(m[3]), cost):
            v = pd.read_csv(os.path.join(d, 'testing_visited_beliefs.csv'), usecols=['time', 'belief_entropy'])
            ents[int(m[4])] = v[v.time > 0].belief_entropy.values
    if not ents:
        raise SystemExit(f'No visited beliefs for cost {cost} in {args.pomdp_dir}')
    visited[cost] = ents

# ---- Plot ----
TEXT, TEXT2, GRID, BAR = '#0b0b0b', '#52514e', '#e4e3df', '#c3c2b7'
MDP_COLOR = '#0b0b0b'
TREAT_COLOR, SURV_COLOR = '#2a78d6', '#d81b4f'
BLUE, BLUE_LIGHT = '#2a78d6', '#86b6ef'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'font.size': 8,
                     'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2, 'ytick.color': TEXT2,
                     'axes.spines.top': False, 'axes.spines.right': False})

def panel_label(ax, letter, title):
    ax.set_title(f'$\\bf{{{letter}}}$   {title}', loc='left', fontsize=8.5, color=TEXT)

fig = plt.figure(figsize=(7.2, 5.3))
outer = GridSpec(1, 2, figure=fig, width_ratios=[1.05, 1.6], wspace=0.24, left=0.075, right=0.985, top=0.94, bottom=0.28)
right = GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[1], hspace=0.55, wspace=0.32)

# A: treatment policies
axA = fig.add_subplot(outer[0])
axA.fill_between(mdp.rho, mdp['min'], mdp['max'], color=MDP_COLOR, alpha=0.12, linewidth=0)
axA.plot(mdp.rho, mdp['mean'], color=MDP_COLOR, linewidth=1.8, linestyle=(0, (4, 2)))
for d, color in [(pomdp_treat, TREAT_COLOR), (pomdp_surv, SURV_COLOR)]:
    axA.fill_between(d.rho, d['min'], d['max'], color=color, alpha=0.15, linewidth=0)
    axA.plot(d.rho, d['mean'], color=color, linewidth=1.8, marker='o', markersize=3)
axA.set_ylim(-0.02, 1.02)
axA.set_ylabel('Treatment level')
axA.grid(axis='y', color=GRID, linewidth=0.7)
axA.set_axisbelow(True)
axA.set_xlabel('Resistant fraction $\\rho$')
axA.set_xlim(-0.03, 1.03)
panel_label(axA, 'A', f'Learned policies, $\\omega$ = {args.policy_cost:g}')
handles = [Line2D([], [], color=MDP_COLOR, linewidth=1.8, linestyle=(0, (4, 2)), label='Treatment, Model 1'),
           Line2D([], [], color=TREAT_COLOR, linewidth=1.8, marker='o', markersize=3, label='Treatment, Model 2'),
           Line2D([], [], color=SURV_COLOR, linewidth=1.8, marker='o', markersize=3, label='Surveillance, Model 2')]
legA = axA.legend(handles=handles, frameon=False, fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=1)

# B-E: surveillance vs uncertainty, one panel per cost
for i, (cost, letter) in enumerate(zip(args.surveil_costs, 'BCDE')):
    ax = fig.add_subplot(right[i // 2, i % 2])
    sub = unc[np.isclose(unc.surveil_cost, cost)]
    if sub.empty:
        raise SystemExit(f'No uncertainty results for cost {cost} in {unc_file}')
    emax = {rep: visited[cost][rep].max() for rep in visited[cost]}
    emin = {rep: visited[cost][rep].min() for rep in visited[cost]}
    sub = sub.assign(x=(sub.entropy - sub.rep.map(emin)) / (sub.rep.map(emax) - sub.rep.map(emin)))
    sub = sub[(sub.x >= -1e-9) & (sub.x <= 1 + 1e-9)]
    curves = {}
    for rep, r in sub.groupby('rep'):
        r = r.sort_values('x')
        if args.spread == 'lines':
            ax.plot(r.x, r.surveil, color=BLUE_LIGHT, linewidth=0.9)
        curves[rep] = (r.x.values, r.surveil.values)
    lo, hi = max(c[0].min() for c in curves.values()), min(c[0].max() for c in curves.values())
    grid = np.linspace(lo, hi, 100)
    Y = np.array([np.interp(grid, x, y) for x, y in curves.values()])
    if args.spread == 'band':
        lo_b, hi_b = Y.min(axis=0), Y.max(axis=0)
        if args.band == 'sd':
            sd = Y.std(axis=0, ddof=1)
            lo_b, hi_b = np.clip(Y.mean(axis=0) - sd, 0, None), Y.mean(axis=0) + sd
        ax.fill_between(grid, lo_b, hi_b, color=BLUE, alpha=0.15, linewidth=0)
    ax.plot(grid, Y.mean(axis=0), color=BLUE, linewidth=2)
    ymax = (sub.surveil.max() if args.spread == 'lines' or args.band == 'minmax' else hi_b.max()) * 1.3
    ax.set_ylim(0, ymax)
    ax.set_xlim(-0.02, 1.02)
    allx = np.concatenate([(visited[cost][rep] - emin[rep]) / (emax[rep] - emin[rep]) for rep in visited[cost]])
    ax.vlines(allx, 0, ymax * 0.05, color=TEXT2, alpha=0.12, linewidth=0.5, zorder=1)
    ax.grid(axis='y', color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    panel_label(ax, letter, f'Surveillance, $\\omega$ = {cost:g}')
    if i % 2 == 0:
        ax.set_ylabel('Surveillance level')
    if i // 2 == 1:
        ax.set_xlabel('Entropy, scaled to visited range')

handles = [Line2D([], [], color=BLUE, linewidth=2, label=f'mean of {n_agents} agents'),
           (Patch(facecolor=BLUE, alpha=0.15, linewidth=0, label='range across agents' if args.band == 'minmax' else '$\\pm$1 SD across agents') if args.spread == 'band'
            else Line2D([], [], color=BLUE_LIGHT, linewidth=0.9, label='single agent')),
           Line2D([], [], color=TEXT2, linewidth=0, marker='|', markersize=7, label='visited beliefs'),
           ]
fig.canvas.draw()
legA_bb = legA.get_window_extent().transformed(fig.transFigure.inverted())
fig.legend(handles=handles, loc='center', bbox_to_anchor=(0.66, (legA_bb.y0 + legA_bb.y1) / 2), ncol=2, frameon=False, fontsize=7) # vertically centred on the panel A legend

for ext in ['png', 'pdf']:
    fig.savefig(os.path.join(args.out_dir, f'pomdp_main_figure_v2_visited_norm_minmax_{tag}.{ext}'), dpi=300)
print('Wrote', os.path.join(args.out_dir, f'pomdp_main_figure_v2_visited_norm_minmax_{tag}.png/.pdf'))
