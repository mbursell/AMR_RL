#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Learned surveillance over the (belief mean, belief entropy) plane for every fitness cost x fitness benefit combination of the grid sweep
(run_surveil_fitgrid_sweep.sh). One figure per combination plus an overview grid.

Same analysis as supplemental/probe_heatmap.py (Supplementary Fig S2): beliefs are Beta(mu * m, (1 - mu) * m) discretized onto the 21-point rho grid, with
mu from 0.025 to 0.975 in steps of 0.025 and the concentration m (the effective number of sampled hosts) on a logarithmic grid from 2 to 3000. Each belief has a belief
mean (= mu) and a normalized entropy (Shannon entropy / ln 21). The deterministic surveillance (fraction of infected sampled) of each trained agent is interpolated
onto a regular entropy grid for every mean (blank where that entropy cannot be reached with that mean; entropies below --ymin are not shown, because beliefs
with a mean between grid values cannot be sharper than about 0.23) and averaged over the agents of the combination. The beliefs the agents hold in evaluation
(decisions after the first) are overlaid as dots. One logarithmic colour scale (1e-4 to 1) is shared by all figures.

Usage (needs tensorflow and the repository code; run from the repository root or from the folder holding Final_OO_SAC_XSR_surveil_rho.py):
    python plot_surveil_fitgrid_belief_heatmaps.py --results_dir results_surveil_fitgrid_cost0.01_T200_gamma0.8 --out_dir results_surveil_fitgrid_cost0.01_T200_gamma0.8/belief_heatmaps

Outputs (in --out_dir):
    belief_heatmap_fc=<fit_cost>_fb=<fit_benefit>.png/.pdf    one per combination
    belief_heatmap_grid.png/.pdf                              all combinations, fitness cost along x, fitness benefit up y
    belief_heatmap_data.csv                                   surveillance per agent, mean and concentration (all combinations)

@author: maddybursell
"""

# [Final_Manuscript] find the repo root (the folder holding Simulation/) and make its shared modules importable from any working directory
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while _d != _os.path.dirname(_d) and not _os.path.isdir(_os.path.join(_d, 'Simulation')): _d = _os.path.dirname(_d)
for _p in ('Simulation', 'Fixed_Treatment', 'RL/Model_2'): _sys.path.insert(0, _os.path.join(_d, _p))
import os
import sys
import glob
import re
import shutil
import tempfile
import argparse
import numpy as np
import pandas as pd
from scipy.stats import beta
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
here = os.path.dirname(os.path.abspath(__file__))
for d in (here, os.path.dirname(here)): # this folder or the repository root
    sys.path.insert(0, d)
from Final_OO_SAC_XSR_surveil_rho import SAC

parser = argparse.ArgumentParser()
parser.add_argument("--results_dir", type=str, required=True)
parser.add_argument("--out_dir", type=str, required=True)
parser.add_argument("--surveil_cost", type=float, default=0.01)
parser.add_argument("--n_conc", type=int, default=120)
parser.add_argument("--max_m", type=float, default=3000.0)
parser.add_argument("--mu_step", type=float, default=0.025)
parser.add_argument("--ymin", type=float, default=0.23)
parser.add_argument("--n_dots", type=int, default=400, help="visited beliefs drawn per panel")
parser.add_argument("--cmap", type=str, default="viridis")
parser.add_argument("--belief_drift_sd", type=float, default=0.05, help="must match the value used in training")
args = parser.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

tmp = tempfile.mkdtemp()
sac = SAC(seed=0, belief_drift_sd=args.belief_drift_sd, output_dir=os.path.join(tmp, 'q'))
vals = sac.belief_vals
n = len(vals)
half = (vals[1] - vals[0]) / 2
edges = np.clip(np.concatenate([[vals[0] - half], (vals[:-1] + vals[1:]) / 2, [vals[-1] + half]]), 0, 1)
mus = np.round(np.arange(args.mu_step, 1 - args.mu_step + 1e-9, args.mu_step), 3)
concs = np.geomspace(2.0, args.max_m, args.n_conc)

def norm_entropy(b):

    with np.errstate(divide='ignore', invalid='ignore'):
        return np.nansum(-b * np.log(b), axis=1) / np.log(n)

beliefs, meta = [], []
for mu in mus:
    for m in concs:
        b = np.clip(np.diff(beta.cdf(edges, mu * m, (1 - mu) * m)), 0, None)
        beliefs.append(b / b.sum())
        meta.append((mu, m))
beliefs = np.array(beliefs)
ent = norm_entropy(beliefs)

rows, visited = [], {}
for d in sorted(glob.glob(os.path.join(args.results_dir, '*_rep=*'))):
    mt = re.search(r'fc=([\d.]+)_fb=([\d.]+)_cost=([\d.]+)_.*rep=(\d+)', d)
    if not mt or abs(float(mt[3]) - args.surveil_cost) > 1e-9 or not os.path.exists(os.path.join(d, 'actor.weights.h5')):
        continue
    fc, fb, rep = round(float(mt[1]), 4), round(float(mt[2]), 4), int(mt[4])
    sac.actor_model.load_weights(os.path.join(d, 'actor.weights.h5'))
    ql = pd.read_csv(os.path.join(d, 'QL_params.csv'), dtype=str).set_index('param')['value']
    sac.surveil_scale = ql.get('surveil_scale', 'log')
    sac.surveil_min = float(ql.get('surveil_min', 1e-4))
    actions = sac.env_actions(sac.policy(beliefs.astype(np.float32), deterministic=True)[0].numpy())
    for i, (mu, m) in enumerate(meta):
        rows.append({'fit_cost': fc, 'fit_benefit': fb, 'rep': rep, 'mean': mu, 'concentration': m, 'entropy': ent[i], 'surveil': actions[i, 0]})
    v = pd.read_csv(os.path.join(d, 'testing_visited_beliefs.csv'), usecols=['time', 'belief_mean', 'belief_entropy'])
    visited.setdefault((fc, fb), []).append(v[v.time > 0])
shutil.rmtree(tmp, ignore_errors=True)
if not rows:
    raise SystemExit('No runs at sampling cost %g found in %s' % (args.surveil_cost, args.results_dir))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(args.out_dir, 'belief_heatmap_data.csv'), index=False)

ygrid = np.linspace(0.0, 1.0, 101)
mu_edges = np.concatenate([mus - args.mu_step / 2, [mus[-1] + args.mu_step / 2]])
y_edges = np.concatenate([ygrid - 0.005, [ygrid[-1] + 0.005]])
rng_seed = 0
TEXT, BG = '#262626', '#eaeaf2'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'font.size': 9, 'axes.edgecolor': BG, 'axes.labelcolor': TEXT,
                     'xtick.color': TEXT, 'ytick.color': TEXT})
norm = LogNorm(vmin=1e-4, vmax=1.0)

def draw(ax, fc, fb, small=False):

    """ Heatmap of one combination on ax; returns the pcolormesh """

    sub = df[(df.fit_cost == fc) & (df.fit_benefit == fb)]
    mean_s = sub.groupby(['mean', 'concentration'])[['entropy', 'surveil']].mean().reset_index()
    Z = np.full((len(ygrid), len(mus)), np.nan)
    for j, mu in enumerate(mus):
        g = mean_s[np.isclose(mean_s['mean'], mu)].sort_values('entropy')
        Z[:, j] = np.interp(ygrid, g.entropy.values, g.surveil.values, left=np.nan, right=np.nan)
    pc = ax.pcolormesh(mu_edges, y_edges, np.ma.masked_invalid(Z), cmap=args.cmap, norm=norm, shading='flat')
    vis = pd.concat(visited[(fc, fb)], ignore_index=True)
    vis = vis.sample(min(args.n_dots, len(vis)), random_state=rng_seed)
    ax.scatter(vis.belief_mean, vis.belief_entropy, s=2.5 if small else 7, facecolor='black', edgecolor='white', linewidths=0.2 if small else 0.4, alpha=0.8)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(args.ymin, 1)
    return pc

combos = sorted({(r.fit_cost, r.fit_benefit) for r in df[['fit_cost', 'fit_benefit']].drop_duplicates().itertuples()})
n_agents = df.groupby(['fit_cost', 'fit_benefit']).rep.nunique()
for fc, fb in combos:
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    pc = draw(ax, fc, fb)
    ax.set_xlabel('Belief mean (best estimate of $\\rho$)')
    ax.set_ylabel('Belief uncertainty (entropy)')
    ax.set_title(f'$f_c$ {fc:g}, $f_b$ {fb:g}, $\\omega$ {args.surveil_cost:g} (mean of {n_agents[(fc, fb)]} agents)', loc='left', fontsize=9.5, color=TEXT)
    cb = fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label('Surveillance (fraction of infected sampled, log scale)', fontsize=8)
    cb.ax.tick_params(labelsize=7.5, length=0)
    cb.outline.set_visible(False)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(args.out_dir, f'belief_heatmap_fc={fc:g}_fb={fb:g}.{ext}'), dpi=300)
    plt.close(fig)

costs = sorted({c for c, _ in combos})
bens = sorted({b for _, b in combos}, reverse=True) # highest fitness benefit at the top
def make_grid(name, suptitle):

    """ Overview grid of all combinations; suptitle None = no title inside the image (manuscript version) """

    fig, axs = plt.subplots(len(bens), len(costs), figsize=(2.3 * len(costs) + 1.0, 2.0 * len(bens) + 0.8), squeeze=False)
    for i, fb in enumerate(bens):
        for j, fc in enumerate(costs):
            ax = axs[i, j]
            if (fc, fb) in visited:
                pc = draw(ax, fc, fb, small=True)
            else:
                ax.set_visible(False)
                continue
            ax.set_title(f'$f_c$ {fc:g}, $f_b$ {fb:g}', loc='left', fontsize=7.5, color=TEXT)
            ax.tick_params(labelsize=6.5, length=0)
            if i == len(bens) - 1:
                ax.set_xlabel('Belief mean', fontsize=7.5)
            else:
                ax.set_xticklabels([])
            if j == 0:
                ax.set_ylabel('Entropy', fontsize=7.5)
            else:
                ax.set_yticklabels([])
    if suptitle:
        fig.suptitle(suptitle, fontsize=9, color=TEXT)
    fig.tight_layout(rect=(0, 0, 0.94, 0.96 if suptitle else 1.0))
    cax = fig.add_axes([0.955, 0.12, 0.012, 0.76])
    cb = fig.colorbar(pc, cax=cax)
    cb.set_label('Surveillance (fraction of infected sampled, log scale)', fontsize=8)
    cb.ax.tick_params(labelsize=7, length=0)
    cb.outline.set_visible(False)
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(args.out_dir, f'{name}.{ext}'), dpi=300)

    plt.close(fig)

make_grid('belief_heatmap_grid', f'Learned surveillance over belief mean and entropy (Beta beliefs; mean of agents; $\\omega$ {args.surveil_cost:g}; one logarithmic colour scale; dots = beliefs visited in evaluation)')
make_grid('belief_heatmap_grid_manuscript', None)
print('Wrote', len(combos), 'per-combination figures and the grid to', args.out_dir)
