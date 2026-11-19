#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model 3 (two beliefs: rho and f_c) against its ablation (f_c belief masked from the actor and critics, --no-fcost-belief):

    ablation_table.csv / .md / .tex   one row per sampling cost: average step reward, fraction sampled, treatment rate, rho belief error and value of
                                      information for the full model and the ablation (mean over agents, SD in brackets in the .md/.tex), the paired
                                      difference (full - ablation) with its standard error over agents, and the number of agents (pairs) where the full model wins.
                                      Agents are paired by sampling cost and replicate number; both runs use the same seeded evaluation epidemics.
    fig3_policy_by_fit_cost_ablation  (A-D) learned treatment and (E-H) learned surveillance against the TRUE fitness cost f_c at each sampling cost,
                                      full model (blue) against the ablation (orange): thick line = mean over agents, band = range over agents,
                                      dashed black = equilibrium-optimal fixed treatment (treatment panels), styled like the manuscript's Figs 4-5.

Usage (from the repository root):
    python HPC/plot_model3_ablation.py --full_dir ~/Desktop/results_surveil_rho_fcost21_fb0.5_1000ep_T200_gamma0.8 \
        --ablation_dir ~/Desktop/model3_no_fcost/results_surveil_rho_nofcbelief_fb0.5_1000ep_T200_gamma0.8 \
        --eq_table equilibrium_opt_treat_fb0.5.csv --out_dir results_figures_model3_ablation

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
from matplotlib.lines import Line2D

parser = argparse.ArgumentParser()
parser.add_argument("--full_dir", required=True)
parser.add_argument("--ablation_dir", required=True)
parser.add_argument("--eq_table", default=None)
parser.add_argument("--focus_cost", type=float, default=0.01, help="sampling cost of the single-cost figures (as omega = 0.01 in Fig 4A of the manuscript)")
parser.add_argument("--out_dir", default="results_figures_model3_ablation")
args = parser.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

def load(results_dir):
    runs, by_cost = [], []
    for f in sorted(glob.glob(os.path.join(results_dir, '*', 'summary.csv'))):
        s = pd.read_csv(f)
        runs.append(s)
        g = os.path.join(os.path.dirname(f), 'testing_by_fit_cost.csv')
        if os.path.exists(g):
            d = pd.read_csv(g)
            d['surveil_cost'], d['agent'] = s['surveil_cost'].iloc[0], int(s['rep'].iloc[0])
            h = os.path.join(os.path.dirname(f), 'learned_vs_fixed_by_fit_cost.csv')
            if os.path.exists(h):
                d = d.merge(pd.read_csv(h)[['fit_cost', 'reward_mean_fixed']], on='fit_cost', how='left') # fixed (equilibrium-optimal) policy on the same epidemics
            by_cost.append(d)
    return pd.concat(runs, ignore_index=True), pd.concat(by_cost, ignore_index=True)

full, full_fc = load(args.full_dir)
abl, abl_fc = load(args.ablation_dir)
costs = sorted(full['surveil_cost'].unique())
eq = pd.read_csv(args.eq_table) if args.eq_table else None

# ---------------------------------------------------------------- table
metrics = [('dynamic_reward', 'Reward'), ('dynamic_surveillance', 'Fraction sampled'), ('dynamic_treatment', 'Treatment rate'),
           ('dynamic_belief_error', 'Rho belief error'), ('voi_reward', 'Value of information')]
m = full.merge(abl, on=['surveil_cost', 'rep'], suffixes=('_full', '_abl'))
rows = []
for c in costs:
    g = m[m.surveil_cost == c]
    r = {'sampling_cost': c, 'n_agents': len(g)}
    for col, name in metrics:
        d = g[col + '_full'] - g[col + '_abl']
        r.update({f'{name} full': g[col + '_full'].mean(), f'{name} full SD': g[col + '_full'].std(),
                  f'{name} ablation': g[col + '_abl'].mean(), f'{name} ablation SD': g[col + '_abl'].std(),
                  f'{name} diff': d.mean(), f'{name} diff SE': d.std() / np.sqrt(len(d)), f'{name} agents full better': int((d > 0).sum()) if name != 'Rho belief error' else int((d < 0).sum())})
    rows.append(r)
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(args.out_dir, 'ablation_table.csv'), index=False)

def cell(r, name, nd=3):
    return (f'{r[name + " full"]:.{nd}f} ({r[name + " full SD"]:.{nd}f})', f'{r[name + " ablation"]:.{nd}f} ({r[name + " ablation SD"]:.{nd}f})',
            f'{r[name + " diff"]:+.{nd}f} ({r[name + " diff SE"]:.{nd}f})')
shown = [x for x in metrics if x[1] != 'Treatment rate'] # treatment rate stays in the csv; the md/tex tables show the four main columns
md = ['| Sampling cost ω | ' + ' | '.join(f'{n}: full | {n}: no f_c belief | {n}: difference (SE)' for _, n in shown) + ' | Agents where full wins on reward |',
      '|' + '---|' * (2 + 3 * len(shown))]
tex = [r'\begin{tabular}{l' + 'rrr' * len(shown) + 'r}', r'\hline',
       r'$\omega$ & ' + ' & '.join(r'\multicolumn{3}{c}{' + n + '}' for _, n in shown) + r' & Wins \\',
       ' & ' + ' & '.join('Full & No $f_c$ & Diff.' for _ in shown) + r' & \\', r'\hline']
for _, r in tab.iterrows():
    cells = [cell(r, n) for _, n in shown]
    md.append(f'| {r.sampling_cost:g} | ' + ' | '.join(' | '.join(c) for c in cells) + f' | {int(r["Reward agents full better"])}/{int(r.n_agents)} |')
    tex.append(f'{r.sampling_cost:g} & ' + ' & '.join(' & '.join(c) for c in cells) + f' & {int(r["Reward agents full better"])}/{int(r.n_agents)}' + r' \\')
allr = (m.dynamic_reward_full - m.dynamic_reward_abl)
md.append(f'\nAll {len(allr)} agent pairs: reward difference (full - no f_c belief) {allr.mean():+.4f} (SE {allr.std() / np.sqrt(len(allr)):.4f}); full model better in {(allr > 0).sum()}.')
tex += [r'\hline', r'\end{tabular}']
open(os.path.join(args.out_dir, 'ablation_table.md'), 'w').write('\n'.join(md) + '\n')
open(os.path.join(args.out_dir, 'ablation_table.tex'), 'w').write('\n'.join(tex) + '\n')
print('\n'.join(md))

# ---------------------------------------------------------------- figure
BLUE, ORANGE, CRIMSON = '#2a78d6', '#e08a1e', '#d81b4f'
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 7,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'axes.labelweight': 'bold', 'axes.labelsize': 7, 'axes.labelpad': 2,
    'axes.titlesize': 7.5, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.titlepad': 5,
    'xtick.color': INK2, 'ytick.color': INK2, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8,
    'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'legend.frameon': False, 'legend.fontsize': 6.5, 'mathtext.default': 'it',
})
FC = r'$f_c$'

def band(ax, frame, y, color, linestyle='-', alpha=0.15, marker=None):
    g = frame.groupby('fit_cost')[y]
    mean, lo, hi = g.mean(), g.min(), g.max()
    ax.fill_between(mean.index, lo, hi, color=color, alpha=alpha, linewidth=0)
    ax.plot(mean.index, mean.values, color=color, linewidth=2.2, linestyle=linestyle, zorder=3, marker=marker, markersize=3.2, markeredgewidth=0, **({} if linestyle == '-' else {'dash_capstyle': 'round'}))

fig, axs = plt.subplots(2, len(costs), figsize=(6.5, 3.8), squeeze=False)
for ci, c in enumerate(costs):
    f, a = full_fc[full_fc.surveil_cost == c], abl_fc[abl_fc.surveil_cost == c]
    ax = axs[0][ci]
    if eq is not None:
        ax.plot(eq['fit_cost'], eq['opt_treat'], color=INK, linewidth=1.5, linestyle=(0, (3.5, 2)), zorder=2)
    band(ax, a, 'treatment_mean', ORANGE)
    band(ax, f, 'treatment_mean', BLUE)
    ax.set_title('ABCD'[ci] + f'  Treatment, ω = {c:g}')
    ax.set_ylim(0, 0.9)
    if ci == 0:
        ax.set_ylabel('Treatment rate')
    ax = axs[1][ci]
    band(ax, a, 'surveillance_mean', ORANGE)
    band(ax, f, 'surveillance_mean', BLUE)
    ax.set_title('EFGH'[ci] + f'  Surveillance, ω = {c:g}')
    ax.set_ylim(bottom=0)
    ax.set_xlabel(f'True {FC}')
    if ci == 0:
        ax.set_ylabel('Fraction sampled')
    for ax in (axs[0][ci], axs[1][ci]):
        ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(['0.0', '0.5', '1.0'])
fig.tight_layout(h_pad=1.6, w_pad=0.8)
n_agents = int(full.groupby('surveil_cost').size().min())
n_abl = int(abl.groupby('surveil_cost').size().min())
fig.legend(handles=[Line2D([0], [0], color=BLUE, linewidth=2.2, label=f'Model 3, full (mean of {n_agents} agents)'),
                    Line2D([0], [0], color=ORANGE, linewidth=2.2, label=f'Model 3 without {FC} belief (mean of {n_abl} agents)'),
                    Line2D([0], [0], color=INK, linewidth=1.5, linestyle=(0, (3.5, 2)), label='Equilibrium-optimal fixed treatment')],
           loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.045), handlelength=2.6, columnspacing=1.8)
fig.text(0.5, -0.085, 'Bands show the range over agents. Vertical axes differ between surveillance panels.', ha='center', fontsize=6.5, color=INK2)
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(args.out_dir, 'fig3_policy_by_fit_cost_ablation.' + ext), dpi=300, bbox_inches='tight')
print('Wrote', args.out_dir)

# ---------------------------------------------------------------- figure: reward by true fitness cost
fig, axs = plt.subplots(2, len(costs), figsize=(6.5, 3.8), squeeze=False, sharex=True)
for ci, c in enumerate(costs):
    f, a = full_fc[full_fc.surveil_cost == c], abl_fc[abl_fc.surveil_cost == c]
    ax = axs[0][ci]
    fx = f.groupby('fit_cost').reward_mean_fixed.mean()
    ax.plot(fx.index, fx.values, color=INK, linewidth=1.5, linestyle=(0, (3.5, 2)), zorder=2)
    band(ax, a, 'reward_mean', ORANGE)
    band(ax, f, 'reward_mean', BLUE)
    ax.set_title('ABCD'[ci] + f'  Reward, ω = {c:g}')
    if ci == 0:
        ax.set_ylabel('Average reward per decision step')
    ax = axs[1][ci]
    ax.axhline(0, color=INK2, linewidth=0.8, zorder=1)
    for frame, color in [(a, ORANGE), (f, BLUE)]:
        d = frame.assign(gain=frame.reward_mean - frame.reward_mean_fixed)
        band(ax, d, 'gain', color)
    ax.set_title('EFGH'[ci] + f'  Learned − fixed, ω = {c:g}')
    ax.set_xlabel(f'True {FC}')
    if ci == 0:
        ax.set_ylabel('Reward: learned − fixed')
    for ax in (axs[0][ci], axs[1][ci]):
        ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(['0.0', '0.5', '1.0'])
fig.tight_layout(h_pad=1.6, w_pad=0.8)
fig.legend(handles=[Line2D([0], [0], color=BLUE, linewidth=2.2, label=f'Model 3, full (mean of {n_agents} agents)'),
                    Line2D([0], [0], color=ORANGE, linewidth=2.2, label=f'Model 3 without {FC} belief (mean of {n_abl} agents)'),
                    Line2D([0], [0], color=INK, linewidth=1.5, linestyle=(0, (3.5, 2)), label='Equilibrium-optimal fixed treatment')],
           loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.045), handlelength=2.6, columnspacing=1.8)
fig.text(0.5, -0.085, 'Bands show the range over agents. Rewards are net of sampling costs; the fixed policy pays none.', ha='center', fontsize=6.5, color=INK2)
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(args.out_dir, 'fig3b_reward_by_fit_cost_ablation.' + ext), dpi=300, bbox_inches='tight')
print('Wrote', args.out_dir)

# ---------------------------------------------------------------- single-cost figure (omega = --focus_cost): treatment, surveillance, reward
# colour identifies the model in every panel: blue = full Model 3, orange = Model 3 without the f_c belief; dashed black = equilibrium-optimal fixed treatment
c = args.focus_cost
f, a = full_fc[full_fc.surveil_cost == c], abl_fc[abl_fc.surveil_cost == c]
fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.6))
if eq is not None:
    axs[0].plot(eq['fit_cost'], eq['opt_treat'], color=INK, linewidth=1.5, linestyle=(0, (3.5, 2)), zorder=2)
fx = f.groupby('fit_cost').reward_mean_fixed.mean()
axs[2].plot(fx.index, fx.values, color=INK, linewidth=1.5, linestyle=(0, (3.5, 2)), zorder=2)
for ax, y in zip(axs, ['treatment_mean', 'surveillance_mean', 'reward_mean']):
    band(ax, a, y, ORANGE)
    band(ax, f, y, BLUE)
    ax.set_xlabel(f'True {FC}')
    ax.set_xlim(-0.03, 1.03)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(['0.0', '0.5', '1.0'])
axs[0].set_title('A  Treatment'); axs[0].set_ylabel('Treatment rate'); axs[0].set_ylim(0, 0.9)
axs[1].set_title('B  Surveillance'); axs[1].set_ylabel('Fraction sampled'); axs[1].set_ylim(bottom=0)
axs[2].set_title('C  Reward'); axs[2].set_ylabel('Average reward per decision step')
fig.tight_layout(w_pad=1.0)
fig.legend(handles=[Line2D([0], [0], color=BLUE, linewidth=2.2, label=f'Model 3, full (mean of {n_agents} agents)'),
                    Line2D([0], [0], color=ORANGE, linewidth=2.2, label=f'Model 3 without {FC} belief (mean of {n_abl} agents)'),
                    Line2D([0], [0], color=INK, linewidth=1.5, linestyle=(0, (3.5, 2)), label='Equilibrium-optimal fixed (A, C)')],
           loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.09), handlelength=2.6, columnspacing=1.6)
for ext in ('png', 'pdf'): # omega and the band definition are given in the caption
    fig.savefig(os.path.join(args.out_dir, f'fig3_treat_surveil_reward_omega{c:g}.' + ext), dpi=300, bbox_inches='tight')
print('Wrote combined figure for omega', c)

# ---------------------------------------------------------------- results table: fixed, ablation and full model at every sampling cost
def high_gain(frame, agent_runs):
    h = frame[frame.fit_cost >= 0.7].groupby(['surveil_cost', 'agent']).apply(lambda d: (d.reward_mean - d.reward_mean_fixed).mean(), include_groups=False)
    return h
hg_full, hg_abl = high_gain(full_fc, full), high_gain(abl_fc, abl)
trows = []
for c in costs:
    fr, ab = full[full.surveil_cost == c], abl[abl.surveil_cost == c]
    trows.append({'sampling_cost': c, 'policy': 'Equilibrium-optimal fixed', 'reward': fr.fixed_reward.mean(), 'reward_sd': fr.fixed_reward.std(), 'gain': np.nan, 'gain_se': np.nan,
                  'agents_beating_fixed': '', 'sampled': 0.0, 'sampled_sd': np.nan, 'rho_error': np.nan, 'rho_error_sd': np.nan, 'gain_high_fc': np.nan, 'gain_high_fc_se': np.nan})
    for name, d, hg in [('Model 3 without f_c belief', ab, hg_abl), ('Model 3, full', fr, hg_full)]:
        h = hg.loc[c]
        trows.append({'sampling_cost': c, 'policy': name, 'reward': d.dynamic_reward.mean(), 'reward_sd': d.dynamic_reward.std(), 'gain': d.diff_reward.mean(),
                      'gain_se': d.diff_reward.std() / np.sqrt(len(d)), 'agents_beating_fixed': f'{int((d.diff_ci_low > 0).sum())}/{len(d)}', 'sampled': d.dynamic_surveillance.mean(),
                      'sampled_sd': d.dynamic_surveillance.std(), 'rho_error': d.dynamic_belief_error.mean(), 'rho_error_sd': d.dynamic_belief_error.std(),
                      'gain_high_fc': h.mean(), 'gain_high_fc_se': h.std() / np.sqrt(len(h))})
rt = pd.DataFrame(trows)
rt.to_csv(os.path.join(args.out_dir, 'results_table_all_costs.csv'), index=False)
def fmt(x, sd=None, nd=3, sign=False):
    if pd.isna(x):
        return '–'
    t = f'{x:+.{nd}f}' if sign else f'{x:.{nd}f}'
    return t if sd is None or pd.isna(sd) else f'{t} ({sd:.{nd}f})'
cols = ['ω', 'Reward (SD)', 'Gain over fixed (SE)', 'Agents significantly above fixed', 'Fraction sampled (SD)', 'Gain at f_c ≥ 0.7 (SE)']
fixed_reward = rt[rt.policy == 'Equilibrium-optimal fixed'].reward.mean()
md = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
tex = [r'\begin{tabular}{lrrrrr}', r'\hline', ' & '.join(['$\\omega$', 'Reward', 'Gain over fixed', 'Agents above fixed', 'Fraction sampled', r'Gain, $f_c \geq 0.7$']) + r' \\', r'\hline']
for section in ['Model 3, full', 'Model 3 without f_c belief']:
    md.append(f'| **{section}** |' + ' |' * (len(cols) - 1))
    tex += [r'\multicolumn{6}{l}{\textbf{' + section.replace('f_c', '$f_c$') + r'}} \\']
    for _, r in rt[rt.policy == section].iterrows():
        cells = [f'{r.sampling_cost:g}', fmt(r.reward, r.reward_sd), fmt(r.gain, r.gain_se, sign=True), r.agents_beating_fixed or '–', fmt(r.sampled, r.sampled_sd),
                 fmt(r.gain_high_fc, r.gain_high_fc_se, sign=True)]
        md.append('| ' + ' | '.join(cells) + ' |')
        tex.append(' & '.join(cells) + r' \\')
    tex.append(r'\hline')
md.append(f'\nEquilibrium-optimal fixed treatment: reward {fixed_reward:.3f} at every sampling cost (it pays no sampling cost). Gain = reward minus fixed reward on the same seeded epidemics; "Agents significantly above fixed" = agents whose own 95% interval over their evaluation epidemics excludes zero; mean over 5 agents per cost.')
tex += [r'\end{tabular}']
open(os.path.join(args.out_dir, 'results_table_all_costs.md'), 'w').write('\n'.join(md) + '\n')
open(os.path.join(args.out_dir, 'results_table_all_costs.tex'), 'w').write('\n'.join(tex) + '\n')
print('\n'.join(md))
