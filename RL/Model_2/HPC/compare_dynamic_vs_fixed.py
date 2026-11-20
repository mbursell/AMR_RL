#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compare every learned (dynamic) POMDP policy with the best fixed treatment policy, sim by sim.

All policies were evaluated on the same 100 seeded sims (seed 12345 + sim), so for each learned policy the
per-sim difference (learned - fixed) removes the sim-to-sim variation in epidemics. For each run:
    net difference   = learned reward - fixed reward          (learned reward is net of sampling cost)
    sampling cost    = sampling cost x surveillance level    (what the learned policy paid to sample)
    gross difference = net difference + sampling cost        (value of acting on surveillance before paying for it)
with 95% CIs over the paired sims.

Two fixed baselines are compared, both with the same fixed treatment level:
    fixed       no surveillance (pays no sampling cost)
    fixed_all   surveys every infection at every step (pays the full sampling cost, 1 x cost per step)
With a fixed treatment the epidemic does not depend on surveillance, so on the same seeded sims
fixed_all reward = fixed reward - sampling cost, and the net difference vs fixed_all = net difference vs fixed + cost.
(Checked against a run's own fixed_all_per_sim_results.csv when it used the same treatment level.)

Best fixed policy: the fixed treatment level with the highest mean reward in results_fixed_treat_sweep
(fixed_treat_sweep.py, same setup and sims). If a fitness combo has no sweep results, the fixed policy each run
already evaluated (fixed_treat from the params file, NOT re-optimized in this setup) is used and flagged.

Outputs (in --out_dir):
    dynamic_vs_fixed_per_run.csv    one row per learned policy
    dynamic_vs_fixed_table.csv      one row per fit combo x sampling cost, over replicates
    fixed_treat_curve.csv/.png      mean reward of every fixed treatment level (if the sweep exists)
    dynamic_vs_fixed.png/.pdf       reward difference vs sampling cost (vs no-surveillance and vs survey-everyone
                                    baselines), one panel per fit combo

Usage:
    python compare_dynamic_vs_fixed.py                       # fc=0.2/fb=0.8 and fc=0.8/fb=0.2
    python compare_dynamic_vs_fixed.py --combos 0.2,0.8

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
parser.add_argument("--pomdp_dir", type=str, default="results_surveil_cost_sweep")
parser.add_argument("--fixed_dir", type=str, default="results_fixed_treat_sweep")
parser.add_argument("--combos", type=str, nargs='+', default=['0.2,0.8', '0.8,0.2'], help="fit_cost,fit_benefit pairs to include")
parser.add_argument("--out_dir", type=str, default="results_surveil_cost_sweep")
args = parser.parse_args()
combos = [tuple(float(x) for x in c.split(',')) for c in args.combos]

def mean_ci(x):

    x = np.asarray(x, dtype=float)
    half = 1.96 * np.std(x, ddof=1) / np.sqrt(len(x))
    return np.mean(x), np.mean(x) - half, np.mean(x) + half

# ---- Fixed policies: every treatment level evaluated in this setup ----
fixed_curves, best_fixed = [], {}
for f in glob.glob(os.path.join(args.fixed_dir, '*', 'fixed_per_sim_results.csv')):
    m = re.search(r'fc=([\d.]+)_fb=([\d.]+)_treat=([\d.]+)', f)
    if not m:
        continue
    d = pd.read_csv(f)
    fixed_curves.append({'fit_cost': float(m[1]), 'fit_benefit': float(m[2]), 'treat': float(m[3]),
                         'mean_reward': d.reward.mean(), 'n_sims': len(d), 'file': f})
fixed_curves = pd.DataFrame(fixed_curves)
if len(fixed_curves):
    fixed_curves = fixed_curves.sort_values(['fit_cost', 'fit_benefit', 'treat'])
    fixed_curves.drop(columns='file').to_csv(os.path.join(args.out_dir, 'fixed_treat_curve.csv'), index=False)
    for (fc, fb), g in fixed_curves.groupby(['fit_cost', 'fit_benefit']):
        best = g.loc[g.mean_reward.idxmax()]
        best_fixed[(fc, fb)] = (best.treat, pd.read_csv(best.file).set_index('sim'), 'best of sweep')

# ---- Pair every learned policy with the fixed policy ----
rows = []
for d in sorted(glob.glob(os.path.join(args.pomdp_dir, '*_rep=*'))):
    m = re.search(r'fc=([\d.]+)_fb=([\d.]+)_cost=([\d.]+)_.*rep=(\d+)', d)
    if not m or (float(m[1]), float(m[2])) not in combos:
        continue
    fc, fb, cost, rep = float(m[1]), float(m[2]), float(m[3]), int(m[4])
    dyn_file = os.path.join(d, 'testing_per_sim_results.csv')
    if not os.path.exists(dyn_file):
        print('No learned-policy eval in', d)
        continue
    dyn = pd.read_csv(dyn_file).set_index('sim')
    if (fc, fb) in best_fixed:
        fixed_treat, fix, source = best_fixed[(fc, fb)]
    else:
        own = os.path.join(d, 'fixed_per_sim_results.csv')
        if not os.path.exists(own):
            print('No fixed eval for', d, '(run finish_fixed_eval.py or fixed_treat_sweep.py)')
            continue
        fixed_treat = pd.read_csv(os.path.join(d, 'summary.csv')).fixed_treat.iloc[0] if os.path.exists(os.path.join(d, 'summary.csv')) else np.nan
        fix, source = pd.read_csv(own).set_index('sim'), 'params file (not re-optimized)'
    if not dyn.index.equals(fix.index):
        raise SystemExit(f'Sims are not paired for {d}')
    net = dyn.reward - fix.reward
    fix_all_reward = fix.reward - cost # same epidemics, but pays cost x 1 at every step
    net_all = dyn.reward - fix_all_reward
    own_all = os.path.join(d, 'fixed_all_per_sim_results.csv')
    own_sum = os.path.join(d, 'summary.csv')
    if os.path.exists(own_all) and os.path.exists(own_sum) and np.isclose(pd.read_csv(own_sum).fixed_treat.iloc[0], fixed_treat):
        own = pd.read_csv(own_all).set_index('sim').reward
        if not np.allclose(own.values, fix_all_reward.values, atol=1e-6):
            print(f'WARNING: fixed_all reward in {d} differs from fixed reward - cost (max abs diff {np.max(np.abs(own.values - fix_all_reward.values)):.2g})')
    paid = cost * dyn.surveillance
    gross = net + paid
    row = {'fit_cost': fc, 'fit_benefit': fb, 'surveil_cost': cost, 'rep': rep,
           'fixed_treat': fixed_treat, 'fixed_source': source,
           'dynamic_reward': dyn.reward.mean(), 'fixed_reward': fix.reward.mean(), 'fixed_all_reward': fix_all_reward.mean(),
           'dynamic_surveillance': dyn.surveillance.mean(), 'dynamic_treatment': dyn.treatment.mean(),
           'sampling_cost_paid': paid.mean()}
    for name, x in [('net_diff', net), ('gross_diff', gross), ('net_diff_all', net_all)]:
        row[name], row[name + '_ci_low'], row[name + '_ci_high'] = mean_ci(x)
    rows.append(row)
runs = pd.DataFrame(rows)
if runs.empty:
    raise SystemExit('No runs to compare')
runs['outcome'] = np.select([runs.net_diff_ci_low > 0, runs.net_diff_ci_high < 0], ['learned better', 'fixed better'], 'no difference')
runs['outcome_all'] = np.select([runs.net_diff_all_ci_low > 0, runs.net_diff_all_ci_high < 0], ['learned better', 'fixed_all better'], 'no difference')
runs.to_csv(os.path.join(args.out_dir, 'dynamic_vs_fixed_per_run.csv'), index=False)

table = runs.groupby(['fit_cost', 'fit_benefit', 'surveil_cost']).agg(
    n_reps=('rep', 'count'), fixed_treat=('fixed_treat', 'first'), fixed_source=('fixed_source', 'first'),
    fixed_reward=('fixed_reward', 'first'), dynamic_reward=('dynamic_reward', 'mean'),
    net_diff=('net_diff', 'mean'), net_diff_sd=('net_diff', 'std'), gross_diff=('gross_diff', 'mean'),
    sampling_cost_paid=('sampling_cost_paid', 'mean'), surveillance=('dynamic_surveillance', 'mean'),
    reps_learned_better=('outcome', lambda o: (o == 'learned better').sum()),
    reps_no_difference=('outcome', lambda o: (o == 'no difference').sum()),
    reps_fixed_better=('outcome', lambda o: (o == 'fixed better').sum()),
    fixed_all_reward=('fixed_all_reward', 'mean'),
    net_diff_all=('net_diff_all', 'mean'), net_diff_all_sd=('net_diff_all', 'std'),
    reps_learned_better_all=('outcome_all', lambda o: (o == 'learned better').sum()),
    reps_no_difference_all=('outcome_all', lambda o: (o == 'no difference').sum()),
    reps_fixed_all_better=('outcome_all', lambda o: (o == 'fixed_all better').sum())).reset_index()
table.to_csv(os.path.join(args.out_dir, 'dynamic_vs_fixed_table.csv'), index=False)
pd.set_option('display.width', 200)
print(table.drop(columns=['fixed_source']).round(4).to_string(index=False))
for (fc, fb), g in table.groupby(['fit_cost', 'fit_benefit']):
    print(f'fc={fc} fb={fb}: fixed baseline = treat {g.fixed_treat.iloc[0]} ({g.fixed_source.iloc[0]})')

# ---- Plots ----
TEXT, TEXT2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
NET, GROSS, ALL = '#2a78d6', '#eb6834', '#1baf7a' # categorical slots 1-3
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'font.size': 8.5,
                     'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2, 'ytick.color': TEXT2,
                     'axes.spines.top': False, 'axes.spines.right': False})

costs = sorted(runs.surveil_cost.unique())
linthresh = min([c for c in costs if c > 0], default=1e-3)
present = [c for c in combos if ((runs.fit_cost == c[0]) & (runs.fit_benefit == c[1])).any()]
fig, axs = plt.subplots(1, len(present), figsize=(4.3 * len(present), 3.8), squeeze=False)
for ax, (fc, fb) in zip(axs[0], present):
    r = runs[(runs.fit_cost == fc) & (runs.fit_benefit == fb)]
    t = table[(table.fit_cost == fc) & (table.fit_benefit == fb)]
    ax.axhline(0, color=TEXT2, linewidth=1)
    # replicates: net difference with paired 95% CI, spread sideways so they don't overlap
    offsets = {rep: (i - (r.rep.nunique() - 1) / 2) * 0.09 for i, rep in enumerate(sorted(r.rep.unique()))}
    x = [c * np.exp(offsets[rep]) if c > 0 else offsets[rep] * linthresh * 2 for c, rep in zip(r.surveil_cost, r.rep)]
    ax.errorbar(x, r.net_diff, yerr=[r.net_diff - r.net_diff_ci_low, r.net_diff_ci_high - r.net_diff],
                fmt='o', markersize=3.5, color=NET, alpha=0.5, elinewidth=1, capsize=0, label='single replicate vs no surveillance (95% CI)')
    # replicates vs the survey-everyone baseline, offset the other way so they sit beside the no-surveillance ones
    x_all = [c * np.exp(offsets[rep] + 0.045) if c > 0 else (offsets[rep] + 0.045) * linthresh * 2 for c, rep in zip(r.surveil_cost, r.rep)]
    ax.errorbar(x_all, r.net_diff_all, yerr=[r.net_diff_all - r.net_diff_all_ci_low, r.net_diff_all_ci_high - r.net_diff_all],
                fmt='s', markersize=3, color=ALL, alpha=0.5, elinewidth=1, capsize=0)
    ax.plot(t.surveil_cost, t.net_diff_all, color=ALL, linewidth=2.2, label='mean vs survey-everyone (net)')
    ax.plot(t.surveil_cost, t.gross_diff, color=GROSS, linewidth=2, linestyle=(0, (4, 2)),
            label='mean vs no surveillance, before paying for sampling')
    ax.plot(t.surveil_cost, t.net_diff, color=NET, linewidth=2.2, label='mean vs no surveillance (net)')
    ax.set_xscale('symlog', linthresh=linthresh)
    ax.set_xticks(costs)
    ax.set_xticklabels([f'{c:g}' for c in costs], rotation=45)
    ax.minorticks_off()
    ax.set_xlabel('Sampling cost')
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    src = '' if t.fixed_source.iloc[0] == 'best of sweep' else ' (not re-optimized)'
    ax.set_title(f'Fitness cost {fc:g}, benefit {fb:g}\nvs. fixed treatment = {t.fixed_treat.iloc[0]:g}{src}',
                 fontsize=9, color=TEXT, loc='left')
axs[0, 0].set_ylabel('Reward per step: learned − fixed baseline')
axs[0, 0].legend(frameon=False, fontsize=6.5, loc='upper left')
fig.suptitle('Learned policy vs. fixed treatment: no surveillance / survey everyone\n(same 100 simulated epidemics)', fontsize=9.5, color=TEXT)
fig.tight_layout()
for ext in ['png', 'pdf']:
    fig.savefig(os.path.join(args.out_dir, f'dynamic_vs_fixed.{ext}'), dpi=300)

if len(fixed_curves):
    fc_present = [c for c in combos if ((fixed_curves.fit_cost == c[0]) & (fixed_curves.fit_benefit == c[1])).any()]
    fig, axs = plt.subplots(1, len(fc_present), figsize=(3.6 * len(fc_present), 3.2), squeeze=False)
    for ax, (fc, fb) in zip(axs[0], fc_present):
        g = fixed_curves[(fixed_curves.fit_cost == fc) & (fixed_curves.fit_benefit == fb)]
        ax.plot(g.treat, g.mean_reward, color=TEXT2, linewidth=2, marker='o', markersize=3.5)
        best = g.loc[g.mean_reward.idxmax()]
        ax.scatter([best.treat], [best.mean_reward], s=60, facecolor='white', edgecolor=NET, linewidth=2, zorder=5)
        ax.annotate(f'best = {best.treat:g}', (best.treat, best.mean_reward), xytext=(9, 0), textcoords='offset points',
                    ha='left', va='center', fontsize=7.5, color=TEXT)
        ax.set_title(f'Fitness cost {fc:g}, benefit {fb:g}', fontsize=9, color=TEXT, loc='left')
        ax.set_xlabel('Fixed treatment level')
        ax.grid(axis='y', color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axs[0, 0].set_ylabel('Mean reward per decision')
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(args.out_dir, f'fixed_treat_curve.{ext}'), dpi=300)
print('Wrote results to', args.out_dir)
