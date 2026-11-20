#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Combine summary.csv files from the run_surveil_cost_sweep_fc0.2_5rep.sh job array into tables and plots.

Outputs (in results_surveil_cost_sweep/):
    all_summaries.csv              one row per job (fit combo x surveillance cost x rep)
    surveil_cost_sweep_table.csv   one row per fit combo x cost, averaged over replicates:
        dynamic/fixed reward, surveillance, treatment, resistance and belief error (mean and SD across reps),
        dynamic - fixed reward difference, the gross value of the dynamic policy before paying for
        surveillance (diff_reward + surveil_cost * surveillance), and how many reps the dynamic policy
        significantly beat / tied / lost to the fixed policy (paired 95% CI).
    surveil_by_entropy.csv         learned surveillance action vs entropy of the belief state (mean, SD, min, max
                                   across reps) for every fit combo x cost, from each run's opt_surveil_actions_by_entropy.csv
    surveil_by_entropy.png         MAIN FIGURE: surveillance action vs belief entropy, one line per cost, one panel per fit combo
    surveil_by_visited_entropy.csv/.png   same, but for the belief states actually visited by each learned policy
                                   during evaluation (normalized Shannon entropy); per-run bins with fewer than
                                   --min_visited beliefs are dropped
    surveil_policy_by_belief.csv   learned surveillance / treatment for beliefs concentrated at each rho,
                                   averaged over reps, for every fit combo x cost
    surveil_cost_sweep.png         surveillance level, reward difference and belief error vs cost
    surveil_policy_by_belief.png   learned surveillance vs believed rho, one line per cost

Rewards are net of surveillance costs and are average step rewards on the same seeded
evaluation sims for every job. The fixed (no surveillance) policy pays no cost; the fixed_all policy surveys everyone and pays the full cost.

@author: maddybursell
"""

import glob
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--results_dir", type=str, default="results_surveil_cost_sweep")
parser.add_argument("--params_file", type=str, default="params_surveil_cost_sweep.csv")
parser.add_argument("--min_visited", type=int, default=10, help="min visited beliefs for a run's entropy bin to count")
args = parser.parse_args()

files = sorted(glob.glob(args.results_dir + '/*/summary.csv'))
if not files:
    raise SystemExit('No summary.csv files found in ' + args.results_dir)
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df.to_csv(args.results_dir + '/all_summaries.csv', index=False)

# Report jobs that are missing (failed or still running)
keys = ['fit_cost', 'fit_benefit', 'surveil_cost', 'rep']
expected = pd.read_csv(args.params_file)[keys]
missing = expected.merge(df[keys], on=keys, how='left', indicator=True)
missing = missing[missing['_merge'] == 'left_only'].drop(columns='_merge')
print(f'{len(df)} of {len(expected)} jobs finished')
if len(missing):
    print('Missing jobs:')
    print(missing.to_string(index=False))

# Did the dynamic policy beat the fixed one in each rep? (paired 95% CI on the difference)
df['dynamic_better'] = df['diff_ci_low'] > 0
df['fixed_better'] = df['diff_ci_high'] < 0
df['tie'] = ~(df['dynamic_better'] | df['fixed_better'])
# Same against the fixed treatment that surveys everyone (columns absent in older runs)
has_all = 'diff_all_reward' in df.columns
if has_all:
    df['dynamic_better_all'] = df['diff_all_ci_low'] > 0
    df['fixed_all_better'] = df['diff_all_ci_high'] < 0
    df['tie_all'] = ~(df['dynamic_better_all'] | df['fixed_all_better'])

# Value of the dynamic policy before paying for surveillance
df['gross_diff_reward'] = df['diff_reward'] + df['surveil_cost'] * df['dynamic_surveillance']

group = ['fit_cost', 'fit_benefit', 'surveil_cost']
extra_aggs = {}
if has_all:
    extra_aggs = dict(
        fixed_all_reward=('fixed_all_reward', 'mean'),
        diff_all_reward=('diff_all_reward', 'mean'),
        diff_all_reward_sd=('diff_all_reward', 'std'),
        reps_dynamic_better_all=('dynamic_better_all', 'sum'),
        reps_tie_all=('tie_all', 'sum'),
        reps_fixed_all_better=('fixed_all_better', 'sum'))
table = df.groupby(group).agg(
    n_reps=('rep', 'count'),
    dynamic_reward=('dynamic_reward', 'mean'),
    dynamic_reward_sd=('dynamic_reward', 'std'),
    dynamic_surveillance=('dynamic_surveillance', 'mean'),
    dynamic_surveillance_sd=('dynamic_surveillance', 'std'),
    dynamic_treatment=('dynamic_treatment', 'mean'),
    dynamic_treatment_sd=('dynamic_treatment', 'std'),
    dynamic_resistance=('dynamic_resistance', 'mean'),
    dynamic_belief_error=('dynamic_belief_error', 'mean'),
    fixed_treat=('fixed_treat', 'first'),
    fixed_reward=('fixed_reward', 'mean'),
    fixed_resistance=('fixed_resistance', 'mean'),
    diff_reward=('diff_reward', 'mean'),
    diff_reward_sd=('diff_reward', 'std'),
    gross_diff_reward=('gross_diff_reward', 'mean'),
    reps_dynamic_better=('dynamic_better', 'sum'),
    reps_tie=('tie', 'sum'),
    reps_fixed_better=('fixed_better', 'sum'),
    **extra_aggs,
).reset_index()
table.to_csv(args.results_dir + '/surveil_cost_sweep_table.csv', index=False)
print()
print(table[group + ['n_reps', 'dynamic_surveillance', 'dynamic_treatment', 'diff_reward', 'gross_diff_reward',
                     'reps_dynamic_better', 'reps_tie', 'reps_fixed_better'] + list(extra_aggs)].round(4).to_string(index=False))

def load_run_csvs(filename):
    
    """ Stack a per-run csv across all finished jobs, tagged with each job's params """
    
    rows = []
    for _, row in df.iterrows():
        f = os.path.join(row['output_dir'], filename)
        if not os.path.exists(f):
            f = os.path.join(args.results_dir, os.path.basename(str(row['output_dir'])), filename)
        if not os.path.exists(f):
            print('Missing', filename, 'for', row['output_dir'])
            continue
        d = pd.read_csv(f)
        for k in group + ['rep']:
            d[k] = row[k]
        rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else None

# Learned surveillance vs entropy of the belief state (opt_surveil_actions_by_entropy.csv written by each run)
entropy_df = load_run_csvs('opt_surveil_actions_by_entropy.csv')
if entropy_df is not None:
    entropy_df['entropy_bin'] = entropy_df['entropy_bin'].round(2)
    entropy_df = entropy_df.groupby(group + ['entropy_bin'])['surveil'].agg(
        surveil='mean', surveil_sd='std', surveil_min='min', surveil_max='max', n_reps='count').reset_index()
    entropy_df.to_csv(args.results_dir + '/surveil_by_entropy.csv', index=False)

# Same for belief states actually visited by the learned policy during evaluation
visited_df = load_run_csvs('opt_surveil_actions_by_visited_entropy.csv')
if visited_df is not None:
    visited_df = visited_df[visited_df['n_beliefs'] >= args.min_visited].copy()
    visited_df['entropy_bin'] = visited_df['entropy_bin'].round(2)
    visited_df = visited_df.groupby(group + ['entropy_bin']).agg(
        surveil=('surveil', 'mean'), surveil_sd=('surveil', 'std'), surveil_min=('surveil', 'min'),
        surveil_max=('surveil', 'max'), n_reps=('surveil', 'count'), n_beliefs=('n_beliefs', 'sum')).reset_index()
    visited_df.to_csv(args.results_dir + '/surveil_by_visited_entropy.csv', index=False)

# Learned policy for beliefs concentrated at each rho (actor-policy.csv written by each run)
policy_df = load_run_csvs('actor-policy.csv')
if policy_df is not None:
    policy_df = policy_df[policy_df['belief_rho'] != 'uniform'].copy()
    policy_df['belief_rho'] = policy_df['belief_rho'].astype(float).round(2)
    policy_df = policy_df.groupby(group + ['belief_rho'])[['surveil', 'treat']].mean().reset_index()
    policy_df.to_csv(args.results_dir + '/surveil_policy_by_belief.csv', index=False)

# ---- Plots ----
SERIES = ['#2a78d6', '#eb6834', '#1baf7a'] # categorical slots 1-3, one per fitness combo
SEQ_BLUE = ['#b7d3f6', '#86b6ef', '#6da7ec', '#5598e7', '#3987e5', '#2a78d6', '#1c5cab', '#104281', '#0d366b'] # light -> dark
TEXT, TEXT2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'font.size': 9,
                     'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2, 'ytick.color': TEXT2,
                     'axes.spines.top': False, 'axes.spines.right': False})

combos = df[['fit_cost', 'fit_benefit']].drop_duplicates().sort_values(['fit_cost', 'fit_benefit']).values.tolist()
combo_label = {tuple(c): f'fc={c[0]}, fb={c[1]}' for c in combos}
costs = sorted(df['surveil_cost'].unique())
nonzero = [c for c in costs if c > 0]
linthresh = min(nonzero) if nonzero else 1e-3 # symlog so cost = 0 sits on the axis

def style_cost_axis(ax):
    ax.set_xscale('symlog', linthresh=linthresh)
    ax.set_xlim(-linthresh * 0.3, max(costs) * 1.5 if costs else 1)
    ax.set_xticks(costs)
    ax.set_xticklabels([f'{c:g}' for c in costs], rotation=45)
    ax.minorticks_off()
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel('Surveillance cost')

cost_colors = [SEQ_BLUE[round(i * (len(SEQ_BLUE) - 1) / max(1, len(costs) - 1))] for i in range(len(costs))] # darker = more costly

def plot_surveil_by_entropy(ent_df, xlabel, title, png_file, all_bins):
    
    """
        Surveillance action vs belief entropy: one panel per fit combo, one line per cost (band = range across reps).
        Each line is reindexed onto all_bins so it breaks at bins with no data instead of being drawn across them.
    """
    
    fig, axs = plt.subplots(1, len(combos), figsize=(3.4 * len(combos), 3.6), sharey=True, squeeze=False)
    for ax, c in zip(axs[0], combos):
        for cost, color in zip(costs, cost_colors):
            sub = ent_df[(ent_df.fit_cost == c[0]) & (ent_df.fit_benefit == c[1]) & (ent_df.surveil_cost == cost)]
            sub = sub.set_index('entropy_bin').reindex(all_bins).reset_index()
            if sub['surveil'].notna().any():
                ax.fill_between(sub['entropy_bin'], sub['surveil_min'], sub['surveil_max'], color=color, alpha=0.15, linewidth=0) # range across reps
                ax.plot(sub['entropy_bin'], sub['surveil'], color=color, linewidth=2, marker='o', markersize=3, label=f'{cost:g}')
        ax.set_title(combo_label[tuple(c)], fontsize=9, color=TEXT)
        ax.set_xlabel(xlabel)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(axis='y', color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axs[0][0].set_ylabel('Opt surveil action')
    axs[0][-1].legend(title='Surveillance cost', frameon=False, fontsize=7, title_fontsize=8, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(title, fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(png_file, dpi=300)
    plt.close(fig)

if entropy_df is not None:
    plot_surveil_by_entropy(entropy_df, 'Entropy of belief state',
                            'Learned surveillance vs belief uncertainty (line = mean over reps, band = range)',
                            args.results_dir + '/surveil_by_entropy.png',
                            all_bins=sorted(entropy_df['entropy_bin'].unique()))
if visited_df is not None:
    plot_surveil_by_entropy(visited_df, 'Normalized entropy of visited belief',
                            'Learned surveillance vs uncertainty of beliefs visited in evaluation (line = mean over reps, band = range)',
                            args.results_dir + '/surveil_by_visited_entropy.png',
                            all_bins=np.round(np.arange(0.05, 1.0, 0.1), 2)) # bin midpoints used by plot_policy_by_visited_entropy

panels = [('dynamic_surveillance', 'Learned surveillance level'),
          ('diff_reward', 'Reward: learned − fixed\n(solid: no surveillance, dashed: survey everyone)'),
          ('dynamic_belief_error', 'Belief error |E[ρ] − ρ|')]
fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
for ax, (col, ylabel) in zip(axs, panels):
    if col == 'diff_reward':
        ax.axhline(0, color=TEXT2, linewidth=1)
    for i, c in enumerate(combos):
        sub = df[(df.fit_cost == c[0]) & (df.fit_benefit == c[1])]
        mean = sub.groupby('surveil_cost')[col].mean()
        ax.scatter(sub['surveil_cost'], sub[col], s=14, color=SERIES[i], alpha=0.45, linewidths=0) # replicates
        ax.plot(mean.index, mean.values, color=SERIES[i], linewidth=2, marker='o', markersize=4,
                label=combo_label[tuple(c)]) # mean over replicates
        if col == 'diff_reward' and has_all:
            # same combo vs the fixed treatment that surveys everyone (dashed)
            ax.plot(sub.groupby('surveil_cost')['diff_all_reward'].mean(), color=SERIES[i], linewidth=1.6, linestyle=(0, (4, 2)),
                    marker='s', markersize=3, label=combo_label[tuple(c)] + ' vs survey-everyone')
    style_cost_axis(ax)
    ax.set_ylabel(ylabel)
axs[0].legend(frameon=False, fontsize=8)
fig.suptitle('Surveillance cost sweep (dots = replicates, lines = mean)', fontsize=10, color=TEXT)
fig.tight_layout()
fig.savefig(args.results_dir + '/surveil_cost_sweep.png', dpi=300)
plt.close(fig)

if policy_df is not None:
    fig, axs = plt.subplots(1, len(combos), figsize=(3.4 * len(combos), 3.4), sharey=True, squeeze=False)
    for ax, c in zip(axs[0], combos):
        for cost, color in zip(costs, cost_colors):
            sub = policy_df[(policy_df.fit_cost == c[0]) & (policy_df.fit_benefit == c[1]) & (policy_df.surveil_cost == cost)]
            if len(sub):
                ax.plot(sub['belief_rho'], sub['surveil'], color=color, linewidth=2, label=f'{cost:g}')
        ax.set_title(combo_label[tuple(c)], fontsize=9, color=TEXT)
        ax.set_xlabel('Believed resistant fraction ρ')
        ax.set_ylim(-0.02, 1.02)
        ax.grid(axis='y', color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axs[0][0].set_ylabel('Learned surveillance level')
    axs[0][-1].legend(title='Cost', frameon=False, fontsize=7, title_fontsize=8, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(args.results_dir + '/surveil_policy_by_belief.png', dpi=300)
    plt.close(fig)

print('\nWrote tables and plots to', args.results_dir)
