#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Combine the per-run outputs of Final_OO_SAC_XSR_surveil_rho+fcost.py (POMDP with two beliefs: the resistant fraction rho and the
fitness cost of resistance f_c; f_c is redrawn at random every episode) from a surveillance-cost sweep into tables and plots.
Companion to combine_surveil_cost_sweep.py, which is for the single-belief model (Final_OO_SAC_XSR_surveil_rho.py).

Each run folder in --results_dir is expected to hold summary.csv (written when the script is run with --fixed_treat); the other
per-run files are used when present:
    opt_surveil_actions_by_visited_rho_entropy.csv, opt_surveil_actions_by_visited_fcost_entropy.csv   (from the learned-policy evaluation)
    testing_by_fit_cost.csv, learned_vs_fixed_by_fit_cost.csv                                           (from --eval_sims_per_cost > 0)

Outputs (in --results_dir):
    all_summaries.csv                      one row per run
    surveil_rho_fcost_sweep_table.csv      one row per fit benefit x fixed treatment x surveillance cost, averaged over replicates:
        learned-policy reward, surveillance, treatment, resistance, rho belief error and f_cost estimate error (mean, SD across reps),
        learned - fixed (no surveillance) and learned - fixed_all (survey everyone) reward differences,
        the value of the information (learned - learned without surveillance, net and gross of the sampling cost),
        the gain from learned treatment alone (learned without surveillance - fixed), and how many reps the learned policy
        significantly beat / tied / lost to each comparison (paired 95% CI within each rep)
    surveil_by_visited_rho_entropy.csv/.png     learned surveillance vs normalized entropy of the visited rho belief
    surveil_by_visited_fcost_entropy.csv/.png   learned surveillance vs normalized entropy of the visited f_cost belief
    by_fit_cost_table.csv / by_fit_cost.png     learned policy at each true fitness cost (reward, surveillance, treatment, f_cost estimate)
    diff_by_fit_cost.csv / diff_by_fit_cost.png learned - fixed reward at each true fitness cost
    surveil_cost_sweep.png                      surveillance, reward difference, value of information, belief errors vs cost

Rewards are net of surveillance costs and are average step rewards on the same seeded evaluation sims for every job.
The fixed (no surveillance) policy pays no cost; the fixed_all policy surveys everyone and pays the full cost.

Usage:
    python combine_surveil_rho_fcost_sweep.py --results_dir results_surveil_rho_fcost21_fb0.5_1000ep_T200_gamma0.8 --params_file params_surveil_rho_fcost_1000ep_sweep.csv
    (the 1000-episode runs without the f_c belief: --results_dir results_surveil_rho_nofcbelief_fb0.5_1000ep_T200_gamma0.8 --params_file params_surveil_rho_nofcbelief_1000ep_sweep.csv)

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
parser.add_argument("--results_dir", type=str, default="results_surveil_rho_fcost21_fb0.5_1000ep_T200_gamma0.8")
parser.add_argument("--params_file", type=str, default=None, help="optional params csv of the job array, used to report missing jobs")
parser.add_argument("--min_visited", type=int, default=10, help="min visited beliefs for a run's entropy bin to count")
args = parser.parse_args()

files = sorted(glob.glob(args.results_dir + '/*/summary.csv'))
if not files:
    raise SystemExit('No summary.csv files found in ' + args.results_dir)
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df.to_csv(args.results_dir + '/all_summaries.csv', index=False)

# Report jobs that are missing (failed or still running)
if args.params_file:
    expected = pd.read_csv(args.params_file)
    keys = [k for k in ['fit_benefit', 'alpha', 'surveil_cost', 'rep'] if k in expected.columns and k in df.columns]
    expected = expected[keys]
    missing = expected.merge(df[keys], on=keys, how='left', indicator=True)
    missing = missing[missing['_merge'] == 'left_only'].drop(columns='_merge')
    print(f'{len(df)} of {len(expected)} jobs finished')
    if len(missing):
        print('Missing jobs:')
        print(missing.to_string(index=False))
else:
    print(f'{len(df)} runs found')

# Did the learned policy beat each comparison in each rep? (paired 95% CI on the difference)
def classify(lo_col, hi_col, prefix):
    df[prefix + '_better'] = df[lo_col] > 0
    df[prefix + '_worse'] = df[hi_col] < 0
    df[prefix + '_tie'] = ~(df[prefix + '_better'] | df[prefix + '_worse'])

classify('diff_ci_low', 'diff_ci_high', 'vs_fixed')
classify('diff_all_ci_low', 'diff_all_ci_high', 'vs_fixed_all')
classify('voi_ci_low', 'voi_ci_high', 'voi')

# Value of the learned treatment alone (no surveillance), gross value of the information (before paying for sampling)
df['gross_diff_reward'] = df['diff_reward'] + df['surveil_cost'] * df['dynamic_surveillance']

group = ['fit_benefit', 'fixed_treat', 'surveil_cost']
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
    dynamic_fit_cost_error=('dynamic_fit_cost_error', 'mean'),
    fixed_reward=('fixed_reward', 'mean'),
    fixed_resistance=('fixed_resistance', 'mean'),
    diff_reward=('diff_reward', 'mean'),
    diff_reward_sd=('diff_reward', 'std'),
    gross_diff_reward=('gross_diff_reward', 'mean'),
    reps_better_than_fixed=('vs_fixed_better', 'sum'),
    reps_tie_with_fixed=('vs_fixed_tie', 'sum'),
    reps_worse_than_fixed=('vs_fixed_worse', 'sum'),
    fixed_all_reward=('fixed_all_reward', 'mean'),
    diff_all_reward=('diff_all_reward', 'mean'),
    diff_all_reward_sd=('diff_all_reward', 'std'),
    reps_better_than_fixed_all=('vs_fixed_all_better', 'sum'),
    reps_tie_with_fixed_all=('vs_fixed_all_tie', 'sum'),
    reps_worse_than_fixed_all=('vs_fixed_all_worse', 'sum'),
    nosurv_reward=('nosurv_reward', 'mean'),
    nosurv_belief_error=('nosurv_belief_error', 'mean'),
    voi_reward=('voi_reward', 'mean'),
    voi_reward_sd=('voi_reward', 'std'),
    voi_gross_reward=('voi_gross_reward', 'mean'),
    reps_voi_positive=('voi_better', 'sum'),
    reps_voi_tie=('voi_tie', 'sum'),
    reps_voi_negative=('voi_worse', 'sum'),
    treat_only_diff=('treat_only_diff', 'mean'),
    final_train_reward=('final_train_reward', 'mean'),
).reset_index()
table.to_csv(args.results_dir + '/surveil_rho_fcost_sweep_table.csv', index=False)
print()
print(table[group + ['n_reps', 'dynamic_surveillance', 'dynamic_treatment', 'diff_reward', 'diff_all_reward', 'voi_reward',
                     'reps_better_than_fixed', 'reps_tie_with_fixed', 'reps_worse_than_fixed',
                     'reps_voi_positive', 'dynamic_belief_error', 'dynamic_fit_cost_error']].round(4).to_string(index=False))

def load_run_csvs(filename):

    """ Stack a per-run csv across all finished jobs, tagged with each job's params """

    rows = []
    for _, row in df.iterrows():
        f = os.path.join(str(row['output_dir']), filename)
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

def combine_visited_entropy(belief):

    """ Learned surveillance vs entropy of the visited belief, averaged over reps (bins with too few visited beliefs dropped per run) """

    d = load_run_csvs('opt_surveil_actions_by_visited_' + belief + '_entropy.csv')
    if d is None:
        return None
    d = d[d['n_beliefs'] >= args.min_visited].copy()
    d['entropy_bin'] = d['entropy_bin'].round(2)
    d = d.groupby(group + ['entropy_bin']).agg(
        surveil=('surveil', 'mean'), surveil_sd=('surveil', 'std'), surveil_min=('surveil', 'min'),
        surveil_max=('surveil', 'max'), n_reps=('surveil', 'count'), n_beliefs=('n_beliefs', 'sum')).reset_index()
    d.to_csv(args.results_dir + '/surveil_by_visited_' + belief + '_entropy.csv', index=False)
    return d

rho_entropy_df = combine_visited_entropy('rho')
fcost_entropy_df = combine_visited_entropy('fcost')

# Learned policy at each true fitness cost (testing_by_fit_cost.csv: mean / sd over the sims at each cost, per run)
by_cost_df = load_run_csvs('testing_by_fit_cost.csv')
if by_cost_df is not None:
    by_cost_df['fit_cost'] = by_cost_df['fit_cost'].round(2)
    value_cols = ['reward_mean', 'surveillance_mean', 'treatment_mean', 'resistance_mean', 'belief_abs_error_mean', 'map_fit_cost_mean', 'fit_cost_entropy_mean']
    by_cost_df = by_cost_df.groupby(group + ['fit_cost'])[value_cols].agg(['mean', 'std', 'min', 'max'])
    by_cost_df.columns = [a + '_' + b if b == 'std' or b in ('min', 'max') else a for a, b in by_cost_df.columns]
    by_cost_df = by_cost_df.reset_index()
    by_cost_df.to_csv(args.results_dir + '/by_fit_cost_table.csv', index=False)
diff_cost_df = load_run_csvs('learned_vs_fixed_by_fit_cost.csv')
if diff_cost_df is not None:
    diff_cost_df['fit_cost'] = diff_cost_df['fit_cost'].round(2)
    diff_cost_df = diff_cost_df.groupby(group + ['fit_cost'])['reward_diff'].agg(
        reward_diff='mean', reward_diff_sd='std', reward_diff_min='min', reward_diff_max='max').reset_index()
    diff_cost_df.to_csv(args.results_dir + '/diff_by_fit_cost.csv', index=False)

# ---- Plots ----
SERIES = ['#2a78d6', '#eb6834', '#1baf7a'] # categorical slots 1-3, one per sweep combo
SEQ_BLUE = ['#b7d3f6', '#86b6ef', '#6da7ec', '#5598e7', '#3987e5', '#2a78d6', '#1c5cab', '#104281', '#0d366b'] # light -> dark
TEXT, TEXT2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'font.size': 9,
                     'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2, 'ytick.color': TEXT2,
                     'axes.spines.top': False, 'axes.spines.right': False})

combos = df[['fit_benefit', 'fixed_treat']].drop_duplicates().sort_values(['fit_benefit', 'fixed_treat']).values.tolist()
combo_label = {tuple(c): f'fb={c[0]}, fixed treat={c[1]}' for c in combos}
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

def select(frame, combo, cost=None):
    sub = frame[(frame.fit_benefit == combo[0]) & (frame.fixed_treat == combo[1])]
    return sub if cost is None else sub[sub.surveil_cost == cost]

def plot_surveil_by_entropy(ent_df, xlabel, title, png_file):

    """
        Surveillance action vs belief entropy: one panel per combo, one line per cost (band = range across reps).
        Each line is reindexed onto all bins so it breaks at bins with no data instead of being drawn across them.
    """

    all_bins = np.round(np.arange(0.05, 1.0, 0.1), 2) # bin midpoints used by plot_policy_by_visited_entropy
    fig, axs = plt.subplots(1, len(combos), figsize=(3.4 * len(combos), 3.6), sharey=True, squeeze=False)
    for ax, c in zip(axs[0], combos):
        for cost, color in zip(costs, cost_colors):
            sub = select(ent_df, c, cost).set_index('entropy_bin').reindex(all_bins).reset_index()
            if sub['surveil'].notna().any():
                ax.fill_between(sub['entropy_bin'], sub['surveil_min'], sub['surveil_max'], color=color, alpha=0.15, linewidth=0) # range across reps
                ax.plot(sub['entropy_bin'], sub['surveil'], color=color, linewidth=2, marker='o', markersize=3, label=f'{cost:g}')
        ax.set_title(combo_label[tuple(c)], fontsize=9, color=TEXT)
        ax.set_xlabel(xlabel)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(axis='y', color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axs[0][0].set_ylabel('Fraction of infections sampled (mean over visited beliefs)')
    axs[0][-1].legend(title='Surveillance cost', frameon=False, fontsize=7, title_fontsize=8, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(title, fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(png_file, dpi=300)
    plt.close(fig)

if rho_entropy_df is not None:
    plot_surveil_by_entropy(rho_entropy_df, r'Normalized entropy of visited $\rho$ belief',
                            r'Learned surveillance vs uncertainty about $\rho$ (line = mean over reps, band = range)',
                            args.results_dir + '/surveil_by_visited_rho_entropy.png')
if fcost_entropy_df is not None:
    plot_surveil_by_entropy(fcost_entropy_df, r'Normalized entropy of visited $f_c$ belief',
                            r'Learned surveillance vs uncertainty about $f_c$ (line = mean over reps, band = range)',
                            args.results_dir + '/surveil_by_visited_fcost_entropy.png')

# Main sweep figure: one panel per quantity, x = surveillance cost, one line per combo
panels = [('dynamic_surveillance', 'Learned surveillance level'),
          ('diff_reward', 'Reward: learned − fixed\n(solid: no surveillance, dashed: survey everyone)'),
          ('voi_reward', 'Value of information (net)\nlearned − learned without surveillance'),
          ('dynamic_belief_error', r'Belief error $|E[\rho] - \rho|$'),
          ('dynamic_fit_cost_error', r'Final $f_c$ estimate error $|E[f_c] - f_c|$')]
fig, axs = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.4))
for ax, (col, ylabel) in zip(axs, panels):
    if col in ('diff_reward', 'voi_reward'):
        ax.axhline(0, color=TEXT2, linewidth=1)
    for i, c in enumerate(combos):
        sub = select(df, c)
        mean = sub.groupby('surveil_cost')[col].mean()
        ax.scatter(sub['surveil_cost'], sub[col], s=14, color=SERIES[i % len(SERIES)], alpha=0.45, linewidths=0) # replicates
        ax.plot(mean.index, mean.values, color=SERIES[i % len(SERIES)], linewidth=2, marker='o', markersize=4, label=combo_label[tuple(c)]) # mean over replicates
        if col == 'diff_reward':
            # same combo vs the fixed treatment that surveys everyone (dashed)
            ax.plot(sub.groupby('surveil_cost')['diff_all_reward'].mean(), color=SERIES[i % len(SERIES)], linewidth=1.6, linestyle=(0, (4, 2)),
                    marker='s', markersize=3, label=combo_label[tuple(c)] + ' vs survey-everyone')
    style_cost_axis(ax)
    ax.set_ylabel(ylabel)
axs[0].legend(frameon=False, fontsize=7)
fig.suptitle('Surveillance cost sweep, two-belief model (dots = replicates, lines = mean)', fontsize=10, color=TEXT)
fig.tight_layout()
fig.savefig(args.results_dir + '/surveil_cost_sweep.png', dpi=300)
plt.close(fig)

# Learned policy at each true fitness cost: one panel per quantity, one line per surveillance cost
if by_cost_df is not None and len(combos) > 0:
    metrics = [('reward_mean', 'Avg step reward'), ('surveillance_mean', 'Avg surveillance level'),
               ('treatment_mean', 'Avg treatment level'), ('map_fit_cost_mean', r'Final MAP $f_c$ estimate')]
    for c in combos:
        fig, axs = plt.subplots(1, len(metrics), figsize=(3.4 * len(metrics), 3.4))
        for ax, (col, ylabel) in zip(axs, metrics):
            for cost, color in zip(costs, cost_colors):
                sub = select(by_cost_df, c, cost).sort_values('fit_cost')
                if len(sub):
                    ax.fill_between(sub['fit_cost'], sub[col + '_min'], sub[col + '_max'], color=color, alpha=0.12, linewidth=0) # range across reps
                    ax.plot(sub['fit_cost'], sub[col], color=color, linewidth=2, marker='o', markersize=3, label=f'{cost:g}')
            if col == 'map_fit_cost_mean':
                ax.plot([0, 1], [0, 1], linestyle=':', color=TEXT2) # perfect estimate
            ax.set_xlabel('True fitness cost')
            ax.set_ylabel(ylabel)
            ax.grid(axis='y', color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
        axs[-1].legend(title='Surveillance cost', frameon=False, fontsize=7, title_fontsize=8, loc='upper left', bbox_to_anchor=(1.0, 1.0))
        fig.suptitle('Learned policy by true fitness cost, ' + combo_label[tuple(c)] + ' (line = mean over reps, band = range)', fontsize=10, color=TEXT)
        fig.tight_layout()
        suffix = '' if len(combos) == 1 else '_fb' + str(c[0]) + '_treat' + str(c[1])
        fig.savefig(args.results_dir + '/by_fit_cost' + suffix + '.png', dpi=300)
        plt.close(fig)

if diff_cost_df is not None:
    fig, axs = plt.subplots(1, len(combos), figsize=(3.8 * len(combos), 3.4), sharey=True, squeeze=False)
    for ax, c in zip(axs[0], combos):
        ax.axhline(0, color=TEXT2, linewidth=1)
        for cost, color in zip(costs, cost_colors):
            sub = select(diff_cost_df, c, cost).sort_values('fit_cost')
            if len(sub):
                ax.fill_between(sub['fit_cost'], sub['reward_diff_min'], sub['reward_diff_max'], color=color, alpha=0.12, linewidth=0)
                ax.plot(sub['fit_cost'], sub['reward_diff'], color=color, linewidth=2, marker='o', markersize=3, label=f'{cost:g}')
        ax.set_title(combo_label[tuple(c)], fontsize=9, color=TEXT)
        ax.set_xlabel('True fitness cost')
        ax.grid(axis='y', color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axs[0][0].set_ylabel('Reward: learned − fixed')
    axs[0][-1].legend(title='Surveillance cost', frameon=False, fontsize=7, title_fontsize=8, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(args.results_dir + '/diff_by_fit_cost.png', dpi=300)
    plt.close(fig)

print('\nWrote tables and plots to', args.results_dir)
