#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Combine summary.csv files from the run_gamma_sweep.sh job array into tables.

Outputs (in results_gamma_sweep/):
    all_summaries.csv    one row per job (fit combo x gamma x rep)
    gamma_sweep_table.csv one row per fit combo x gamma, averaged over replicates:
        dynamic/fixed reward, treatment and resistance (mean and SD across reps),
        dynamic - fixed reward difference, and how many reps the dynamic policy
        significantly beat / tied / lost to the fixed policy (paired 95% CI).

Rewards are undiscounted average step rewards on the same seeded evaluation sims
for every job, so they are comparable across gamma.

@author: maddybursell
"""

import glob
import argparse
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--results_dir", type=str, default="results_gamma_sweep")
parser.add_argument("--params_file", type=str, default="params_gamma_sweep.csv")
args = parser.parse_args()

files = sorted(glob.glob(args.results_dir + '/*/summary.csv'))
if not files:
    raise SystemExit('No summary.csv files found in ' + args.results_dir)
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df.to_csv(args.results_dir + '/all_summaries.csv', index=False)

# Report jobs that are missing (failed or still running)
keys = ['fit_cost', 'fit_benefit', 'gamma', 'rep']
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

group = ['fit_cost', 'fit_benefit', 'gamma']
table = df.groupby(group).agg(
    n_reps=('rep', 'count'),
    dynamic_reward=('dynamic_reward', 'mean'),
    dynamic_reward_sd=('dynamic_reward', 'std'),
    dynamic_treatment=('dynamic_treatment', 'mean'),
    dynamic_treatment_sd=('dynamic_treatment', 'std'),
    dynamic_resistance=('dynamic_resistance', 'mean'),
    dynamic_resistance_sd=('dynamic_resistance', 'std'),
    fixed_action=('fixed_action', 'first'),
    fixed_reward=('fixed_reward', 'mean'),
    fixed_resistance=('fixed_resistance', 'mean'),
    diff_reward=('diff_reward', 'mean'),
    diff_reward_sd=('diff_reward', 'std'),
    reps_dynamic_better=('dynamic_better', 'sum'),
    reps_tie=('tie', 'sum'),
    reps_fixed_better=('fixed_better', 'sum'),
).reset_index()

table.to_csv(args.results_dir + '/gamma_sweep_table.csv', index=False)
print()
print(table.round(3).to_string(index=False))
print('\nWrote', args.results_dir + '/all_summaries.csv and', args.results_dir + '/gamma_sweep_table.csv')
