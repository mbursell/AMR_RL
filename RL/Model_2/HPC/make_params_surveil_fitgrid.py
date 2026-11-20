#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Parameter file for the fitness cost x fitness benefit grid sweep of the single-belief POMDP (Final_OO_SAC_XSR_surveil_rho.py).

For every combination of fitness cost f_c and fitness benefit f_b on a grid (default 0, 0.2, ..., 0.8 for both = 25 combinations) it finds the
equilibrium-optimal FIXED treatment rate (the same calculation as equilibrium_opt_treat.py / find_treat_opt.py: deterministic XSR ODEs run to equilibrium
for each fixed treatment rate, the optimum is the rate with the highest equilibrium reward) and writes
    params_surveil_fitgrid_sweep.csv      one row per combination x replicate; columns fit_cost,fit_benefit,fixed_treat,alpha,surveil_cost,rep,episodes
                                          (the format run_surveil_fitgrid_sweep.sh reads: the fixed treatment of each row is that combination's optimum)
    equilibrium_opt_treat_fitgrid.csv     fit_cost, fit_benefit, opt_treat, opt_reward, opt_resistance for every combination

Usage (from the repository root; uses Simulation/XSRSim_scaled.py through Fixed_Treatment/equilibrium_opt_treat.py):
    python RL/Model_2/HPC/make_params_surveil_fitgrid.py

@author: maddybursell
"""

# [Final_Manuscript] find the repo root (the folder holding Simulation/) and make its shared modules importable from any working directory
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while _d != _os.path.dirname(_d) and not _os.path.isdir(_os.path.join(_d, 'Simulation')): _d = _os.path.dirname(_d)
for _p in ('Simulation', 'Fixed_Treatment', 'RL/Model_2'): _sys.path.insert(0, _os.path.join(_d, _p))
import os
import sys
import argparse
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)) # repository root
from equilibrium_opt_treat import equilibrium_opt_treat

parser = argparse.ArgumentParser()
parser.add_argument("--values", type=float, nargs='+', default=[0.0, 0.2, 0.4, 0.6, 0.8], help="grid for both the fitness cost and the fitness benefit")
parser.add_argument("--surveil_cost", type=float, default=0.01)
parser.add_argument("--alpha", type=float, default=0.005)
parser.add_argument("--reps", type=int, default=5)
parser.add_argument("--episodes", type=int, default=500)
parser.add_argument("--treat_step", type=float, default=0.025)
parser.add_argument("--out_dir", type=str, default=HERE)
args = parser.parse_args()

treat_rates = np.arange(0.0, 1.0001, args.treat_step)
opt_rows, param_rows = [], []
for fb in args.values:
    for fc in args.values:
        opt, reward, resist = equilibrium_opt_treat(fc, fb, treat_rates)
        print(f'fit cost {fc:.1f}, fit benefit {fb:.1f}: optimal fixed treatment {opt:.3f} (equilibrium reward {reward:.3f}, resistance {resist:.2f})')
        opt_rows.append({'fit_cost': fc, 'fit_benefit': fb, 'opt_treat': opt, 'opt_reward': reward, 'opt_resistance': resist})
        for rep in range(args.reps):
            param_rows.append({'fit_cost': fc, 'fit_benefit': fb, 'fixed_treat': round(float(opt), 4), 'alpha': args.alpha,
                               'surveil_cost': args.surveil_cost, 'rep': rep, 'episodes': args.episodes})
pd.DataFrame(opt_rows).to_csv(os.path.join(args.out_dir, 'equilibrium_opt_treat_fitgrid.csv'), index=False)
pd.DataFrame(param_rows).to_csv(os.path.join(args.out_dir, 'params_surveil_fitgrid_sweep.csv'), index=False)
print(f'Wrote {len(param_rows)} rows ({len(opt_rows)} combinations x {args.reps} replicates) to', args.out_dir)
