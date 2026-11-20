#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Equilibrium-optimal FIXED treatment rate as a function of the fitness cost of resistance, for a given fitness benefit.

Same calculation as find_treat_opt.py (deterministic XSR ODEs from XSRSim_scaled.py, with the same time scaling as the RL models; for each fixed treatment rate, run to
equilibrium after introducing the resistant strain and take the reward over the final interval; the optimum is the rate with
the highest equilibrium reward), restricted to one fitness benefit and written as a lookup table:

    equilibrium_opt_treat_fb<fit_benefit>.csv      columns: fit_cost, opt_treat, opt_reward, opt_resistance

Final_OO_SAC_XSR_surveil_rho+fcost.py reads this table (--fixed_treat_table) so that the fixed-treatment baselines in the
policy comparison use, in every simulated epidemic, the equilibrium-optimal treatment rate for that epidemic's fitness cost.
Times are in infectious generations (1 time unit = 1 generation, as in the RL models); the ODEs are run for 165 generations and the reward is
taken over the final 6.6 generations (500 and 20 time units before the rescaling, which multiplies all rates equally and leaves the result unchanged).

Usage:
    python equilibrium_opt_treat.py --fit_benefit 0.2

@author: maddybursell
"""

# [Final_Manuscript] find the repo root (the folder holding Simulation/) and make its shared modules importable from any working directory
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while _d != _os.path.dirname(_d) and not _os.path.isdir(_os.path.join(_d, 'Simulation')): _d = _os.path.dirname(_d)
for _p in ('Simulation', 'Fixed_Treatment', 'RL/Model_2'): _sys.path.insert(0, _os.path.join(_d, _p))
import argparse
import numpy as np
import pandas as pd
from XSRSim_scaled import XSR # rates rescaled so that 1 time unit = 1 infectious generation, as in the RL models

def equilibrium_opt_treat(fit_cost, fit_benefit, treat_rates, treat_cost=0.5, nu=(.33, .33), final_time=165.0, dt_step=6.6):

    """ Equilibrium-optimal fixed treatment rate for one (fit_cost, fit_benefit) pair, as in find_treat_opt.py """

    rewards = []
    resistance = []
    for tau in treat_rates:
        params = {'treat_cost': treat_cost, 'fit_cost': fit_cost, 'fit_benifit': fit_benefit, 'tau': tau,
                  'init_X': [(1 - tau) * 97.0, tau * 97.0], 'init_S': [(1 - tau) * 2.0, tau * 2.0], 'init_R': [(1 - tau) * 1.0, tau * 1.0],
                  'nu': list(nu), 'mu': 0.0, 'rate_scale': 1.0 / nu[0]} # same scaling as the RL models (1 time unit = 1 infectious generation)
        ret = XSR(**params).solve_ODEs(final_time=final_time, dt_step=dt_step, treat_rate=False, back_mut=False, plot=False)
        eq_S = ret.T[2][-1] + ret.T[3][-1]
        eq_R = ret.T[4][-1] + ret.T[5][-1]
        rewards.append((ret.T[6][-1] - ret.T[6][-2]) / dt_step) # reward over the final time interval
        resistance.append(eq_R / (eq_S + eq_R))
    best = int(np.argmax(rewards))
    return treat_rates[best], rewards[best], resistance[best]

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--fit_benefit", type=float, default=0.2)
    parser.add_argument("--treat_cost", type=float, default=0.5)
    parser.add_argument("--fit_cost_step", type=float, default=0.05)
    parser.add_argument("--treat_step", type=float, default=0.025)
    args = parser.parse_args()

    fit_costs = np.round(np.arange(0.0, 1.0001, args.fit_cost_step), 4)
    treat_rates = np.arange(0.0, 1.0001, args.treat_step)
    rows = []
    for fc in fit_costs:
        opt, reward, resist = equilibrium_opt_treat(fc, args.fit_benefit, treat_rates, treat_cost=args.treat_cost)
        print(f'fit cost {fc:.2f}, fit benefit {args.fit_benefit:g}: optimal treatment {opt:.3f} (equilibrium reward {reward:.3f}, resistance {resist:.2f})')
        rows.append({'fit_cost': fc, 'opt_treat': opt, 'opt_reward': reward, 'opt_resistance': resist})
    out = f'equilibrium_opt_treat_fb{args.fit_benefit:g}.csv'
    pd.DataFrame(rows).to_csv(out, index=False)
    print('Wrote', out)
