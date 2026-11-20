#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 26 10:48:17 2025

Test to find optimal treatment strategy assuming deterministic dynamics of XSR model

Treatment rate is now determined as a treament fraction

@author: david
"""

# [Final_Manuscript] find the repo root (the folder holding Simulation/) and make its shared modules importable from any working directory
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while _d != _os.path.dirname(_d) and not _os.path.isdir(_os.path.join(_d, 'Simulation')): _d = _os.path.dirname(_d)
for _p in ('Simulation', 'Fixed_Treatment', 'RL/Model_2'): _sys.path.insert(0, _os.path.join(_d, _p))
# [Final_Manuscript] scaled simulator, as in the RL models: all rates x 1/nu, so 1 time unit = 1 infectious generation. Times below are the
# original ones x nu (in generations), so the ODEs are solved over the same span; R0, equilibria and optimal treatments are unchanged.
from XSRSim_scaled import XSR
NU = 0.33 # removal rate in the original time units (params['nu'])
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# Define costs vs benifits of resistance
# [Final_Manuscript] fitness effects and treatment cost from the command line, so each Fig 2 panel pair (B/E, C/F, D/G) is one run:
#   python Fixed_Treatment/fig2_panels/test_infinite_opt.py --fit_cost 0.2 --fit_benefit 0.2 --out_dir Fixed_Treatment/fig2_panels/outputs
import argparse, os
_ap = argparse.ArgumentParser()
_ap.add_argument('--fit_cost', type=float, default=0.2)
_ap.add_argument('--fit_benefit', type=float, default=0.2)
_ap.add_argument('--treat_cost', type=float, default=0.5)
_ap.add_argument('--out_dir', type=str, default='.')
_args = _ap.parse_args()
os.makedirs(_args.out_dir, exist_ok=True)
_tag = f'_fc={_args.fit_cost:g}_fb={_args.fit_benefit:g}'
params= {'treat_cost': _args.treat_cost,
         'fit_cost': _args.fit_cost,
         'fit_benifit': _args.fit_benefit,
         'init_X': [48.5,48.5],
         'init_S': [1,1],
         'init_R': [0.5,0.5],
         'nu': [NU,NU], 'rate_scale': 1.0 / NU,
         'mu': 0.0}

# Compute R0 of sensitive and resistant strains at each treatment rate
treat_levels = np.arange(0.01,1.01,0.02)
R0_S_vals = []
R0_R_vals = []
predicted_prev_vals = []
total_prev_vals = []
frac_res_vals = []
reward_vals = []

init_at_equil = False # If true, init sims with sensitive strain at endemic equilibrium 
dt_step = 20.0 * NU # only used for defining time interval over which rewards are computed

for tau in treat_levels:
    
    params['tau'] = tau
    
    # Set treated/untreated fractions to quasi-equilbrium levels based on new treatment level
    total_X = np.sum(params['init_X'])
    total_S = np.sum(params['init_S'])
    total_R = np.sum(params['init_R'])
    params['init_X'] = [(1-tau)*total_X, tau*total_X] # XU and XT
    params['init_S'] = [(1-tau)*total_S, tau*total_S] # SU and ST
    if init_at_equil:
        params['init_R'] = [0,0]
    else:
        params['init_R'] = [(1-tau)*total_R, tau*total_R] # RU and RT
    model = XSR(**params) # new sim with updated init conditions
    
    # Compute R0
    sensitive_R0,resistant_R0 = model.compute_R0(treat_rate=False)
    R0_S_vals.append(sensitive_R0)
    R0_R_vals.append(resistant_R0)
    
    if init_at_equil:
    
        # Run sim to get init conditions for sensitive strain at equilibrium
        inits = model.solve_ODEs(final_time=200 * NU,dt_step=5.0 * NU,treat_rate=False,back_mut=False,plot=False)
        init_XU = inits.T[0][-1]
        init_XT = inits.T[1][-1]
        init_SU = inits.T[2][-1]
        init_ST = inits.T[3][-1]
        
        # Set init conditions for sensitive strain's endemic equilibrium
        init_RU = (1-tau) * 1.0
        init_RT = tau * 1.0
        params['init_X'] = [init_XU,init_XT]
        params['init_S'] = [init_SU-init_RU,init_ST-init_RT]
        params['init_R'] = [init_RU,init_RT]
    
        # Reset model with new init conditions in params
        model = XSR(**params)
    
    # Get equilibrium prevalance after introducing resistance strain
    ret = model.solve_ODEs(final_time=200 * NU,dt_step=dt_step,treat_rate=False,back_mut=False,plot=False)
    eq_XU = ret.T[0][-1]
    eq_XT = ret.T[1][-1]
    eq_SU = ret.T[2][-1]
    eq_ST = ret.T[3][-1]
    eq_RU = ret.T[4][-1]
    eq_RT = ret.T[5][-1]
    #reward = ret.T[6][-1]
    reward = (ret.T[6][-1] - ret.T[6][-2]) / dt_step # compute reward over final time interval
    eq_N = eq_XU + eq_XT + eq_SU + eq_ST + eq_RU + eq_RT
    eq_prevalence = (eq_SU + eq_ST + eq_RU + eq_RT) / eq_N 
    eq_frac_R = (eq_RU + eq_RT) / (eq_SU + eq_ST + eq_RU + eq_RT)
    total_prev_vals.append(eq_prevalence)
    frac_res_vals.append(eq_frac_R)
    reward_vals.append(reward)
    
    # Compute predicted prevalence based on weighted sum of strain-specific R0 vals
    weighted_R0 = ((1 - eq_frac_R) * sensitive_R0) + (eq_frac_R * resistant_R0)
    predicted_prev = 1 - (1/weighted_R0)
    predicted_prev_vals.append(np.max([0.0,predicted_prev]))
    

# Plot R0 of each strain by treatment rate
sns.set()
fig, ax = plt.subplots(1, 1, figsize=(3.5, 3))
sns.lineplot(x=treat_levels, y=R0_S_vals, linewidth=2.0, label='Sensitive', palette='colorblind')
sns.lineplot(x=treat_levels, y=R0_R_vals, linewidth=2.0, label='Resistant', palette='colorblind')
ax.set_xlabel('Treatment fraction',fontsize=12)
ax.set_ylabel('$R_0$',fontsize=12)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(_args.out_dir, 'XSR_R0_by_treat' + _tag + '.png'), dpi=200,bbox_inches='tight')

# Plot equilibrium prev by treatment rate
sns.set()
fig, ax = plt.subplots(1, 1, figsize=(3.5, 3))
#sns.lineplot(x=treat_levels, y=predicted_prev_vals, linestyle='--', linewidth=2.0, color='grey', label='Predicted infected')
sns.lineplot(x=treat_levels, y=total_prev_vals, linewidth=2.0, label='Disease', palette='colorblind')
sns.lineplot(x=treat_levels, y=frac_res_vals, linewidth=2.0, label='Resistance', palette='colorblind')
ax.set_xlabel('Treatment fraction',fontsize=12)
ax.set_ylabel('Equilibrium prevalence',fontsize=12)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(_args.out_dir, 'XSR_prevalence_by_treat' + _tag + '.png'), dpi=200,bbox_inches='tight')

# Plot total rewards by treatment rate
sns.set()
reward_vals = np.array(reward_vals)  / 100 # normalized by pop size
fig, ax = plt.subplots(1, 1, figsize=(5, 3.5))
sns.lineplot(x=treat_levels, y=reward_vals, linewidth=2.0, label='Total reward', palette='colorblind')
#sns.lineplot(x=treat_rates, y=frac_res_vals, linewidth=2.0, label='Fraction resistant', palette='colorblind')
ax.set_xlabel('Treatment fraction',fontsize=12)
ax.set_ylabel('Reward',fontsize=12)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(_args.out_dir, 'XSR_rewards_by_treat' + _tag + '.png'), dpi=200,bbox_inches='tight')
