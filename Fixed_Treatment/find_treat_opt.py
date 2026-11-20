#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 26 10:48:17 2025

Test to find optimal treatment strategy assuming deterministic dynamics of XSR model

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
import pandas as pd

def plot_heatmap(vals,png_file,color_label):
 
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    x_strings = [f'{x:.2f}' for x in fit_costs]
    y_strings = [f'{y:.2f}' for y in fit_benifits]
    opt_df = pd.DataFrame(index=x_strings,columns=y_strings)
    for i in range(len(fit_costs)):
        for j in range(len(fit_benifits)):
            opt_df.at[x_strings[i],y_strings[j]] = vals[i,j]
    opt_df = opt_df.T # need to transpose to get x/y on correct axes
        
    ax = sns.heatmap(opt_df.astype(float),cbar_kws={'label': color_label})
    ax.invert_yaxis()
    ax.set_xlabel('Fit cost')
    #ax.set_xlabel('Treat cost')
    ax.set_ylabel('Fit benifit')
    
    # Force all 21 x-axis labels to be displayed
    ax.set_xticks(np.arange(len(x_strings)) + 0.5)
    ax.set_xticklabels(x_strings, rotation=90)

    # Force all 21 y-axis labels to be displayed
    ax.set_yticks(np.arange(len(y_strings)) + 0.5)
    ax.set_yticklabels(y_strings, rotation=0)
    
    #ax.set_xticks(np.arange(0.0,1.01,0.1))
    #ax.set_yticks(np.arange(0.0,1.01,0.1))
    
    fig.tight_layout()
    fig.savefig(png_file, dpi=200)
    return(opt_df)


# Define costs vs benifits of resistance

"""
    What happens if we assume a fixed fitness cost of resistance
    and instead assume a varying treatment cost for sensitive strains?
"""

params= {'treat_cost': 0.5,
         'fit_cost': 0.2,
         'fit_benifit': 0.5,
         'init_X': [48.5,48.5],
         'init_S': [1,1],
         'init_R': [0.5,0.5],
         'nu': [NU,NU], 'rate_scale': 1.0 / NU,
         'mu': 0.0}

# Compute R0 of sensitive and resistant strains at each treatment rate
fit_costs = np.arange(0.0,1.01,0.05)
fit_benifits = np.arange(0.0,1.01,0.05)
treat_rates = np.arange(0.0,1.01,0.025)

init_at_equil = False # If true, init sims with sensitive strain at endemic equilibrium
dt_step = 20.0 * NU # only used for defining time interval over which rewards are computed 

# Store optimal treatment rates at each pair of fit effects
opt_treat_vals  = np.zeros((len(fit_costs),len(fit_benifits)))
opt_treat_rewards = np.zeros((len(fit_costs),len(fit_benifits)))
opt_resist_levels = np.zeros((len(fit_costs),len(fit_benifits)))
reward_diffs =  np.zeros((len(fit_costs),len(fit_benifits))) # difference between max and min rewards
min_R0_R_treat =  np.zeros((len(fit_costs),len(fit_benifits)))

for i, cost in enumerate(fit_costs):
    
    for j, benifit in enumerate(fit_benifits):
        
        print('Fit cost:', f'{cost:.2f}', 'Fit benifit:', f'{benifit:.2f}')
        
        reward_vals = []
        frac_res_vals = []
        R0_R_vals = []

        for tau in treat_rates:
            
            # Set new params
            params['fit_benifit'] = benifit 
            params['fit_cost'] = cost #if varying fit cost of resistance
            #params['treat_cost'] = cost #if varying fit cost of treatment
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
            #R0_S_vals.append(sensitive_R0)
            R0_R_vals.append(resistant_R0)
            
            if init_at_equil:

                # Run sim to get init conditions for sensitive strain at equilibrium
                inits = model.solve_ODEs(final_time=500 * NU,dt_step=5.0 * NU,treat_rate=False,back_mut=False,plot=False)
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
            ret = model.solve_ODEs(final_time=500 * NU,dt_step=dt_step,treat_rate=False,back_mut=False,plot=False)
            eq_XU = ret.T[0][-1]
            eq_XT = ret.T[1][-1]
            eq_SU = ret.T[2][-1]
            eq_ST = ret.T[3][-1]
            eq_RU = ret.T[4][-1]
            eq_RT = ret.T[5][-1]
            #reward = ret.T[6][-1]
            reward = (ret.T[6][-1] - ret.T[6][-2]) / dt_step # compute reward over final time interval
            
            eq_frac_R = (eq_RU + eq_RT) / (eq_SU + eq_ST + eq_RU + eq_RT)
            frac_res_vals.append(eq_frac_R)
            
            # eq_N =  eq_XU + eq_XT + eq_SU + eq_ST + eq_RU + eq_RT
            # eq_prevalence = (eq_SU + eq_ST + eq_RU + eq_RT) / eq_N
            # total_prev_vals.append(eq_prevalence)
                
            # Compute predicted prevalence based on weighted sum of strain-specific R0 vals
            # weighted_R0 = ((1 - eq_frac_R) * sensitive_R0) + (eq_frac_R * resistant_R0)
            # predicted_prev = 1 - (1/weighted_R0)
            # predicted_prev_vals.append(np.max([0.0,predicted_prev]))
    
            reward_vals.append(reward)
        
        optimum = treat_rates[np.argmax(reward_vals)]
        opt_treat_vals[i,j] = optimum
        opt_reward = np.max(reward_vals)
        opt_treat_rewards[i,j] = opt_reward
        opt_resist = frac_res_vals[np.argmax(reward_vals)]
        opt_resist_levels[i,j] = opt_resist
        
        #Compute diff beteen max and min
        #max_min_diff = opt_reward - np.min(reward_vals)
        
        # Compute diff between max and "random" strategy of avg treat rate = 0.5
        max_min_diff = opt_reward - reward_vals[20]
        
        reward_diffs[i,j] = max_min_diff
        
        # Figure out which treatment level minimizes R0_R
        min_R0_R_treat[i,j] = treat_rates[np.argmin(R0_R_vals)]

        print('Optimal treatment rate:', f'{optimum:.2f}')
        print('Optimal treatment reward:', f'{opt_reward:.2f}')
        print('Optimal resistance level:', f'{opt_resist:.2f}')
            
#print(opt_treat_vals)

png_file = 'XSR_opt_treat_rate_by_fit_effects_treatcost=0.5.png'
opt_df = plot_heatmap(opt_treat_vals,png_file,'Opt treat level')

png_file = 'XSR_opt_treat_reward_by_fit_effects_treatcost=0.5.png'
plot_heatmap(opt_treat_rewards,png_file,'Opt treat rewards')

png_file = 'XSR_opt_treat_resist_level_by_fit_effects_treatcost=0.5.png'
plot_heatmap(opt_resist_levels,png_file,'Opt resist level')

png_file = 'XSR_opt_treat_reward_diffs_by_fit_effects_treatcost=0.5.png'
plot_heatmap(reward_diffs,png_file,'Max - min reward')

#png_file = 'XSR_min_R0_R_treat_level_treatcost=0.5.png'
#plot_heatmap(min_R0_R_treat,png_file,'Min R0_R treat level')


