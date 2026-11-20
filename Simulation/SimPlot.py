#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Test transmission tree sim - plot tree and epidemic trajectories

Created on Sat Feb 12 17:04:47 2022

@author: david
"""
import json
#from Simulator import Simulator
import numpy as np
import pandas as pd
#import dendropy
#from dendropy.calculate import popgenstat
#import random
import matplotlib.pyplot as plt
import seaborn as sns
#import balticmod as bt


"""
    Write multi-type tree to file in newick format
"""
def write_MTT_newick(tree,file,s_prob=True,nexus=False):
    
    tree_file = open(file, "w") 
    
    for nd in tree.postorder_node_iter():
        
        if nd.is_leaf():
            nd.string = nd.taxon.label
        else:
            children = nd.child_nodes()
            if len(children) > 0:
                node_string = "("
                for ch in nd.child_node_iter():
                    if s_prob:
                        child_string = ch.string + '[&type="' + str(ch.state) + '",sprob=' + f'{nd.s_prob:.2f}' + ']:' + str(ch.edge_length)
                    else:
                        child_string = ch.string + '[&type="' + str(ch.state) + '"]:' + str(ch.edge_length)
                    node_string = node_string + child_string + ","
        
                if node_string[-1] == ",":
                    node_string = node_string[:-1]
            
                nd.string= node_string + ")"
    
    root = tree.seed_node
    if s_prob:
        root_string = root.string + '[&type="' + str(root.state) + '",sprob=' + f'{nd.s_prob:.2f}' + ']:' + str(root.edge_length) + ";"
    else:
        root_string = root.string + '[&type="' + str(root.state) + '"]:' + str(root.edge_length) + ";"
    
    if nexus:
        tree_file.write("#nexus\n") 
        tree_file.write("Begin trees;\n") 
        tree_file.write("tree TREE = " + root_string + "\n")
        tree_file.write("End;")
    else:
        tree_file.write(root_string)
    
    tree_file.close()


def plot_tree(mtt_file,png_file):

    "Write tree with fit vals to multi-type Newick file"
    #absolute_time = 2020.67
    #mtt_file = 'SIR_Comm2Health_output.nexus'
    #fig_file = 'SIR_Comm2Health_tree.png'
    #write_MTT_newick(tree,mtt_file)
    
    sns.set(style="darkgrid")
    myTree=bt.loadNewick(mtt_file,absoluteTime=False)
    myTree.traverse_tree() ## required to set heights
    #myTree.setAbsoluteTime(absolute_time) ## set absolute time of all branches by specifying date of most recent tip
    myTree.treeStats() ## report stats about tree
    
    #cmap = mpl.cm.get_cmap('tab10', 10)
    
    fig,ax = plt.subplots(figsize=(8,8),facecolor='w')
    
    x_attr=lambda k: k.height ## x coordinate of branches will be absoluteTime attribute
    c_func=lambda k: 'darkorange' if k.traits['location']=='1' else 'steelblue' ## colour of branches
    s_func=lambda k: 50-30*k.height/myTree.treeHeight ## size of tips
    z_func=lambda k: 100
    
    cu_func=lambda k: 'k' ## for plotting a black outline of tip circles
    su_func=lambda k: 2*(50-30*k.height/myTree.treeHeight) ## black outline in twice as big as tip circle 
    zu_func=lambda k: 99
    myTree.plotTree(ax,x_attr=x_attr,colour_function=c_func) ## plot branches
    myTree.plotPoints(ax,x_attr=x_attr,size_function=s_func,colour_function=c_func,zorder_function=z_func) ## plot circles at tips
    myTree.plotPoints(ax,x_attr=x_attr,size_function=su_func,colour_function=cu_func,zorder_function=zu_func) ## plot circles under tips (to give an outline)
    
    "Add legend the hard way"
    import matplotlib.patches as mpatches
    blue_patch = mpatches.Patch(color='steelblue', label = 'Community')
    red_patch = mpatches.Patch(color='darkorange', label = 'Healthcare')
    handles = [blue_patch,red_patch]
    
    "For Regions"
    #ax.legend(handles=handles,prop={'size': 14}) #loc='upper left'
    
    "Add month labels as xticks"
    ax.set_xlabel('Time', fontsize=14)
    
    #ax.set_xticklabels([])
    ax.set_yticklabels([])
    
    ax.set_ylim(-5,myTree.ySpan+5)
    plt.savefig(png_file, dpi=300)
    
def plot_ensemble_traj(json_file,png_file):

    """
        Plot an ensemble of stochastic epidemic trajectories
    """

    sns.set()

    # Opening JSON file 
    with open(json_file) as json_file: 
        data = json.load(json_file)
    
    # Reformat JSON data as pandas dataframe
    sim_list = []
    time_list = []
    XU_list = []
    XT_list = []
    SU_list = []
    ST_list = []
    RU_list = []
    RT_list = []
    for d in data:
        sim_data = data[d]
        for t_idx,time in enumerate(sim_data['t']):
            sim_list.append(d)
            time_list.append(time)
            XU_list.append(sim_data['X'][0][t_idx])
            XT_list.append(sim_data['X'][1][t_idx])
            SU_list.append(sim_data['S'][0][t_idx])
            ST_list.append(sim_data['S'][1][t_idx])
            RU_list.append(sim_data['R'][0][t_idx])
            RT_list.append(sim_data['R'][1][t_idx])
            
    dd = {}    
    dd['sim'] = sim_list
    dd['time'] = time_list
    dd['XU'] = XU_list
    dd['XT'] = XT_list
    dd['SU'] = SU_list
    dd['ST'] = ST_list
    dd['RU'] = RU_list
    dd['RT'] = RT_list
    df = pd.DataFrame.from_dict(dd)
    
    # Derived state variables
    df['total_U'] = df['XU'] + df['SU'] + df['RU']
    df['total_T'] = df['XT'] + df['ST'] + df['RT']
    df['N'] =  df['total_U'] + df['total_T']
    df['fract_T'] = df['total_T'] / df['N']
    
    df['total_S'] = df['SU'] + df['ST']
    df['total_R'] = df['RU'] + df['RT']
    df['fract_R'] = df['total_R'] / (df['total_S'] + df['total_R'])
    
    # Plot treated fraction through time
    fig, ax = plt.subplots(1, 1, figsize=(5, 3.5))
    #sns.lineplot(x='time', y='total_U', data=df, linewidth=2.0, label='Untreated', palette='colorblind')
    sns.lineplot(x='time', y='fract_T', data=df, linewidth=2.0, label='Treated', palette='colorblind')
    ax.set_xlabel('Time',fontsize=12)
    ax.set_ylabel('Treated fraction',fontsize=12)
    #ax.legend()
    #sns.move_legend(ax, "upper right", bbox_to_anchor=(1.5, .8), frameon=True) # bbox coords: (x,y)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(png_file + '_treatment.png', dpi=200,bbox_inches='tight')
    
    # Plot resistant fraction through time
    fig, ax = plt.subplots(1, 1, figsize=(5, 3.5))
    sns.lineplot(x='time', y='fract_R', data=df, linewidth=2.0, label='Resistant', palette='colorblind')
    ax.set_xlabel('Time',fontsize=12)
    ax.set_ylabel('Resistant fraction',fontsize=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(png_file + '_resistant.png', dpi=200,bbox_inches='tight')
     
    # Plot susceptible (X) trajectories through time
    fig, ax = plt.subplots(1, 1, figsize=(5, 3.5))
    sns.lineplot(x='time', y='XU', data=df, linewidth=2.0, label='Untreated', palette='colorblind')
    sns.lineplot(x='time', y='XT', data=df, linewidth=2.0, label='Treated', palette='colorblind')
    ax.set_xlabel('Time',fontsize=12)
    ax.set_ylabel('Susceptible (X)',fontsize=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(png_file + '_X.png', dpi=200,bbox_inches='tight')
    
    # Plot sensitive infections (S) trajectories through time
    fig, ax = plt.subplots(1, 1, figsize=(5, 3.5))
    sns.lineplot(x='time', y='SU', data=df, linewidth=2.0, label='Untreated', palette='colorblind')
    sns.lineplot(x='time', y='ST', data=df, linewidth=2.0, label='Treated', palette='colorblind')
    ax.set_xlabel('Time',fontsize=12)
    ax.set_ylabel('Sensitive infections (S)',fontsize=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(png_file + '_S.png', dpi=200,bbox_inches='tight')
    
    # Plot resistant infections (R) trajectories through time
    fig, ax = plt.subplots(1, 1, figsize=(5, 3.5))
    sns.lineplot(x='time', y='RU', data=df, linewidth=2.0, label='Untreated', palette='colorblind')
    sns.lineplot(x='time', y='RT', data=df, linewidth=2.0, label='Treated', palette='colorblind')
    ax.set_xlabel('Time',fontsize=12)
    ax.set_ylabel('Resistant infections (R)',fontsize=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(png_file + '_R.png', dpi=200,bbox_inches='tight')

def plot_traj(json_file,png_file):

    """
        Plot epidemic trajectories
    """

    # Plot time freq - plots every nth recorded time
    #plot_freq = 20 # not used

    # Opening JSON file 
    with open(json_file) as json_file: 
        data = json.load(json_file)

    plotX = False
    plotS = False
    plotR = False

    t = np.array(data['t'])
    if "X" in data:
        X = np.array(data['X'])
        plotX = True
    if "S" in data:
        S = np.array(data['S'])
        plotS = True
    if "R" in data:
        R = np.array(data['R'])
        plotR = True
    dims = X.ndim
        
    # Set up plot
    sns.set()
    #sns.set_context("talk")
    fig, ax = plt.subplots(2, 1, figsize=(4, 6))

    # Set plot frequency
    points = 30 # desired number of time points on plot
    plot_freq = max(1,int(len(t) / points))
    t = t[::plot_freq]
    if dims > 1:
        X = X[:,::plot_freq]
        S = S[:,::plot_freq]
        R = R[:,::plot_freq]
    else:
        X = X[::plot_freq]
        S = S[::plot_freq]
        R = R[::plot_freq]
    N = X + S + R # total untreated/treated

    # Plot dynamics
    leg_labels = ['Untreated','Treated']
    
    if plotS:
        if dims > 1:
            for i in range(dims):
                ax[0].plot(t, S[i], 'o-', mew=1, ms=8, mec='w', label=leg_labels[i]) #; beta={beta:.2f}')
        else:
            ax[0].plot(t, S, label="")   
    ax[0].set_xlabel('Time')
    ax[0].set_ylabel('Sensitive Prevalence')
    ax[0].legend()
    
    if plotR:
        if dims > 1:
            for i in range(dims):
                ax[1].plot(t, R[i], 'o-', mew=1, ms=8, mec='w', label=leg_labels[i]) #; beta={beta:.2f}')
        else:
            ax[1].plot(t, R, label="")   
    ax[1].set_xlabel('Time')
    ax[1].set_ylabel('Resistance Prevalence')
    ax[1].legend()
    
    fig.tight_layout()
    fig.savefig(png_file, dpi=200)
    
    # Plot fraction of pop on treatment
    # fig, ax = plt.subplots(1, 1, figsize=(4, 3))
    # ax.plot(t, N[1]/np.sum(N,0), label="")   
    # ax.set_xlabel('Time')
    # ax.set_ylabel('Treated fraction')
    # ax.legend()
    
def plot_SIQ_traj(json_file,png_file):

    """
        Plot epidemic trajectories
    """

    # Plot time freq - plots every nth recorded time
    #plot_freq = 20 # not used

    # Opening JSON file 
    with open(json_file) as json_file: 
        data = json.load(json_file)

    plotS = False
    plotI = False

    t = np.array(data['t'])
    if "S" in data:
        S = np.array(data['S'])
        plotS = True
    if "I" in data:
        I = np.array(data['I'])
        plotI = True
    dims = I.ndim
        
    # Set up plot
    sns.set()
    #sns.set_context("talk")
    fig, ax = plt.subplots(2, 1, figsize=(4, 6))

    # Set plot frequency
    points = 30 # desired number of time points on plot
    plot_freq = max(1,int(len(t) / points))
    t = t[::plot_freq]
    if dims > 1:
        S = S[:,::plot_freq]
        I = I[:,::plot_freq]
    else:
        S = S[::plot_freq]
        I = I[::plot_freq]
    N = S + I # total pop size

    # Plot dynamics
    leg_labels = ['Untreated','Treated']
    
    if plotS:
        if dims > 1:
            for i in range(dims):
                ax[0].plot(t, S[i], 'o-', mew=1, ms=8, mec='w', label=leg_labels[i]) #; beta={beta:.2f}')
        else:
            ax[0].plot(t, S, label="")   
    ax[0].set_xlabel('Time')
    ax[0].set_ylabel('Susceptible')
    ax[0].legend()
    
    if plotI:
        if dims > 1:
            for i in range(dims):
                ax[1].plot(t, I[i], 'o-', mew=1, ms=8, mec='w', label=leg_labels[i]) #; beta={beta:.2f}')
        else:
            ax[1].plot(t, I, label="")   
    ax[1].set_xlabel('Time')
    ax[1].set_ylabel('Prevalence')
    ax[1].legend()
    
    fig.tight_layout()
    fig.savefig(png_file, dpi=200)
    
    # Plot fraction of pop on treatment
    # fig, ax = plt.subplots(1, 1, figsize=(4, 3))
    # ax.plot(t, N[1]/np.sum(N,0), label="")   
    # ax.set_xlabel('Time')
    # ax.set_ylabel('Treated fraction')
    # ax.legend()

# Initialize simulations - comm2Health
# n_pops = 2
# model_xml = './sim/SIR-Comm2Health-master-sim.xml'
# beast_path = '/Applications/BEAST\ 2.6.6/bin/beast'
# sim = Simulator(model_xml=model_xml,
#                 beast_path=beast_path,
#                 nexus_tree_file='SIR_Comm2Health_output.nexus',
#                 newick_tree_file='SIR_Comm2Health_output.tre',
#                 fasta_seq_file='SIR_Comm2Health_output.fasta',
#                 pops=n_pops,
#                 t_bins=1,
#                 final_time=25.0,
#                 min_tree_size=100)

# Exponential growth
# n_pops = 1
# model_xml = './sim/expGrowth-master-sim.xml'
# beast_path = '/Applications/BEAST\ 2.6.6/bin/beast'
# sim = Simulator(model_xml=model_xml,
#                 beast_path=beast_path,
#                 nexus_tree_file='expGrowth_output.nexus',
#                 newick_tree_file='expGrowth_output.tre',
#                 fasta_seq_file='expGrowth_output.fasta',
#                 pops=n_pops,
#                 t_bins=1,
#                 final_time=50.0,
#                 min_tree_size=75)

#tree = sim.sim_tree()

"""
    Plot tree
"""
#plot_tree(tree)

#plot_ensemble_traj('test.json','XSR_traj')



    
