# Dynamically optimizing genomic surveillance for AMR

Code, trained agents and results for the manuscript. Run every command from this folder (the repository root). Scripts find the shared
modules in `Simulation/` themselves, so you don't need to set PYTHONPATH.

## Layout

| Folder | What it holds |
|---|---|
| `Simulation/` | XSR model (`XSRSim_scaled.py`; 1 time unit = 1 infectious generation), used by every script for both the stochastic simulations and the deterministic ODEs, and plotting helpers (`SimPlot.py`) |
| `Fixed_Treatment/` | Equilibrium-optimal fixed treatment (the fixed baselines, Fig 2), with lookup tables `equilibrium_opt_treat_fb*.csv` |
| `Value_Iteration/` | Stochastic value iteration (Fig 3 diamonds), near-optimal sets, and the solved policies (`policies/`) |
| `RL/Model_1/` | Fully observed SAC agent (MDP). `HPC/`: job array, parameter file. `Trained_Models/`: all 120 agents (3 fitness combinations x 8 discount factors x 5 replicates) |
| `RL/Model_2/` | SAC with a belief over the resistant fraction (POMDP). `HPC/`: sampling-cost sweep and fc x fb grid sweep. `Trained_Models/cost_sweep/`: 8 sampling costs x 5 agents at fc = 0.2, fb = 0.8. `Trained_Models/fitgrid/`: 25 fitness combinations x 5 agents at ω = 0.01 |
| `RL/Model_3/` | SAC with beliefs over the resistant fraction and the fitness cost. `Trained_Models/full_model/` and `Trained_Models/no_fcost_belief/` (ablation, `--no-fcost-belief`): 4 sampling costs x 5 agents each, fb = 0.5 |
| `Figures/`, `Tables/`, `Supplement/` | One folder per manuscript figure or table: the script that makes it and its final output (`outputs/`) |

Each `Trained_Models/<run>/` folder keeps the actor weights (`actor.weights.h5`), the run's parameters (`QL_params.csv`, `XSR_params.csv`),
its evaluation summary and the CSVs that the figures and tables read. Training diagnostics (plots, `training_metrics.csv`, step-by-step
trajectories) were left out to keep the repository small.

## Figures and tables

`<...>` marks run folders that are not in this repository (see "Not included").

| Item | Command |
|---|---|
| Fig 1 | Schematic (no code) |
| Fig 2A | `python Fixed_Treatment/find_treat_opt.py` |
| Fig 2B-G | `python Fixed_Treatment/fig2_panels/test_infinite_opt.py --fit_cost 0.2 --fit_benefit 0.2 --out_dir Fixed_Treatment/fig2_panels/outputs` for B/E; `--fit_cost 0.8 --fit_benefit 0.2` for C/F; `--fit_cost 0.2 --fit_benefit 0.8` for D/G |
| Fig 3 | `python Figures/Fig3/plot_figure3.py --sac_root RL/Model_1/Trained_Models --gamma 0.8 --reps 0 4 1 --heatmap_dir Figures/Fig3/outputs --heatmap_tag vi-stoch-K300-least-treatment --time_label "Time (infectious generations)" --out_dir Figures/Fig3/outputs` |
| Fig 3 A-C heatmaps | `python Figures/Fig3/plot_overlay_vi_near_optimal.py --results_dir <Model 1 run> --near_csv Value_Iteration/policies/<near_optimal csv> --diamond least --out <png>` |
| Table 1 | `python Tables/Table1/combine_gamma_sweep.py --results_dir RL/Model_1/Trained_Models --params_file RL/Model_1/HPC/params_mdp_sweep.csv` (writes `gamma_sweep_table.csv` into the results folder; a copy is in `Tables/Table1/`) |
| Fig 4 | `python Figures/Fig4/plot_pomdp_main_figure_v2_visited_norm_minmax.py --mdp_dir RL/Model_1/Trained_Models --pomdp_dir RL/Model_2/Trained_Models/cost_sweep --out_dir Figures/Fig4/outputs` |
| Fig 4 B-E data | `python Figures/Fig4/plot_surveil_vs_uncertainty.py --results_dir RL/Model_2/Trained_Models/cost_sweep --fit_cost 0.2 --fit_benefit 0.8` (needs tensorflow) |
| Table 2 | `python Tables/Table2/make_table2_pomdp.py --pomdp_dir RL/Model_2/Trained_Models/cost_sweep --out Tables/Table2/table2_fc=0.2_fb=0.8.csv` |
| Fig 5 | `python Figures/Fig5/combine_surveil_fitgrid_sweep.py --results_dir RL/Model_2/Trained_Models/fitgrid --params_file RL/Model_2/HPC/params_surveil_fitgrid_sweep.csv --out_dir Figures/Fig5/outputs` |
| Fig 6, Table 3 | `python Figures/Fig6/plot_model3_ablation.py --full_dir RL/Model_3/Trained_Models/full_model --ablation_dir RL/Model_3/Trained_Models/no_fcost_belief --eq_table Fixed_Treatment/equilibrium_opt_treat_fb0.5.csv --out_dir Figures/Fig6/outputs` (Table 3 = `results_table_all_costs`, copied to `Tables/Table3/`) |
| Tables 4, 5, S1 | Parameter and hyperparameter tables (no code) |
| Fig S1 | `python Supplement/FigS1/plot_surveil_over_episode_T200.py --results_dir RL/Model_2/Trained_Models/cost_sweep --t_max 195 --late_from 100` |
| Fig S2 | `python Supplement/FigS2/plot_surveil_fitgrid_belief_heatmaps.py --results_dir RL/Model_2/Trained_Models/fitgrid --out_dir Supplement/FigS2/outputs` (needs tensorflow) |
| Table S2 | `python Supplement/TableS2/compare_policies_full_episode.py --sims 100 --workers 7` (SAC, value iteration and the best fixed treatment on the same 100 seeded episodes for the three Fig 3 regimes; results in `Supplement/TableS2/outputs/summary.csv`) |

Checked against the manuscript: Tables 1, 2 and 3 and the Fig 5 data (`fitgrid_table.csv`) are rebuilt exactly from the trained agents here, and Figs 3 and 4 are rebuilt with the same data.

## Training the agents (SLURM)

Each analysis is one job array that trains every agent behind it (all replicates and settings) in a single submission.
Submit from the folder holding the script, after `mkdir -p logs` (Model 1: `mkdir -p results_gen_mdp_sweep_scaled_T200/logs`):

| Script | Jobs | Trains |
|---|---|---|
| `RL/Model_1/HPC/run_mdp_sweep.sh` | 120 | 3 fitness combinations x 8 discount factors x 5 replicates (Fig 3, Table 1) |
| `RL/Model_2/HPC/run_surveil_cost_sweep_fc0.2_5rep.sh` | 40 | 8 sampling costs x 5 replicates (Fig 4, Table 2, Fig S1) |
| `RL/Model_2/HPC/run_surveil_fitgrid_sweep.sh` | 125 | 25 fitness combinations x 5 replicates (Fig 5, Fig S2) |
| `RL/Model_3/HPC/run_surveil_rho_fcost_1000ep_cost_sweep.sh` | 20 | Model 3: 4 sampling costs x 5 replicates (Fig 6, Table 3) |
| `RL/Model_3/HPC/run_surveil_rho_nofcbelief_1000ep_sweep.sh` | 20 | Model 3 without the fitness-cost belief: 4 sampling costs x 5 replicates (Fig 6, Table 3) |
| `Value_Iteration/run_value_iter_stoch.sh` | 600 | Value iteration and near-optimal sets for the three Fig 3 regimes (200 tasks each) |

The full Model 3 agents were trained with the version of `Final_OO_SAC_XSR_surveil_rho+fcost.py` from just before the `--no-fcost-belief`
option was added; with the option's default (`--fcost-belief`) the current script is the same model.

## Not included

These are too large or are stored elsewhere. Archive them (e.g. on Zenodo) and link them here:
- Value iteration samples (`stoch_samples_*`; the solved policies are in `Value_Iteration/policies/`)

## Requirements

Python 3 with the packages in `requirements.txt`. Training and the scripts marked "needs tensorflow" use TensorFlow and TensorFlow Probability.

