#!/bin/bash
#SBATCH --job-name=SAC_rho_nofcbelief
#SBATCH --output=logs/surveil_rho_nofcbelief_%A_%a.out
#SBATCH --error=logs/surveil_rho_nofcbelief_%A_%a.err
#SBATCH --array=0-19%20
#SBATCH --time=72:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1

# ABLATION: is it worth tracking the fitness cost? Job array for Final_OO_SAC_XSR_surveil_rho+fcost.py with --no-fcost-belief: the agent only has the rho
# belief (a Model 2 agent) but is trained and evaluated in the SAME environment as the Model 3 runs (fitness cost redrawn every episode, fit benefit 0.5,
# same sampling costs, 1000 episodes, same evaluation). The f_c belief is still filtered and logged but the agent (actor and critics) never sees it.
# Compare with results_surveil_rho_fcost21_fb0.5_1000ep_T200_gamma0.8 (same settings, with the f_c belief); the params rows are identical.
# (Model 3 description: POMDP with two beliefs: the agent chooses a surveillance level and a treatment
# level from a belief over the resistant fraction rho and a belief over the fitness cost of resistance f_c, both on the same 21-state grid; f_c is redrawn
# uniformly at random every episode, so the agent has to infer it from the samples it takes).
# One job per row of params_surveil_rho_nofcbelief_1000ep_sweep.csv (4 surveillance costs 0, 0.01, 0.1, 0.4 x 5 replicates = 20 jobs, all at once; same rows as the full Model 3 run).
#
# Setup: XSRSim_scaled.py stochastic sim (1 time unit = 1 infectious generation; initial resistant fraction drawn uniformly each
# episode), decisions every 5 generations over a 200-generation horizon (40 decisions), a 21-state belief over rho (0, 0.05, ..., 1;
# uniform prior) and a 21-state belief over f_c (0, 0.05, ..., 1; uniform prior), log-scale surveillance action (fraction sampled =
# 1e-4^(1-u)), gamma = 0.8, alpha = 0.005, 1000 episodes (first 50 random), seed 42 + rep. Fit benefit (0.5 in the params file) comes from the params file.
# Each run evaluates four policies on the same 100 seeded sims (seed 12345; same epidemics and fitness costs for every policy):
#   learned                       the learned policy (pays the sampling cost)
#   fixed                         fixed treatment, no surveillance. The fixed treatment is the EQUILIBRIUM-OPTIMAL rate for each epidemic's
#                                 fitness cost (equilibrium_opt_treat_fb<fit_benefit>.csv, from equilibrium_opt_treat.py; same calculation as
#                                 find_treat_opt.py)
#   fixed_all                     the same fixed treatment, surveying everyone at every step (pays the full cost)
#   testing_nosurv                the learned policy with surveillance forced to 0 (value of information = learned - testing_nosurv)
# and the learned vs fixed policies at each of 11 true fitness costs (10 sims each).
# Timing: roughly 20-36 h per job on the cluster (about 12 h of training at 42 s of sim per episode, the rest the ~620 evaluation sims),
# hence the 72 h limit (lower it if your partition caps at 48 h). Results go to
# results_surveil_rho_nofcbelief_fb0.5_1000ep_T<HORIZON>_gamma<GAMMA> (21-state f_c belief, fit benefit 0.5).
#
# Submit from this folder (the model script is one folder up; the simulator is found in Simulation/). The folder also needs
# equilibrium_opt_treat_fb0.5.csv (one table per fit_benefit in the params file; make others with
# "python ../../../Fixed_Treatment/equilibrium_opt_treat.py --fit_benefit X"):
#   mkdir -p logs
#   sbatch run_surveil_rho_nofcbelief_1000ep_sweep.sh
# If you change the number of rows in the params file, change --array to 0-(rows-1), e.g.
#   sbatch --array=0-$(( $(tail -n +2 params_surveil_rho_nofcbelief_1000ep_sweep.csv | wc -l) - 1 ))%20 run_surveil_rho_nofcbelief_1000ep_sweep.sh
#
# Then analyse, pointing the script at the results folder:
#   python combine_surveil_rho_fcost_sweep.py --results_dir results_surveil_rho_nofcbelief_fb0.5_1000ep_T200_gamma0.8 --params_file params_surveil_rho_nofcbelief_1000ep_sweep.csv

PARAMS_FILE=params_surveil_rho_nofcbelief_1000ep_sweep.csv
GAMMA=0.8
HORIZON=200
SURVEIL_SCALE=log
EVAL_SIMS=100
EVAL_SIMS_PER_COST=10
# horizon and gamma are in the folder name so these runs are never mixed with other setups
RESULTS_DIR=results_surveil_rho_nofcbelief_fb0.5_1000ep_T${HORIZON}_gamma${GAMMA}

eval "$(conda shell.bash hook)"
conda activate tf_rl

# Use the conda env's libstdc++ instead of the older system one in /lib/x86_64-linux-gnu
# (fixes "GLIBCXX_3.4.29 not found" when importing scipy / pandas)
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"

cd "$SLURM_SUBMIT_DIR"
mkdir -p "$RESULTS_DIR"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TF_NUM_INTRAOP_THREADS=$SLURM_CPUS_PER_TASK
export TF_NUM_INTEROP_THREADS=1
export TF_CPP_MIN_LOG_LEVEL=2
# Ignore pip --user packages in ~/.local: they shadow the conda env and have a numpy/scikit-learn
# binary mismatch that breaks 'import tensorflow'
export PYTHONNOUSERSITE=1

# Get the parameter row (+2 skips header row and converts 0-based array index to line number)
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID+2))p" "$PARAMS_FILE")
if [ -z "$LINE" ]; then
    echo "No row for SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID in $PARAMS_FILE" >&2
    exit 1
fi

# Extract columns: fit_benefit,alpha,surveil_cost,rep,episodes
IFS=',' read -r fit_benefit alpha surveil_cost rep episodes <<< "$LINE"

# Equilibrium-optimal fixed treatment by fitness cost for this fit benefit
FIXED_TREAT_TABLE="$SLURM_SUBMIT_DIR/equilibrium_opt_treat_fb${fit_benefit}.csv"
if [ ! -f "$FIXED_TREAT_TABLE" ]; then
    echo "Missing $FIXED_TREAT_TABLE (run: python equilibrium_opt_treat.py --fit_benefit $fit_benefit)" >&2
    exit 1
fi

echo "Task $SLURM_ARRAY_TASK_ID on $(hostname) at $(date)"
echo "fit_benefit=$fit_benefit alpha=$alpha surveil_cost=$surveil_cost rep=$rep episodes=$episodes gamma=$GAMMA horizon=$HORIZON surveil_scale=$SURVEIL_SCALE fixed_treat_table=$FIXED_TREAT_TABLE"

# Run a frozen copy of the script. tf.function reads a function's source from the .py file the first time it
# is called (at the end of warm-up), so editing the script while jobs are running would otherwise crash them.
SNAPSHOT_DIR="$RESULTS_DIR/code_snapshots"
mkdir -p "$SNAPSHOT_DIR"
SNAPSHOT="$SNAPSHOT_DIR/sac_surveil_rho_fcost_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.py"
cp "../Final_OO_SAC_XSR_surveil_rho+fcost.py" "$SNAPSHOT"
export PYTHONPATH="$SLURM_SUBMIT_DIR:$PYTHONPATH" # so the snapshot can still import XSRSim_scaled

python -u "$SNAPSHOT" \
    --fit_benefit "$fit_benefit" \
    --fixed_treat_table "$FIXED_TREAT_TABLE" \
    --alpha "$alpha" \
    --surveil_cost "$surveil_cost" \
    --rep "$rep" \
    --episodes "$episodes" \
    --no-fcost-belief \
    --surveil_scale "$SURVEIL_SCALE" \
    --gamma "$GAMMA" \
    --horizon "$HORIZON" \
    --eval_sims "$EVAL_SIMS" \
    --eval_sims_per_cost "$EVAL_SIMS_PER_COST" \
    --results_dir "$RESULTS_DIR"

echo "Finished at $(date)"
