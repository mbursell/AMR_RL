#!/bin/bash
#SBATCH --job-name=SAC_surveil_fc0.2_5rep
#SBATCH --output=logs/surveil_fc0.2_5rep_%A_%a.out
#SBATCH --error=logs/surveil_fc0.2_5rep_%A_%a.err
#SBATCH --array=0-39%20
#SBATCH --time=48:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1

# Job array for Final_OO_SAC_XSR_surveil_rho.py (POMDP: the agent chooses a surveillance level and a treatment level from a belief over
# the resistant fraction rho).
# Sampling-cost sweep at fc = 0.2, fb = 0.8 (Fig 4, Table 2, Fig S1): one job per row of params_surveil_cost_sweep_fc0.2_5rep.csv
# (1 fitness combo x 8 surveillance costs (0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.2, 0.4) x 5 replicates = 40 jobs; %20 = at most 20 at once).
#
# Setup: XSRSim_scaled.py (1 time unit = 1 infectious generation; initial resistant fraction drawn uniformly each episode), decisions every
# 5 generations over a 200-generation horizon (40 decisions), a 21-state belief over rho (0, 0.05, ..., 1; uniform prior),
# log-scale surveillance action (fraction sampled = 1e-4^(1-u)), gamma = 0.8, 500 episodes, seed 42 + rep.
# Each run evaluates four policies on the same 100 seeded sims (seed 12345):
#   learned                       the learned policy (pays the sampling cost)
#   fixed                         fixed treatment (fixed_treat from the params file), no surveillance
#   fixed_all                     the same fixed treatment, surveying everyone at every step (pays the full cost)
#   testing_nosurv                the learned policy with surveillance forced to 0 (value of information = learned - testing_nosurv)
# Rough cost: about 28 s of sim per episode on a laptop, so 500 training episodes ~4 h plus 400 evaluation sims ~3 h;
# cluster nodes can be 2-4x slower (hence the 48 h limit - raise --time if jobs time out). Results go to results_surveil_cost_sweep_T<HORIZON>_gamma<GAMMA>
# so they are never mixed with runs at other horizons / gammas.
#
# Submit from this folder (the model script is one folder up; the simulator is found in Simulation/):
#   mkdir -p logs
#   sbatch run_surveil_cost_sweep_fc0.2_5rep.sh
# If you change the number of rows in the params file, change --array to 0-(rows-1), e.g.
#   sbatch --array=0-$(( $(tail -n +2 params_surveil_cost_sweep_fc0.2_5rep.csv | wc -l) - 1 ))%20 run_surveil_cost_sweep_fc0.2_5rep.sh
#
# Then analyse, pointing the scripts at the results folder:
#   python combine_surveil_cost_sweep.py --results_dir results_surveil_cost_sweep_fc0.2_5rep_T200_gamma0.8 --params_file params_surveil_cost_sweep_fc0.2_5rep.csv
#   python compare_dynamic_vs_fixed.py --pomdp_dir results_surveil_cost_sweep_fc0.2_5rep_T200_gamma0.8 --out_dir results_surveil_cost_sweep_fc0.2_5rep_T200_gamma0.8

PARAMS_FILE=params_surveil_cost_sweep_fc0.2_5rep.csv
GAMMA=0.8
HORIZON=200
SURVEIL_SCALE=log
# horizon and gamma are in the folder name so these runs are never mixed with other setups
RESULTS_DIR=results_surveil_cost_sweep_fc0.2_5rep_T${HORIZON}_gamma${GAMMA}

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

# Extract columns: fit_cost,fit_benefit,fixed_treat,alpha,surveil_cost,rep,episodes
IFS=',' read -r fit_cost fit_benefit fixed_treat alpha surveil_cost rep episodes <<< "$LINE"

echo "Task $SLURM_ARRAY_TASK_ID on $(hostname) at $(date)"
echo "fit_cost=$fit_cost fit_benefit=$fit_benefit fixed_treat=$fixed_treat alpha=$alpha surveil_cost=$surveil_cost rep=$rep episodes=$episodes gamma=$GAMMA horizon=$HORIZON surveil_scale=$SURVEIL_SCALE"

# Run a frozen copy of the script. tf.function reads a function's source from the .py file the first time it
# is called (at the end of warm-up), so editing the script while jobs are running would otherwise crash them.
SNAPSHOT_DIR="$RESULTS_DIR/code_snapshots"
mkdir -p "$SNAPSHOT_DIR"
SNAPSHOT="$SNAPSHOT_DIR/sac_surveil_rho_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.py"
cp "../Final_OO_SAC_XSR_surveil_rho.py" "$SNAPSHOT"
export PYTHONPATH="$SLURM_SUBMIT_DIR:$PYTHONPATH" # so the snapshot can still import XSRSim_scaled and SimPlot

python -u "$SNAPSHOT" \
    --fit_cost "$fit_cost" \
    --fit_benefit "$fit_benefit" \
    --fixed_treat "$fixed_treat" \
    --alpha "$alpha" \
    --surveil_cost "$surveil_cost" \
    --rep "$rep" \
    --episodes "$episodes" \
    --surveil_scale "$SURVEIL_SCALE" \
    --gamma "$GAMMA" \
    --horizon "$HORIZON" \
    --results_dir "$RESULTS_DIR"

echo "Finished at $(date)"
