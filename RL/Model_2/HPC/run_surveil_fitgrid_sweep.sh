#!/bin/bash
#SBATCH --job-name=SAC_surveil_fitgrid
#SBATCH --output=logs/surveil_fitgrid_%A_%a.out
#SBATCH --error=logs/surveil_fitgrid_%A_%a.err
#SBATCH --array=0-124%20
#SBATCH --time=48:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1

# Job array for Final_OO_SAC_XSR_surveil_rho.py (single-belief POMDP: the agent chooses a surveillance level and a treatment level from a belief
# over the resistant fraction rho), over a GRID of fitness costs and fitness benefits of resistance at ONE sampling cost (0.01).
# One job per row of params_surveil_fitgrid_sweep.csv: fit cost 0, 0.2, ..., 0.8 x fit benefit 0, 0.2, ..., 0.8 (25 combinations) x 5 replicates =
# 125 jobs; %20 = at most 20 at once. The fixed_treat column of each row is the equilibrium-optimal FIXED treatment rate for that combination
# (made by make_params_surveil_fitgrid.py, also written to equilibrium_opt_treat_fitgrid.csv), so the learned policy of every run is compared with
# the equilibrium-optimal fixed strategy of its own fitness combination.
#
# Same setup as run_surveil_cost_sweep_fc0.2_5rep.sh: XSRSim_scaled.py (1 time unit = 1 infectious generation; initial resistant fraction drawn uniformly each episode), decisions every
# 5 generations over a 200-generation horizon (40 decisions), a 21-state belief over rho (0, 0.05, ..., 1; uniform prior), log-scale surveillance
# action (fraction sampled = 1e-4^(1-u)), gamma = 0.8, alpha = 0.005, 500 episodes, seed 42 + rep. Each run evaluates four policies on the same
# 100 seeded sims (seed 12345): learned, fixed, fixed_all and testing_nosurv (see run_surveil_cost_sweep_fc0.2_5rep.sh); summary.csv holds diff_reward = learned
# reward (net of the sampling cost) minus fixed reward, which is the gain the grid heatmaps use.
# Timing: about 4 h training + 3 h evaluation on a laptop, 2-4x slower on cluster nodes (hence the 48 h limit; raise --time if jobs time out).
# Results go to results_surveil_fitgrid_cost0.01_T<HORIZON>_gamma<GAMMA>.
#
# Submit from this folder (the model script is one folder up; the simulator is found in Simulation/):
#   mkdir -p logs
#   sbatch run_surveil_fitgrid_sweep.sh
# Resubmit failed tasks only:  sbatch --array=<index>[,<index>...] run_surveil_fitgrid_sweep.sh
#
# Then analyse, pointing the scripts at the results folder (the first needs only pandas/matplotlib; the second needs tensorflow and the repository code):
#   python ../../../Figures/Fig5/combine_surveil_fitgrid_sweep.py --results_dir results_surveil_fitgrid_cost0.01_T200_gamma0.8 --params_file params_surveil_fitgrid_sweep.csv
#   python ../../../Supplement/FigS2/plot_surveil_fitgrid_belief_heatmaps.py --results_dir results_surveil_fitgrid_cost0.01_T200_gamma0.8 --out_dir results_surveil_fitgrid_cost0.01_T200_gamma0.8/belief_heatmaps

PARAMS_FILE=params_surveil_fitgrid_sweep.csv
GAMMA=0.8
HORIZON=200
SURVEIL_SCALE=log
# horizon and gamma are in the folder name so these runs are never mixed with other setups
RESULTS_DIR=results_surveil_fitgrid_cost0.01_T${HORIZON}_gamma${GAMMA}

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
SNAPSHOT="$SNAPSHOT_DIR/sac_surveil_fitgrid_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.py"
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
