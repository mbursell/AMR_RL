#!/bin/bash
#SBATCH --job-name=SAC_mdp
#SBATCH --output=results_gen_mdp_sweep_scaled_T200/logs/mdp_%A_%a.out
#SBATCH --error=results_gen_mdp_sweep_scaled_T200/logs/mdp_%A_%a.err
#SBATCH --array=0-119%20
#SBATCH --time=48:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1

# Job array for Final_OO_SAC_XSR_infinite.py (Model 1, fully observed MDP): one job per row of params_mdp_sweep.csv
# (3 fitness combos x 8 gammas (0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99) x 5 replicates = 120 jobs; %20 = at most 20 at once).
# Setup: XSRSim_scaled.py (1 time unit = 1 infectious generation), decisions every 5 generations over a 200-generation horizon,
# 500 episodes, seed 42 + rep, evaluated on the same 100 seeded sims (seed 12345) as the POMDP sweeps, so MDP and POMDP policies
# can be compared sim by sim.
# ~23 s of sim per episode on a laptop: 500 training episodes ~3.2 h + 200 evaluation sims ~1.3 h (cluster nodes can be 2-4x slower).
#
# Submit from this folder (the model script is one folder up):
#   mkdir -p results_gen_mdp_sweep_scaled_T200/logs
#   sbatch run_mdp_sweep.sh
# If you change the number of rows in the params file, change --array to 0-(rows-1), e.g.
#   sbatch --array=0-$(( $(tail -n +2 params_mdp_sweep.csv | wc -l) - 1 ))%20 run_mdp_sweep.sh
#
# When all jobs are done, build Table 1 with:
#   python ../../../Tables/Table1/combine_gamma_sweep.py --results_dir results_gen_mdp_sweep_scaled_T200 --params_file params_mdp_sweep.csv

PARAMS_FILE=params_mdp_sweep.csv
RESULTS_DIR=results_gen_mdp_sweep_scaled_T200
TIME_STEP=5
FINAL_TIME=200

eval "$(conda shell.bash hook)"
conda activate tf_rl

# Use the conda env's libstdc++ instead of the older system one in /lib/x86_64-linux-gnu
# (fixes "GLIBCXX_3.4.29 not found" when importing pandas)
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

# Extract columns: fit_cost,fit_benefit,gamma,fixed_action,alpha,rep,episodes
IFS=',' read -r fit_cost fit_benefit gamma fixed_action alpha rep episodes <<< "$LINE"

echo "Task $SLURM_ARRAY_TASK_ID on $(hostname) at $(date)"
echo "fit_cost=$fit_cost fit_benefit=$fit_benefit gamma=$gamma fixed_action=$fixed_action alpha=$alpha rep=$rep episodes=$episodes time_step=$TIME_STEP final_time=$FINAL_TIME"

python -u ../Final_OO_SAC_XSR_infinite.py \
    --fit_cost "$fit_cost" \
    --fit_benefit "$fit_benefit" \
    --gamma "$gamma" \
    --fixed_action "$fixed_action" \
    --alpha "$alpha" \
    --rep "$rep" \
    --episodes "$episodes" \
    --time_step "$TIME_STEP" \
    --final_time "$FINAL_TIME" \
    --results_dir "$RESULTS_DIR"

echo "Finished at $(date)"
