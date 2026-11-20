#!/bin/bash
#SBATCH --job-name=VI_stoch
#SBATCH --output=logs/vi_stoch_%A_%a.out
#SBATCH --error=logs/vi_stoch_%A_%a.err
#SBATCH --array=0-599%30
#SBATCH --time=06:00:00
#SBATCH --mem=768M
#SBATCH --cpus-per-task=1

# Stochastic value iteration for the three Figure 3 regimes, 300 samples per state-action pair, gamma = 0.8.
# 3 regimes x 200 tasks: array index 0-199 = panel A (fc=0.2, fb=0.2), 200-399 = panel B (fc=0.8, fb=0.2),
# 400-599 = panel C (fc=0.2, fb=0.8). Each task simulates its slice of the state-action pairs (~3-4 h per task;
# the solve step peaks at ~350 MB).
# The task that finishes the last slice of a regime then runs the value iteration and the near-optimal screening for
# that regime, writing
#   policies/value_iter_stoch_opt_policy_fc=..._fb=..._gamma=0.8_dt=5_K=300.csv
#   policies/value_iter_stoch_near_optimal_fc=..._fb=..._gamma=0.8_dt=5_K=300_alpha=0.05.csv
# Samples go to policies/stoch_samples_fc=..._fb=..._dt=5_K=300/.
#
# Submit once from this folder:
#   mkdir -p logs
#   sbatch run_value_iter_stoch.sh
# If a task fails, resubmit just that index:  sbatch --array=<index> run_value_iter_stoch.sh

SCRIPT=XSR_value_iter_stoch.py
OUT_DIR=policies
N_TASKS=200 # array tasks per regime (--array must be 0-(3 x N_TASKS - 1))
SAMPLES=300 # stochastic samples per state-action pair
GAMMAS="0.8"
REGIMES=("0.2,0.2" "0.8,0.2" "0.2,0.8") # fit_cost,fit_benefit for panels A, B, C

eval "$(conda shell.bash hook)"
conda activate tf_rl
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH" # conda env's libstdc++ (GLIBCXX issue)
export PYTHONNOUSERSITE=1 # ignore pip --user packages that shadow the conda env
export MPLBACKEND=Agg OMP_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"

regime_idx=$((SLURM_ARRAY_TASK_ID / N_TASKS))
task=$((SLURM_ARRAY_TASK_ID % N_TASKS))
if [ "$regime_idx" -ge "${#REGIMES[@]}" ]; then
    echo "Array index $SLURM_ARRAY_TASK_ID is beyond ${#REGIMES[@]} regimes x $N_TASKS tasks" >&2
    exit 1
fi
IFS=',' read -r fc fb <<< "${REGIMES[$regime_idx]}"
echo "Task $task on $(hostname) at $(date): fc=$fc fb=$fb, slice $task of $N_TASKS, $SAMPLES samples"
python -u "$SCRIPT" --mode sample --fit_cost "$fc" --fit_benefit "$fb" --task "$task" --n_tasks "$N_TASKS" \
    --samples "$SAMPLES" --out_dir "$OUT_DIR" || exit 1

# Whichever task completes the last slice of a regime also solves it (mkdir is atomic, so only one task does)
SAMPLE_DIR="$OUT_DIR/stoch_samples_fc=${fc}_fb=${fb}_dt=5_K=${SAMPLES}"
n_done=$(ls "$SAMPLE_DIR"/samples_task*_of$(printf '%04d' $N_TASKS).npy 2>/dev/null | wc -l)
if [ "$n_done" -ge "$N_TASKS" ] && mkdir "$SAMPLE_DIR/solve.lock" 2>/dev/null; then
    echo "All $N_TASKS slices are done: running value iteration (gamma = $GAMMAS)"
    python -u "$SCRIPT" --mode solve --fit_cost "$fc" --fit_benefit "$fb" --samples "$SAMPLES" --gammas $GAMMAS \
        --out_dir "$OUT_DIR" || exit 1
    echo "Screening near-optimal treatment levels"
    python -u stoch_near_optimal.py --fit_cost "$fc" --fit_benefit "$fb" --samples "$SAMPLES" --gamma $GAMMAS \
        --sample_dir "$SAMPLE_DIR" --out_dir "$OUT_DIR"
fi
echo "Finished at $(date)"
