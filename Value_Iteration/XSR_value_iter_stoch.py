#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Find the optimal treatment policy under the STOCHASTIC XSR model by value iteration on a discretized state space.

Same idea as XSR_value_iter.py / XSR_value_iter_fine.py, but each state-action step is simulated with the stochastic
simulator (XSRSim_scaled.run_step, the step the SAC agents train on) many times, and value iteration uses the
average over those samples:

    V(s) = max_a  mean_k [ reward_k(s, a) + gamma * V(next state_k(s, a)) ]

Grid (close to XSR_value_iter.py): 7 uninfected fractions (0.30-0.60), 31 resistant fractions (fine near 0 and 1,
where a strain is down to a few hosts), 21 treatment levels (0, 0.05, ..., 1). States are set as whole host counts
(N = 1000). The value of a next state that falls between grid points is interpolated between its neighbours.
Extinction needs no approximation: if the infection dies out the next state is EXTINCT (reward 1 every step after,
value 1 / (1 - gamma)), and at r = 1 the sensitive strain is gone for good (no back mutation).

Common random numbers: sample k from state s uses the same seed for every treatment level, so random variation
largely cancels when actions are compared. For each state the output also gives the Monte Carlo standard error of
the difference between the best and second-best action.

Two steps (on the cluster, a single  sbatch run_value_iter_stoch_sample.sh  does both):
    1. sample: each array task simulates its share of the state-action pairs and saves them
         python XSR_value_iter_stoch.py --mode sample --fit_cost 0.8 --fit_benefit 0.2 --task 0 --n_tasks 100
    2. solve: combine the samples and run value iteration (for any gamma; the samples don't depend on gamma)
         python XSR_value_iter_stoch.py --mode solve --fit_cost 0.8 --fit_benefit 0.2 --gammas 0.8 0.9
Output: <out_dir>/value_iter_stoch_opt_policy_fc=..._fb=..._gamma=..._dt=..._K=....csv
        (x_state, r_state, opt_action, value: same columns as XSR_value_iter_fine.py, for plot_overlay_vi.py)

@author: maddybursell
"""

# [Final_Manuscript] find the repo root (the folder holding Simulation/) and make its shared modules importable from any working directory
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while _d != _os.path.dirname(_d) and not _os.path.isdir(_os.path.join(_d, 'Simulation')): _d = _os.path.dirname(_d)
for _p in ('Simulation', 'Fixed_Treatment', 'RL/Model_2'): _sys.path.insert(0, _os.path.join(_d, _p))
import os
import sys
import glob
import time
import argparse
import numpy as np
import pandas as pd

# Simulator: next to this script on the cluster, or in the repo root one level up locally
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.getcwd(), HERE, os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["sample", "solve"], required=True)
parser.add_argument("--fit_cost", type=float, required=True)
parser.add_argument("--fit_benefit", type=float, required=True)
parser.add_argument("--task", type=int, default=0, help="sample: this array task's index (0 .. n_tasks-1)")
parser.add_argument("--n_tasks", type=int, default=1, help="sample: number of array tasks the pairs are split over")
parser.add_argument("--gammas", type=float, nargs='+', default=[0.8], help="solve: discount factor(s)")
parser.add_argument("--samples", type=int, default=30, help="stochastic samples per state-action pair (K)")
parser.add_argument("--time_step", type=int, default=5, help="generations between decisions (as in the SAC runs)")
parser.add_argument("--sim", type=str, default="XSRSim_scaled", help="simulator module (any XSRSim_scaled* gives the same dynamics)")
parser.add_argument("--seed", type=int, default=2026)
parser.add_argument("--theta", type=float, default=1e-8, help="solve: convergence threshold on max |change in V|")
parser.add_argument("--work_dir", type=str, default=None, help="where sample chunks go (default: <out_dir>/stoch_samples_fc=..._fb=...)")
parser.add_argument("--out_dir", type=str, default=os.path.join(HERE, "policies"))
parser.add_argument("--quick_test", action="store_true", help="tiny grid and 2 samples, to test the pipeline")
args = parser.parse_args()

# Model parameters: as in the SAC runs (XSR_params.csv)
params = {'treat_cost': 0.5,
          'fit_cost': args.fit_cost,
          'fit_benifit': args.fit_benefit,
          'nu': [.33, .33],
          'tau': 0.1,
          'omega': 0.1,
          'mu': 0.001,
          'rate_scale': 1.0 / 0.33} # 1 time unit = 1 infectious generation
total_N = 1000 # hosts, as in randomly_seed_sim

# Discretize state and action space
x_states = np.round(np.arange(0.30, 0.601, 0.05), 6) # uninfected fraction
r_states = np.array([0.0, 0.001, 0.002, 0.005, 0.01, 0.02] # resistant fraction: rare resistance (~1 resistant host at 0.002)
                    + list(np.round(np.arange(0.05, 0.951, 0.05), 6)) # every 0.05 in between
                    + [0.98, 0.99, 0.995, 0.998, 0.999, 1.0]) # near fixation (~1 sensitive host at 0.998)
action_space = np.round(np.linspace(0., 1., 21), 6) # treatment level 0, 0.05, ..., 1
K = args.samples
if args.quick_test:
    x_states, r_states, action_space, K = x_states[[0, 3]], r_states[[0, 5, 15, 25, 30]], action_space[[0, 10, 20]], 2
states = [(x, r) for x in x_states for r in r_states] # state index = x index * len(r_states) + r index
n_s, n_a, n_r = len(states), len(action_space), len(r_states)

tag = f'fc={args.fit_cost}_fb={args.fit_benefit}_dt={args.time_step}_K={K}' + ('_test' if args.quick_test else '')
work_dir = args.work_dir or os.path.join(args.out_dir, f'stoch_samples_{tag}')

def set_state(sim, x, r):

    """ Fresh simulation in grid state (x, r), as whole host counts with X + S + R = total_N """

    sim.randomly_seed_sim() # resets the event clock, trackers and healthy_days (the draws are overwritten below)
    X = np.round(x * total_N)
    I = total_N - X
    R = np.round(r * I)
    if 0.0 < r and R < 1: R = 1.0 # resistance present: at least 1 resistant host
    if r < 1.0 and I - R < 1: R = I - 1.0 # sensitive strain present: at least 1 sensitive host
    sim.X_now = np.array([X, 0.]); sim.S_now = np.array([I - R, 0.]); sim.R_now = np.array([R, 0.])
    sim.N_now = sim.X_now + sim.S_now + sim.R_now
    sim.healthy_days = 0

def sample_pair(sim, s, a):

    """ K stochastic steps from state s with treatment a: rewards, next (x, r) and whether the infection died out """

    x, r = states[s]
    action = action_space[a]
    out = np.zeros((K, 4))
    for k in range(K):
        np.random.seed(args.seed + s * K + k) # common random numbers: same seed for every action from this state
        set_state(sim, x, r)
        X, S, R = np.sum(sim.X_now), np.sum(sim.S_now), np.sum(sim.R_now)
        sim.X_now = np.array([(1-action)*X, action*X]) # split by treatment, as in the SAC script's run_one_step
        sim.S_now = np.array([(1-action)*S, action*S])
        sim.R_now = np.array([(1-action)*R, action*R])
        prev_healthy_days = sim.healthy_days / np.sum(sim.N_now)
        sim.run_step(action, 0.0, args.time_step)
        reward = ((sim.healthy_days / np.sum(sim.N_now)) - prev_healthy_days) / args.time_step
        infected = np.sum(sim.S_now) + np.sum(sim.R_now)
        x_next = np.sum(sim.X_now) / np.sum(sim.N_now)
        r_next = np.sum(sim.R_now) / infected if infected > 0 else np.nan
        out[k] = [reward, x_next, r_next, float(infected == 0)]
    return out

def grid_neighbours(grid, values):

    """ Lower grid index and weight on the upper neighbour (linear interpolation, clamped to the grid edges) """

    v = np.clip(values, grid[0], grid[-1])
    idx = np.clip(np.searchsorted(grid, v, side='right') - 1, 0, len(grid) - 2)
    return idx, (v - grid[idx]) / (grid[idx + 1] - grid[idx])

if args.mode == 'sample':

    import contextlib, io
    XSR = __import__(args.sim).XSR
    sim = XSR(**params)
    pairs = [(s, a) for s in range(n_s) for a in range(n_a)]
    mine = pairs[args.task::args.n_tasks] # interleaved, so easy and hard states are spread over tasks
    os.makedirs(work_dir, exist_ok=True)
    print(f'task {args.task}/{args.n_tasks}: {len(mine)} of {len(pairs)} state-action pairs x {K} samples', flush=True)
    t0 = time.time()
    rows = []
    for i, (s, a) in enumerate(mine):
        with contextlib.redirect_stdout(io.StringIO()): # silence the simulator's per-event messages
            out = sample_pair(sim, s, a)
        rows.append(np.column_stack([np.full(K, s), np.full(K, a), np.arange(K), out]))
        if (i + 1) % 10 == 0:
            print(f'  {i+1}/{len(mine)} pairs ({time.time() - t0:.0f} s)', flush=True)
    chunk = os.path.join(work_dir, f'samples_task{args.task:04d}_of{args.n_tasks:04d}.npy')
    np.save(chunk, np.vstack(rows) if rows else np.zeros((0, 7)))
    print(f'Wrote {chunk} ({time.time() - t0:.0f} s)')

else: # solve

    files = sorted(glob.glob(os.path.join(work_dir, 'samples_task*_of*.npy')))
    if not files:
        raise SystemExit(f'No sample chunks in {work_dir}')
    data = np.vstack([np.load(f) for f in files])
    got = len({(int(s), int(a)) for s, a in data[:, :2]})
    if got < n_s * n_a or len(data) < n_s * n_a * K:
        raise SystemExit(f'Incomplete samples: {got} of {n_s * n_a} state-action pairs ({len(data)} samples) in {work_dir}')
    data = data[np.lexsort((data[:, 2], data[:, 1], data[:, 0]))] # order by state, action, sample
    reward = data[:, 3].reshape(n_s, n_a, K)
    x_next = data[:, 4].reshape(n_s, n_a, K)
    r_next = np.nan_to_num(data[:, 5].reshape(n_s, n_a, K)) # undefined only when extinct (handled below)
    extinct = data[:, 6].reshape(n_s, n_a, K).astype(bool)
    i, wi = grid_neighbours(x_states, x_next)
    j, wj = grid_neighbours(r_states, r_next)
    print(f'{len(files)} chunks, {n_s} states x {n_a} actions x {K} samples; infection died out in {extinct.mean():.1%} of steps')

    os.makedirs(args.out_dir, exist_ok=True)
    for gamma in args.gammas:
        V_extinct = 1.0 / (1.0 - gamma) # reward 1 (everyone healthy) every step after the infection dies out
        V = np.zeros(n_s)
        sweeps = 0
        while True:
            V_next = ((1-wi)*(1-wj)*V[i*n_r + j] + wi*(1-wj)*V[(i+1)*n_r + j]
                      + (1-wi)*wj*V[i*n_r + j+1] + wi*wj*V[(i+1)*n_r + j+1])
            V_next = np.where(extinct, V_extinct, V_next)
            Q_samples = reward + gamma * V_next # (state, action, sample)
            V_new = Q_samples.mean(axis=2).max(axis=1)
            delta = np.max(np.abs(V_new - V))
            V = V_new
            sweeps += 1
            if delta < args.theta:
                break
        Q = Q_samples.mean(axis=2)
        order = np.argsort(-Q, axis=1)
        best, second = order[:, 0], order[:, 1]
        diff = Q_samples[np.arange(n_s), best] - Q_samples[np.arange(n_s), second] # per sample (common random numbers)
        df = pd.DataFrame({'x_state': [s[0] for s in states], 'r_state': [s[1] for s in states],
                           'opt_action': action_space[best], 'value': V,
                           'gap_to_2nd_best': diff.mean(axis=1), 'gap_se': diff.std(axis=1, ddof=1) / np.sqrt(K),
                           'second_action': action_space[second]})
        out_file = os.path.join(args.out_dir, f'value_iter_stoch_opt_policy_fc={args.fit_cost}_fb={args.fit_benefit}'
                                f'_gamma={gamma}_dt={args.time_step}_K={K}' + ('_test' if args.quick_test else '') + '.csv')
        df.to_csv(out_file, index=False)
        print(f'gamma={gamma}: converged after {sweeps} sweeps; {np.mean(df.gap_to_2nd_best > 2 * df.gap_se):.0%} of states '
              f'have best action clearly ahead of the 2nd (gap > 2 SE). Wrote {out_file}')
