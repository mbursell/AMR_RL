#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Full-episode comparison of treatment policies in the stochastic model (XSRSim_scaled), for the three Figure 3 regimes
(Table S2).

Policies compared on the same 100 seeded episodes (common random numbers):
    SAC                            : the Model 1 agent shown in Figure 3 (actor-policy.csv: deterministic actor action vs resistant fraction)
    stochastic VI (K=300)          : value iteration policy (XSR_value_iter_stoch.py, 300 samples per state-action pair)
    stochastic VI least-treatment  : the least treatment among the near-optimal levels (stoch_near_optimal.py), as shown in Figure 3
    best fixed                     : the equilibrium-optimal fixed treatment SAC was compared against (fixed_action in the run's summary.csv)

Episodes are set up exactly as SAC's evaluation (Final_OO_SAC_XSR_infinite.py, eval_policy): np.random.seed(12345 + ep),
sim.randomly_seed_sim(), then 40 decision steps of 5 infectious generations (T = 200), reward = healthy host-time per step
/ time_step, discounted return = sum_t gamma^t r_t with gamma = 0.8, so the SAC rows match the agents' own evaluation.
VI policies are looked up at the nearest grid state (uninfected fraction, resistant fraction), as in value iteration.
summary.csv gives, for each regime and policy, the mean discounted return (+/- SE) and the paired difference from SAC on the same episodes.

Usage (from the repository root):
    python Supplement/TableS2/compare_policies_full_episode.py --sims 100 --workers 7
Output: Supplement/TableS2/outputs/ (per_episode<tag>.csv, summary<tag>.csv)
Policies can also be run separately on the same seeded episodes and merged (paired comparisons stay valid), as for the saved results:
    python Supplement/TableS2/compare_policies_full_episode.py --policies SAC fixed --tag _SAC_fixed
    python Supplement/TableS2/compare_policies_full_episode.py --policies "stochastic VI" --tag _K300
    python Supplement/TableS2/compare_policies_full_episode.py --combine
"""
# [Final_Manuscript] find the repo root (the folder holding Simulation/) and make its shared modules importable from any working directory
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while _d != _os.path.dirname(_d) and not _os.path.isdir(_os.path.join(_d, 'Simulation')): _d = _os.path.dirname(_d)
for _p in ('Simulation', 'Fixed_Treatment', 'RL/Model_2'): _sys.path.insert(0, _os.path.join(_d, _p))
import argparse, contextlib, io, os, sys, time
import multiprocessing as mp
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)) # repo directory, for XSRSim_scaled

parser = argparse.ArgumentParser()
parser.add_argument("--sims", type=int, default=100, help="episodes per policy (SAC's evaluation used 100)")
parser.add_argument("--workers", type=int, default=7)
parser.add_argument("--seed", type=int, default=12345, help="episode ep uses seed + ep, as in SAC's eval_policy")
parser.add_argument("--sac_root", type=str, default=os.path.join(_d, 'RL', 'Model_1', 'Trained_Models'), help="folder with the Model 1 run folders")
parser.add_argument("--stoch_dir", type=str, default=os.path.join(_d, 'Value_Iteration', 'policies'), help="folder with the value iteration policies")
parser.add_argument("--out_dir", type=str, default=os.path.join(HERE, 'outputs'))
parser.add_argument("--policies", type=str, nargs='*', default=None,
                    help="run only policies whose name contains one of these strings (e.g. least-treatment)")
parser.add_argument("--tag", type=str, default='', help="suffix for per_episode<tag>.csv, so runs of different policies can be kept apart")
parser.add_argument("--combine", action="store_true",
                    help="don't simulate: merge all per_episode*.csv in out_dir (same seeds, so paired) and write summary.csv")
parser.add_argument("--quick_test", action="store_true", help="2 episodes x 3 steps, to test the pipeline")
args = parser.parse_args()

GAMMA, TIME_STEP, FINAL_TIME = 0.8, 5, 200
if args.quick_test:
    args.sims, FINAL_TIME = 2, 15
TIMES = list(range(0, FINAL_TIME + 1, TIME_STEP))

# Figure 3 panels: regime, SAC run (replicate shown in the figure), samples used for the stochastic VI
REGIMES = [('A', 0.2, 0.2, 'alpha=0.0001', 0, 300),
           ('B', 0.8, 0.2, 'alpha=0.005', 4, 300),
           ('C', 0.2, 0.8, 'alpha=0.005', 1, 300)]

def sac_dir(fc, fb, alpha, rep):
    import glob
    hits = glob.glob(os.path.join(args.sac_root, f'*_fc={fc}_fb={fb}_gamma={GAMMA}_{alpha}_dt={TIME_STEP}_T=200_rep={rep}'))
    assert len(hits) == 1, hits
    return hits[0]

def load_policies():

    """ Policy tables per regime: ('sac', r_grid, actions) or ('vi', x_grid, r_grid, action table [x, r]) """

    policies = {}
    for panel, fc, fb, alpha, rep, K in REGIMES:
        d = sac_dir(fc, fb, alpha, rep)
        a = pd.read_csv(os.path.join(d, 'actor-policy.csv'))
        fixed = float(pd.read_csv(os.path.join(d, 'summary.csv')).fixed_action[0])
        vi = {}
        for name, f, col in [(f'stochastic VI (K={K})', os.path.join(args.stoch_dir, f'value_iter_stoch_opt_policy_fc={fc}_fb={fb}'
                                                                      f'_gamma={GAMMA}_dt={TIME_STEP}_K={K}.csv'), 'opt_action'),
                             # least treatment among near-optimal levels (stoch_near_optimal.py)
                             (f'stochastic VI least-treatment (K={K})', os.path.join(args.stoch_dir,
                              f'value_iter_stoch_near_optimal_fc={fc}_fb={fb}_gamma={GAMMA}_dt={TIME_STEP}_K={K}_alpha=0.05.csv'),
                              'least_action')]:
            p = pd.read_csv(f)
            xg, rg = np.sort(p.x_state.unique()), np.sort(p.r_state.unique())
            table = p.pivot(index='x_state', columns='r_state', values=col).loc[xg, rg].values
            vi[name] = ('vi', xg, rg, table)
        policies[panel] = {f'SAC (rep {rep})': ('sac', a.R_frac.values, a.action.values),
                           **vi,
                           f'best fixed ({fixed:g})': ('fixed', fixed)}
    return policies

def choose_action(pol, x_frac, r_frac):
    if pol[0] == 'sac':
        return float(np.interp(r_frac, pol[1], pol[2]))
    if pol[0] == 'fixed':
        return pol[1]
    _, xg, rg, table = pol
    return float(table[np.abs(xg - x_frac).argmin(), np.abs(rg - r_frac).argmin()])

def run_episode(job):

    """ One seeded episode under one policy; same steps as SAC's run_one_step / eval_policy """

    panel, fc, fb, name, pol, ep = job
    from XSRSim_scaled import XSR
    params = {'treat_cost': 0.5, 'fit_cost': fc, 'fit_benifit': fb, 'nu': [.33, .33], 'tau': 0.1, 'omega': 0.1,
              'mu': 0.001, 'rate_scale': 1.0 / 0.33}
    sim = XSR(**params)
    np.random.seed(args.seed + ep)
    sim.randomly_seed_sim()
    total, disc, treat, resist = 0., 0., [], []
    for t in range(len(TIMES) - 1):
        X, S, R = np.sum(sim.X_now), np.sum(sim.S_now), np.sum(sim.R_now)
        r_frac = R / (R + S) if S + R > 0 else 0. # as SAC's update_state
        action = choose_action(pol, X / (X + S + R), r_frac)
        sim.X_now = np.array([(1-action)*X, action*X])
        sim.S_now = np.array([(1-action)*S, action*S])
        sim.R_now = np.array([(1-action)*R, action*R])
        prev = sim.healthy_days / np.sum(sim.N_now)
        with contextlib.redirect_stdout(io.StringIO()):
            sim.run_step(action, TIMES[t], TIMES[t+1])
        reward = (sim.healthy_days / np.sum(sim.N_now) - prev) / TIME_STEP
        total += reward
        disc += GAMMA**t * reward
        treat.append(action)
        resist.append(r_frac)
    return dict(panel=panel, fit_cost=fc, fit_benefit=fb, policy=name, sim=ep, discounted_return=disc,
                reward=total / (len(TIMES) - 1), treatment=np.mean(treat), resistance=np.mean(resist))

def summarize(df, tag):

    """ Mean +/- SE of the discounted return, and paired differences (same episodes) vs SAC """

    out = []
    for panel, g in df.groupby('panel'):
        wide = g.pivot(index='sim', columns='policy', values='discounted_return').dropna()
        refs = [(c, 'vs_SAC') for c in wide if c.startswith('SAC')]
        for name in wide:
            v = wide[name]
            row = dict(panel=panel, policy=name, discounted_return=v.mean(), se=v.std(ddof=1) / np.sqrt(len(v)),
                       reward_per_step=g[g.policy == name].reward.mean(),
                       treatment=g[g.policy == name].treatment.mean(), resistance=g[g.policy == name].resistance.mean())
            for ref, label in refs:
                d = v - wide[ref]
                row[label], row[label + '_se'] = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
            out.append(row)
    summary = pd.DataFrame(out)
    summary.to_csv(os.path.join(args.out_dir, f'summary{tag}.csv'), index=False)
    pd.set_option('display.width', 200)
    print(summary.round(4).to_string(index=False))

if __name__ == '__main__':

    os.makedirs(args.out_dir, exist_ok=True)
    tag = args.tag + ('_test' if args.quick_test else '')
    if args.combine:
        import glob
        files = sorted(f for f in glob.glob(os.path.join(args.out_dir, 'per_episode*.csv')) if '_test' not in f)
        print('Combining', [os.path.basename(f) for f in files])
        df = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates(['panel', 'policy', 'sim'])
        summarize(df, '')
        raise SystemExit
    policies = load_policies()
    jobs = [(panel, fc, fb, name, pol, ep) for panel, fc, fb, *_ in REGIMES for name, pol in policies[panel].items()
            if args.policies is None or any(p in name for p in args.policies) for ep in range(args.sims)]
    print(f'{len(jobs)} episodes on {args.workers} workers', flush=True)
    start = time.time()
    rows = []
    with mp.Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(run_episode, jobs, chunksize=1)):
            rows.append(row)
            if (i + 1) % 50 == 0:
                print(f'{i+1}/{len(jobs)} episodes, {(time.time()-start)/60:.1f} min', flush=True)
    df = pd.DataFrame(rows).sort_values(['panel', 'policy', 'sim'])
    df.to_csv(os.path.join(args.out_dir, f'per_episode{tag}.csv'), index=False)
    summarize(df, tag)
    print(f'Done in {(time.time()-start)/60:.1f} min')
