#!/usr/bin/env python3
"""Table 2 (fc=0.2, fb=0.8): per-surveillance-cost summary over the agents in --pomdp_dir, from each run's summary.csv.
surveillance = mean fraction sampled; cost = surveillance * surveil_cost; net_gain = learned - fixed reward (the learned reward
already pays the sampling cost); benefit = net_gain + cost; net_gain_sd = SD over agents; reps_positive/negative = agents with
net_gain > 0 / < 0; fixed_reward = fixed-treatment reward (no surveillance)."""
import argparse, glob, os
import pandas as pd
p = argparse.ArgumentParser()
p.add_argument('--pomdp_dir', required=True); p.add_argument('--out', required=True)
p.add_argument('--fit_cost', type=float, default=0.2); p.add_argument('--fit_benefit', type=float, default=0.8)
a = p.parse_args()
s = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(a.pomdp_dir, '*_rep=*', 'summary.csv'))])
s = s[(s.fit_cost == a.fit_cost) & (s.fit_benefit == a.fit_benefit)]
rows = []
for c, g in s.groupby('surveil_cost'):
    surv = g.dynamic_surveillance.mean(); net = g.diff_reward.mean(); cost = g.dynamic_surveillance.mul(c).mean()
    rows.append(dict(surveil_cost=c, surveillance=surv, benefit=net + cost, cost=cost, net_gain=net,
                     net_gain_sd=g.diff_reward.std(ddof=1), reps_positive=int((g.diff_reward > 0).sum()),
                     reps_negative=int((g.diff_reward < 0).sum()), fixed_reward=g.fixed_reward.mean()))
pd.DataFrame(rows).to_csv(a.out, index=False); print(pd.DataFrame(rows).to_string()); print('agents per cost:', s.groupby('surveil_cost').size().tolist())
