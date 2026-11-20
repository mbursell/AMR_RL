#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model 2: SAC for the partially observed XSR model. At each decision the agent chooses a surveillance level (fraction of infections
sampled) and a treatment level, acting on a belief state: a discrete distribution over the resistant fraction rho on the grid
0, 0.05, ..., 1.

Between decisions the belief is propagated with a Gaussian drift step, then updated with the samples by Bayes' rule in log space.
With --surveil_scale log, the raw action u in [0, 1] is mapped to a sampling fraction surveil_min^(1-u), so the agent can choose very
small fractions precisely. The sampling cost is relative_cost x fraction sampled, and logged surveillance values are always the fraction
sampled. The entropy temperature is fixed unless --tune_entropy is given. The learned policy is evaluated against a fixed treatment
without surveillance on the same seeded simulations. Time is in infectious generations (XSRSim_scaled.py).

The manuscript runs are in RL/Model_2/HPC/run_surveil_cost_sweep_fc0.2_5rep.sh and run_surveil_fitgrid_sweep.sh.

@author: maddybursell
"""

# [Final_Manuscript] find the repo root (the folder holding Simulation/) and make its shared modules importable from any working directory
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while _d != _os.path.dirname(_d) and not _os.path.isdir(_os.path.join(_d, 'Simulation')): _d = _os.path.dirname(_d)
for _p in ('Simulation', 'Fixed_Treatment', 'RL/Model_2'): _sys.path.insert(0, _os.path.join(_d, _p))
import tensorflow as tf
from tensorflow import keras
import tensorflow_probability as tfp
import numpy as np
import scipy
import scipy.stats
import pandas as pd
import matplotlib
matplotlib.use("Agg") # no display on HPC nodes
import matplotlib.pyplot as plt
import seaborn as sns
from XSRSim_scaled import XSR # rates rescaled so that 1 time unit = 1 infectious generation (see rate_scale)
from datetime import date
import time
import os
import argparse

class SAC:

    def __init__(self,
                 learning_rate = .0006,
                 gamma = 0.8,
                 tau = 0.005,
                 batch_size = 256,
                 seed=None,
                 trial_number=None,
                 relative_cost=0.0,
                 alpha = 0.005,
                 fit_cost = 0.8,
                 fit_benefit = 0.2,
                 tune_entropy = False,
                 total_episodes = 500,
                 warm_up_episodes = 50,
                 updates_per_step = 2,
                 belief_drift_sd = 0.05, # sd (in rho units) of the per-step random-walk drift of the rho belief; 0 = static rho
                 surveil_scale = 'log',
                 horizon = 200, # episode length in time units = infectious generations (decision every time_step = 5)
                 surveil_min = 1e-4,
                 rep = None,
                 output_dir = None,
                 results_dir = None):

        # Seed numpy (XSRSim uses the global np.random) and tensorflow for reproducible runs
        self.seed = seed
        if seed is not None:
            np.random.seed(seed)
            tf.random.set_seed(seed)
        self.rng = np.random.default_rng(seed)

        # Hyperparameters to optimize
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.tau = tau # soft update rate of target V network (applied after every gradient update)
        self.batch_size = batch_size

        self.alpha = alpha
        self.tune_entropy = tune_entropy

        # Belief grid over rho: 21 evenly spaced states 0, 0.05, ..., 1 with a uniform prior (matches the uniform initial
        # resistant fraction drawn by XSRSim_scaled). belief_pos = the coordinate the drift kernel works in (rho itself).
        self.belief_vals = np.round(np.arange(0,1.0001,0.05), 10)
        self.belief_pos = self.belief_vals.copy()
        self.belief_prior = np.ones(len(self.belief_vals)) / len(self.belief_vals) # uniform
        self.num_states = len(self.belief_vals)
        self.num_actions = 2

        # Set up network models
        self.actor_model = self.get_actor()
        self.criticV_model = self.get_criticV()
        self.criticQ1_model = self.get_criticQ()
        self.criticQ2_model = self.get_criticQ()

        self.actor_optimizer = tf.keras.optimizers.Adam(self.learning_rate)
        self.criticV_optimizer = tf.keras.optimizers.Adam(self.learning_rate)
        self.criticQ1_optimizer = tf.keras.optimizers.Adam(self.learning_rate)
        self.criticQ2_optimizer = tf.keras.optimizers.Adam(self.learning_rate)
        self.alpha_optimizer = tf.keras.optimizers.Adam(self.learning_rate)

        # Set up target networks for more stable training and prevent overfitting of batch data
        self.use_targets = True
        if self.use_targets:
            self.target_criticV = self.get_criticV()
            self.target_criticV.set_weights(self.criticV_model.get_weights())

        # Set up automatic entropy tuning (only used if tune_entropy = True)
        self.target_entropy = -np.prod((self.num_actions,)).item() # heuristic for computing entropy constraint
        self.log_alpha = tf.Variable(np.log(self.alpha),dtype=tf.float32,trainable=True)

        # Training Parameters
        self.replay_size = 10000
        self.buffer_states = np.zeros((self.replay_size, self.num_states), dtype=np.float32)
        self.buffer_actions = np.zeros((self.replay_size, self.num_actions), dtype=np.float32)
        self.buffer_rewards = np.zeros((self.replay_size, 1), dtype=np.float32)
        self.buffer_next_states = np.zeros((self.replay_size, self.num_states), dtype=np.float32)
        self.buffer_idx = 0 # next slot to write
        self.buffer_count = 0 # number of filled slots

        self.treat_cost = 0.5
        self.fit_cost = fit_cost
        self.fit_benifit = fit_benefit
        self.nu = [.33,.33]
        self.rate_scale = 1.0 / self.nu[0] # rescales all rates so 1 time unit = 1 infectious generation (effective nu = 1; R0 unchanged)
        self.treat_tau = 0.1
        self.omega = 0.1
        self.mu = 0.001
        self.relative_cost = relative_cost # cost to sampling
        self.params= {'treat_cost': self.treat_cost,
         'fit_cost': self.fit_cost,
         'fit_benifit': self.fit_benifit,
         'nu': self.nu,
         'rate_scale': self.rate_scale,
         'tau': self.treat_tau,
         'omega': self.omega,
         'mu': self.mu, # 0.001 to get mut on average every 10 time steps
         'relative_cost': self.relative_cost}
        self.sim = XSR(**self.params)

        # Belief state: discrete distribution over rho on the grid defined above

        # Prediction step of the belief filter: rho drifts between observations, modeled as a
        # discretized Gaussian random walk in the grid coordinate belief_pos (log-odds, or rho on the linear grid) with sd
        # belief_drift_sd per step. Without this the filter
        # assumes rho is constant, becomes overconfident and cannot follow rho as it changes.
        self.belief_drift_sd = belief_drift_sd
        if belief_drift_sd > 0:
            diffs = self.belief_pos[:,np.newaxis] - self.belief_pos[np.newaxis,:]
            kernel = np.exp(-0.5 * (diffs / belief_drift_sd)**2)
            self.belief_kernel = kernel / np.sum(kernel, axis=0, keepdims=True) # columns sum to 1
        else:
            self.belief_kernel = np.eye(len(self.belief_vals))

        # Training Cont.
        self.time_step = 5 # time units (= infectious generations) between decisions
        self.horizon = horizon
        self.times = list(range(0,self.horizon+1,self.time_step)) # horizon generations, horizon / time_step decisions
        self.max_step_reward = 1.0 * self.time_step
        self.max_step_cost = 1.0 * self.time_step
        self.warm_up_episodes = warm_up_episodes # pre-training episodes with random actions
        # How the raw surveillance action u in [0,1] maps to the fraction of infected hosts sampled:
        #   linear: fraction = u
        #   log:    fraction = surveil_min^(1 - u), i.e. log-spaced from surveil_min (u = 0) to 1 (u = 1),
        #           which gives the agent fine control over very small sampling fractions
        if surveil_scale not in ('linear', 'log'):
            raise ValueError("surveil_scale must be 'linear' or 'log'")
        if not 0. < surveil_min < 1.:
            raise ValueError("surveil_min must be between 0 and 1")
        self.surveil_scale = surveil_scale
        self.surveil_min = surveil_min

        self.warm_up = True
        self.total_episodes = total_episodes
        self.updates_per_step = updates_per_step # gradient updates per env step collected (sim is the bottleneck, so updates are cheap)

        # Set up output
        self.ql_params = {"gamma": self.gamma, "alpha": self.alpha, "tune_entropy": self.tune_entropy,
                          "learning_rate": self.learning_rate, "tau": self.tau, "batch_size": self.batch_size,
                          "total_episodes": self.total_episodes, "warm_up_episodes": self.warm_up_episodes,
                          "updates_per_step": self.updates_per_step, "horizon": self.horizon, "belief_drift_sd": self.belief_drift_sd,
                          "init_rho": "uniform",
                          "surveil_scale": self.surveil_scale, "surveil_min": self.surveil_min,
                          "seed": self.seed, "rep": rep}
        if output_dir is None:
            output_dir = (date.today().isoformat() + "_XSR_SAC_surveil_rho_fc=" + str(self.fit_cost) + "_fb=" + str(self.fit_benifit)
                          + "_cost=" + str(self.relative_cost) + "_alpha=" + str(self.alpha))
            if self.surveil_scale == 'log':
                output_dir += "_logsurv"
            if trial_number is not None:
                output_dir += "_trial=" + str(trial_number)
            if rep is not None:
                output_dir += "_rep=" + str(rep)
            if results_dir is not None:
                output_dir = os.path.join(results_dir, output_dir)
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        pd.DataFrame.from_dict({k: str(v) for k, v in self.params.items()}, orient='index', columns=['value']).to_csv(self.output_dir + '/XSR_params.csv', index_label='param')
        pd.DataFrame.from_dict({k: str(v) for k, v in self.ql_params.items()}, orient='index', columns=['value']).to_csv(self.output_dir + '/QL_params.csv', index_label='param')

    def get_actor(self):

        """
            Actor net takes states s as input
            Ouput is mu and log_sigma params of the pre-squash normal dist for each action

            Outputs are linear (unbounded); bounding to [0,1] is done in policy() by tanh squashing
        """

        # State as input
        state_input = keras.layers.Input(shape=(self.num_states,))
        state_out = keras.layers.Dense(16, activation="relu")(state_input)
        state_out = keras.layers.Dense(32, activation="relu")(state_out)

        # Layers for surveillance actions
        surv_mu_hidden_layer = keras.layers.Dense(32, activation='relu')(state_out) # Additional layer
        surv_mu_out = keras.layers.Dense(1, activation=None)(surv_mu_hidden_layer)

        surv_std_hidden_layer = keras.layers.Dense(32, activation='relu')(state_out) # Additional layer
        surv_std_out = keras.layers.Dense(1, activation=None)(surv_std_hidden_layer) # this is log_sigma

        # Layers for treatment actions
        treat_mu_hidden_layer = keras.layers.Dense(32, activation='relu')(state_out) # Additional layer
        treat_mu_out = keras.layers.Dense(1, activation=None)(treat_mu_hidden_layer)

        treat_std_hidden_layer = keras.layers.Dense(32, activation='relu')(state_out) # Additional layer
        treat_std_out = keras.layers.Dense(1, activation=None)(treat_std_hidden_layer) # this is log_sigma

        # Create the Model, specifying all inputs and outputs
        model = tf.keras.Model(inputs=state_input, outputs=[surv_mu_out, surv_std_out, treat_mu_out, treat_std_out])

        print("Actor model summary:")
        model.summary()

        return model

    def get_criticQ(self):

        """
            CriticQ net takes both state s and action a as a concatenated input.
            Output is predicted Q-value for this state-action pair.
        """

        # State as input
        state_input = keras.layers.Input(shape=(self.num_states,))
        state_out = keras.layers.Dense(16, activation="relu")(state_input)
        state_out = keras.layers.Dense(32, activation="relu")(state_out)

        # Action as input
        action_input = keras.layers.Input(shape=(self.num_actions,))
        action_out = keras.layers.Dense(32, activation="relu")(action_input)

        # Both are passed through seperate layer before concatenating
        concat = keras.layers.Concatenate()([state_out, action_out])

        out = keras.layers.Dense(32, activation="relu")(concat)
        out = keras.layers.Dense(32, activation="relu")(out)
        outputs = keras.layers.Dense(1, activation=None)(out)

        # Outputs single value for give state-action
        model = tf.keras.Model([state_input, action_input], outputs)

        print("CriticQ model summary:")
        model.summary()

        return model

    def get_criticV(self):

        """
            CriticV net takes state s as input.
            Output is predicted state value V for this state.
        """

        model = keras.models.Sequential([
            keras.layers.Input(shape=(self.num_states,)),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(1, activation=None)
        ])

        print("CriticV model summary:")
        model.summary()

        return model

    def policy(self, state, return_mu_sigma=False, deterministic=False):

        """
            Sample actions from a tanh-squashed Normal dist and their log probs

            z ~ Normal(mu, sigma) is sampled with the reparameterization trick, then squashed
            to an action in [0,1] with a = (tanh(z) + 1) / 2.

            log_probs include the change-of-variables correction:
                log p(a) = log N(z; mu, sigma) - log(da/dz),  da/dz = (1 - tanh(z)^2) / 2
        """

        state = tf.reshape(tf.cast(state, tf.float32), [-1, self.num_states])
        surv_mu, surv_log_std, treat_mu, treat_log_std = self.actor_model(state)
        mu = tf.concat([surv_mu, treat_mu], axis=1)
        log_std = tf.concat([surv_log_std, treat_log_std], axis=1)

        # Prevent extremely small or large standard deviations
        log_std = tf.clip_by_value(log_std, -5.0, 1.0)
        sigma = tf.exp(log_std)

        if deterministic:
            z = mu
            log_probs = tf.zeros_like(mu[:, :1])
        else:
            z = mu + sigma * tf.random.normal(tf.shape(mu))
            gauss_log_probs = tfp.distributions.Normal(mu, sigma).log_prob(z)
            # Numerically stable log(da/dz) = log(1 - tanh(z)^2) - log(2) = 2 * (log(2) - z - softplus(-2z)) - log(2)
            log_det = 2. * (np.log(2.) - z - tf.math.softplus(-2. * z)) - np.log(2.)
            log_probs = tf.reduce_sum(gauss_log_probs - log_det, axis=1, keepdims=True) # joint log prob of both actions

        # Actions: column 0 = surveillance, column 1 = treatment
        actions = (tf.tanh(z) + 1.0) / 2.0

        if return_mu_sigma:
            # Report mean actions (surveillance as fraction sampled, treatment in [0,1]) and sigma of the pre-squash Gaussian
            mean_actions = (tf.tanh(mu) + 1.0) / 2.0
            return (
                actions,
                log_probs,
                tf.reduce_mean(self.surveil_fraction(mean_actions[:, 0])),
                tf.reduce_mean(sigma[:, 0]),
                tf.reduce_mean(mean_actions[:, 1]),
                tf.reduce_mean(sigma[:, 1])
            )
        else:
            return actions, log_probs

    def surveil_fraction(self, u):

        """ Fraction of infected hosts sampled for a raw surveillance action u in [0,1] (numpy or tensor) """

        if self.surveil_scale == 'log':
            return self.surveil_min ** (1.0 - u)
        return u

    def env_actions(self, actions):

        """
            Convert raw policy actions (array of shape [n, 2] or [2]) to the actions applied to the sim:
            column 0 becomes the fraction of infected hosts sampled, column 1 (treatment) is unchanged.
        """

        actions = np.array(actions, dtype=float)
        actions[..., 0] = self.surveil_fraction(actions[..., 0])
        return actions

    @tf.function
    def act(self, state, deterministic=False):

        """ Compiled single-state policy for stepping through the env """

        actions, _log_probs = self.policy(state, deterministic=deterministic)
        return actions[0]

    @tf.function
    def train_step(self, states, actions, rewards, next_states, tune_entropy):

        gamma = self.gamma
        alpha = tf.exp(self.log_alpha) # temperature parameter determines the relative importance of the entropy term against the reward

        # Update alpha - temp that determines the relative importance of the entropy term against the reward
        if tune_entropy:
            _new_actions, log_probs = self.policy(states)
            with tf.GradientTape() as tape:
                alpha_loss = tf.reduce_mean(-tf.exp(self.log_alpha) * tf.stop_gradient(log_probs + self.target_entropy))
            alpha_grad = tape.gradient(alpha_loss, [self.log_alpha])
            self.alpha_optimizer.apply_gradients(zip(alpha_grad, [self.log_alpha]))
            alpha = tf.exp(self.log_alpha)
        else:
            alpha_loss = tf.constant(0.0)

        # Update both q functions
        if self.use_targets:
            v_next = self.target_criticV(next_states, training=True)
        else:
            v_next = self.criticV_model(next_states, training=True)
        q_target = tf.stop_gradient(rewards + gamma * v_next) # no terminal states: episodes are truncated, not ended
        with tf.GradientTape(persistent=True) as tape:
            q_1_pred = self.criticQ1_model([states, actions], training=True)
            q_2_pred = self.criticQ2_model([states, actions], training=True)
            qf_1_loss = tf.reduce_mean(tf.square(q_1_pred - q_target))
            qf_2_loss = tf.reduce_mean(tf.square(q_2_pred - q_target))
        q1_grad = tape.gradient(qf_1_loss, self.criticQ1_model.trainable_variables)
        self.criticQ1_optimizer.apply_gradients(zip(q1_grad, self.criticQ1_model.trainable_variables))
        q2_grad = tape.gradient(qf_2_loss, self.criticQ2_model.trainable_variables)
        self.criticQ2_optimizer.apply_gradients(zip(q2_grad, self.criticQ2_model.trainable_variables))
        del tape

        # Update value function based on new actions chosen by actor
        new_actions, log_probs = self.policy(states)
        q_new = tf.minimum(self.criticQ1_model([states, new_actions], training=True),
                           self.criticQ2_model([states, new_actions], training=True))
        v_target = tf.stop_gradient(q_new - alpha * log_probs)
        with tf.GradientTape() as tape:
            v_pred = self.criticV_model(states, training=True)
            vf_loss = tf.reduce_mean(tf.square(v_pred - v_target))
        value_grad = tape.gradient(vf_loss, self.criticV_model.trainable_variables)
        self.criticV_optimizer.apply_gradients(zip(value_grad, self.criticV_model.trainable_variables))

        # Update actor model
        with tf.GradientTape() as tape:
            new_actions,log_probs,surv_mu,surv_sigma,treat_mu,treat_sigma = self.policy(states,return_mu_sigma=True)
            q1_new_actions = self.criticQ1_model([states, new_actions], training=True)
            q2_new_actions = self.criticQ2_model([states, new_actions], training=True)
            critic_value = tf.minimum(q1_new_actions, q2_new_actions)
            actor_loss = tf.reduce_mean(alpha * log_probs - critic_value)
        actor_grad = tape.gradient(actor_loss,self.actor_model.trainable_variables)
        self.actor_optimizer.apply_gradients(zip(actor_grad,self.actor_model.trainable_variables))

        # Soft update of target V network after every gradient update
        if self.use_targets:
            for t_var, var in zip(self.target_criticV.variables, self.criticV_model.variables):
                t_var.assign(self.tau * var + (1. - self.tau) * t_var)

        qf_loss = qf_1_loss + qf_2_loss
        return qf_loss, vf_loss, actor_loss, alpha_loss, alpha, surv_mu, surv_sigma, treat_mu, treat_sigma

    def update_models(self,tune_entropy=False):

        states, actions, rewards, next_states = self.sample_experiences()
        out = self.train_step(tf.constant(states), tf.constant(actions), tf.constant(rewards), tf.constant(next_states), tune_entropy)
        out = [float(x) for x in out]
        if np.isnan(out[2]):
            print('WARNING: Actor loss is NaN')
        return out

    def store_experience(self, state, action, reward, next_state):

        self.buffer_states[self.buffer_idx] = state
        self.buffer_actions[self.buffer_idx] = action
        self.buffer_rewards[self.buffer_idx] = reward
        self.buffer_next_states[self.buffer_idx] = next_state
        self.buffer_idx = (self.buffer_idx + 1) % self.replay_size
        self.buffer_count = min(self.buffer_count + 1, self.replay_size)

    def sample_experiences(self):

        """
            Sample experiences from replay buffer
        """

        indices = self.rng.integers(self.buffer_count, size=self.batch_size)
        return (self.buffer_states[indices], self.buffer_actions[indices],
                self.buffer_rewards[indices], self.buffer_next_states[indices])

    def true_rho(self):

        """ True resistant fraction of infections in sim """

        I_now = np.sum(self.sim.S_now) + np.sum(self.sim.R_now)
        return np.sum(self.sim.R_now) / np.max([1.0, I_now]) # max ensures denom is not zero

    def update_belief(self, belief_probs, sample_count, resist_count):

        """
            Bayes filter for belief over rho:
                predict: b_pred = K b (rho drifts during the step)
                update:  b_next ∝ Binom(resist_count | sample_count, rho) * b_pred
            Done in log space so large sample counts can't underflow the normalizer.
        """

        pred_probs = self.belief_kernel @ belief_probs
        if sample_count == 0:
            return pred_probs / np.sum(pred_probs)

        log_like = scipy.stats.binom.logpmf(resist_count, sample_count, self.belief_vals)
        with np.errstate(divide='ignore'):
            log_post = log_like + np.log(pred_probs)
        if not np.any(np.isfinite(log_post)):
            print("Bad belief update: keeping predicted belief")
            return pred_probs / np.sum(pred_probs)
        log_post -= scipy.special.logsumexp(log_post)
        return np.exp(log_post)

    def run_one_step(self,belief_probs, start_time, end_time, mode = 'training', fixed_action = None, store = True, surveil_override = None):

        """
            Play a single step using current policy

            Mode determines how actions are chosen:
                warmup: actions are chosen uniformly at random
                training: (default) actions are chosen according to current policy
                testing: actions are chosen deterministically (sigma = 0) according to learned policy
                fixed: actions are fixed at fixed_action = (fraction sampled, treat)

            Returns the action applied to the sim: (fraction of infected hosts sampled, treatment level)

        """

        # raw_action is what the policy outputs (and what is stored for training); action is what is applied
        # to the sim, with surveillance converted to the fraction of infected hosts sampled
        if mode == 'warmup':
            raw_action = self.rng.uniform(size=2)
        elif mode == 'training':
            raw_action = self.act(tf.constant(belief_probs, tf.float32), deterministic=False).numpy()
        elif mode == 'testing':
            raw_action = self.act(tf.constant(belief_probs, tf.float32), deterministic=True).numpy()
        elif mode == 'fixed':
            raw_action = None # fixed_action is already (fraction sampled, treatment)

        if raw_action is None:
            action = np.array(fixed_action, dtype=float)
        else:
            action = self.env_actions(raw_action)

        # Ablation: the policy still chooses treatment from its belief, but the fraction sampled is replaced
        # (e.g. 0 = no surveillance, so the belief never receives observations)
        if surveil_override is not None:
            action[0] = surveil_override

        # Split into surveil and treat action
        surveil_action = float(action[0])
        treat_action = float(action[1])

        # Store previous rewards /costs
        prev_healthy_days = self.sim.healthy_days / np.sum(self.sim.N_now)

        # Run simulation forward one step
        # run_step itself splits each compartment into untreated / treated whole individuals using the
        # treatment level; splitting them here as well (as the deterministic version did) leaves fractional
        # counts that round to e.g. -4e-16 and crash the sim's event sampling.
        self.sim.run_step(treat_action,start_time,end_time)

        # Compute rewards and costs
        step_reward = ((self.sim.healthy_days / np.sum(self.sim.N_now)) - prev_healthy_days) / self.max_step_reward
        step_cost = self.params['relative_cost'] * surveil_action
        net_reward = step_reward - step_cost

        # Sample infections at end of step and update belief state
        I_now = np.sum(self.sim.S_now) + np.sum(self.sim.R_now)
        if np.isnan(surveil_action) or np.isnan(I_now):
            print("NaN detected!")
            sample_count = 0
        else:
            sample_count = int(np.round(surveil_action * I_now))
        resist_count = self.rng.binomial(sample_count, self.true_rho())
        next_belief_probs = self.update_belief(belief_probs, sample_count, resist_count)

        if store and raw_action is not None:
            self.store_experience(belief_probs, raw_action, net_reward, next_belief_probs)

        return next_belief_probs, action, net_reward

    def plot_policy(self, png_file, csv_file=None):

        """
            Deterministic policy for beliefs concentrated on each rho grid value
            (with the same spread as a belief after one drift step), plus the uniform belief.
        """

        beliefs = self.belief_kernel.T.copy() # row i = belief concentrated at belief_vals[i] after drift
        beliefs = np.vstack([beliefs, self.belief_prior])
        actions, _log_probs = self.policy(beliefs, deterministic=True)
        actions = self.env_actions(actions.numpy())

        fig, ax = plt.subplots(1, 1, figsize=(5, 3.5))
        ax.plot(self.belief_pos, actions[:-1,0], label='Surveillance', linewidth=2.0)
        ax.plot(self.belief_pos, actions[:-1,1], label='Treatment', linewidth=2.0)
        ax.axhline(actions[-1,0], color='C0', linestyle=':', label=f'Surveil (uniform belief)')
        ax.axhline(actions[-1,1], color='C1', linestyle=':', label=f'Treat (uniform belief)')
        ax.set_xlabel('Believed resistant fraction')
        ax.set_ylabel('Action')
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=7)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        fig.tight_layout()
        fig.savefig(png_file, dpi=200)
        plt.close(fig)

        if csv_file:
            pd.DataFrame({'belief_rho': list(self.belief_vals) + ['uniform'],
                          'surveil': actions[:,0], 'treat': actions[:,1]}).to_csv(csv_file, index=False)

    def plot_training(self,values,label,fig_name):

        def moving_average(y,window=40):

            window = min(window, len(y))
            avg_y = []
            for idx in range(len(y) - window + 1):
                avg_y.append(np.mean(y[idx:idx+window]))
            for idx in range(window - 1):
                avg_y.insert(0, np.nan)

            return avg_y

        sns.set(style="darkgrid")
        fig, axs = plt.subplots(1, 1)
        sns.lineplot(x=list(range(len(values))), y=values, ax=axs)
        move_avg = moving_average(values)
        plt.plot(list(range(len(values))), move_avg, '--')
        axs.set_xlabel('Episode')
        axs.set_ylabel(label)
        fig.tight_layout()
        fig.set_size_inches(5, 3.5)
        fig.savefig(fig_name, dpi=200)
        plt.close(fig)

    def plot_policy_by_stat(self,output_dir):

        """ Policy as a function of summary statistics of the belief (beta-shaped beliefs on the rho grid) """

        self.plot_policy_by_stat_beta(output_dir)

    def plot_policy_by_stat_beta(self,output_dir):

        """
            Plot optimal policy as a function of a
            summary statistic of the beleif state

            First samples representative belief states from a beta distribution.
        """

        from scipy.stats import beta

        states = np.clip(self.belief_vals, 0.01, 0.99) # values corresponding to the belief states (clipped to avoid boundary states)

        beta_params = [] # list of paired alpha / beta shaped params
        belief_states = []
        mu_vals = np.arange(0.1,1.0,0.1) # mean values
        mu_vals = np.insert(mu_vals, 0, 0.01)
        mu_vals = np.append(mu_vals, 0.99)
        entropy_vals = []
        mean_vals = []
        for mu in mu_vals:
            max_var = mu * (1-mu)
            var_vals = np.arange(0.01,max_var,0.01) # variance values
            for var in var_vals:

                # Reparameterize back to alpha and beta shape params
                v = (mu * (1-mu))/var - 1.0
                a = mu*v
                b = (1-mu)*v
                beta_params.append([a,b])

                # Compute uncertainty / entropy
                entropy = beta.entropy(a, b)
                entropy_vals.append(np.exp(entropy))

                # Compute exact mean
                mean_vals.append(beta.stats(a, b, moments='m'))

                # Sample a discretized belief state from pdf
                belief_st = beta.pdf(states, a, b)
                belief_st = belief_st / np.sum(belief_st)
                belief_states.append(belief_st)

        beta_params = np.array(beta_params)
        entropy_vals = np.array(entropy_vals)
        mean_vals = np.array(mean_vals)

        # Compute "optimal" actions based on policy
        states_tensor = tf.convert_to_tensor(np.array(belief_states), np.float32)
        p_samples = 100 # num of stochastic policies to sample, was set to 100
        surveil_actions = np.zeros([len(belief_states),p_samples])
        treat_actions = np.zeros([len(belief_states),p_samples])
        for i in range(p_samples):
            actions, _log_probs = self.policy(states_tensor,deterministic=False)
            actions = self.env_actions(actions.numpy())
            surveil_actions[:,i] = actions[:,0] # 0 if sampling actions, 1 if treat actions
            treat_actions[:,i] = actions[:,1] # 0 if sampling actions, 1 if treat actions
        surveil_actions = np.mean(surveil_actions, axis=1) # take mean over stoch policy samples
        treat_actions = np.mean(treat_actions, axis=1) # take mean over stoch policy samples

        # Bin belief states based on mean and entropy values
        mu_bin_idxs = np.digitize(mean_vals,mu_vals,right=True)
        entropy_bins = np.arange(0.1,1.01,0.1)
        entropy_bin_idxs = np.digitize(entropy_vals,entropy_bins,right=True)

        # Plot opt policies as a 1D line plot
        fig, ax = plt.subplots(1, 1, figsize=(5, 3.5))
        opt_actions = []
        for i, st in enumerate(entropy_bins):
                entropy_set =  np.where(entropy_bin_idxs == i)
                avg_opt_action = np.mean(surveil_actions[entropy_set]) if len(entropy_set[0]) else np.nan
                opt_actions.append(avg_opt_action)
        sns.lineplot(x=entropy_bins, y=opt_actions, linewidth=2.0)
        ax.set_xlabel('Entropy of belief state')
        ax.set_ylabel('Opt surveil action')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        fig.tight_layout()
        fig.savefig(output_dir + '/' + 'opt_surveil_actions_by_entropy.png', dpi=200)
        plt.close(fig)
        pd.DataFrame({'entropy_bin': entropy_bins, 'surveil': opt_actions,
                      'n_beliefs': [int(np.sum(entropy_bin_idxs == i)) for i in range(len(entropy_bins))]}
                     ).to_csv(output_dir + '/opt_surveil_actions_by_entropy.csv', index=False)

        fig, ax = plt.subplots(1, 1, figsize=(5, 3.5))
        opt_actions = []
        for i, st in enumerate(mu_vals):
                mu_set =  np.where(mu_bin_idxs == i)
                avg_opt_action = np.mean(treat_actions[mu_set]) if len(mu_set[0]) else np.nan
                opt_actions.append(avg_opt_action)
        sns.lineplot(x=mu_vals, y=opt_actions, linewidth=2.0)
        ax.set_xlabel('Mean of belief state')
        ax.set_ylabel('Opt treat action')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        fig.tight_layout()
        fig.savefig(output_dir + '/' + 'opt_treat_actions_by_mean.png', dpi=200)
        plt.close(fig)
        pd.DataFrame({'mean_bin': mu_vals, 'treat': opt_actions,
                      'n_beliefs': [int(np.sum(mu_bin_idxs == i)) for i in range(len(mu_vals))]}
                     ).to_csv(output_dir + '/opt_treat_actions_by_mean.csv', index=False)

    def plot_dynamics(self,X_history, S_history, R_history, output, bars="std", title="Population Dynamics Across RL Episodes"):

        total_history = X_history + S_history + R_history
        X_history = X_history / total_history
        S_history = S_history / total_history
        R_history = R_history / total_history

        X_mean = np.mean(X_history, axis=0)
        S_mean = np.mean(S_history, axis=0)
        R_mean = np.mean(R_history, axis=0)

        rocket_colors = sns.color_palette("rocket", 3)

        if bars == "std":

            X_std = np.std(X_history, axis=0)
            S_std = np.std(S_history, axis=0)
            R_std = np.std(R_history, axis=0)
            X_lower = np.maximum(X_mean - X_std, 0)
            X_upper = X_mean + X_std
            S_lower = np.maximum(S_mean - S_std, 0)
            S_upper = S_mean + S_std
            R_lower = np.maximum(R_mean - R_std, 0)
            R_upper = R_mean + R_std

        if bars == "quantile":
            X_lower = np.quantile(X_history, 0.025, axis=0)
            X_upper = np.quantile(X_history, 0.975, axis=0)
            S_lower = np.quantile(S_history, 0.025, axis=0)
            S_upper = np.quantile(S_history, 0.975, axis=0)
            R_lower = np.quantile(R_history, 0.025, axis=0)
            R_upper = np.quantile(R_history, 0.975, axis=0)

        # Arial if installed, otherwise fall back quietly (HPC nodes often lack Arial)
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
        plt.figure(figsize=(4.5, 4))
        plt.plot(self.times, X_mean, label="X", color=rocket_colors[0])
        plt.plot(self.times, S_mean, label="S", color=rocket_colors[2])
        plt.plot(self.times, R_mean, label="R", color=rocket_colors[1])

        plt.fill_between(self.times,X_lower,X_upper,alpha=0.2, color=rocket_colors[0])
        plt.fill_between(self.times,S_lower,S_upper,alpha=0.2, color=rocket_colors[2])
        plt.fill_between(self.times,R_lower,R_upper,alpha=0.2, color=rocket_colors[1])

        plt.xlabel("Time",fontsize=10)
        plt.ylabel("Population",fontsize=10)
        plt.title(title,fontsize=12)
        plt.xticks(fontsize=9)
        plt.yticks(fontsize=9)
        plt.legend(fontsize=9)
        plt.tight_layout()
        plt.savefig(output, dpi=300, bbox_inches="tight")
        plt.close()

    def plot_sac_policy_by_belief(self,n_states=5000,n_mean_bins=20,n_entropy_bins=20):

        rng = np.random.default_rng(self.seed)

        # Generate random belief states
        alpha_values = np.array([ 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0 ]) # Generate approximately equal numbers of beliefs # for each alpha value
        n_per_alpha = n_states // len(alpha_values)
        belief_list = []
        for alpha in alpha_values:
            beliefs = rng.dirichlet( alpha=np.ones(self.num_states) * alpha, size=n_per_alpha )
            belief_list.append(beliefs)
        belief_states = np.vstack(belief_list)
        # Check that every belief state sums to 1
        assert np.allclose(belief_states.sum(axis=1),1.0)

        # Mean of belief state
        state_values = self.belief_vals
        mean_belief = np.sum(belief_states * state_values,axis=1)

        # Entropy of belief state
        entropy = -np.sum(belief_states *np.log2(np.maximum(belief_states, 1e-12)),axis=1)

        # Get SAC actions
        states_tensor = tf.convert_to_tensor(belief_states,dtype=tf.float32)
        actions, log_probs = self.policy(states_tensor,deterministic=False)
        actions = self.env_actions(actions.numpy())
        # Action 0 = sampling
        # Action 1 = treatment
        sampling_actions = actions[:, 0]
        treatment_actions = actions[:, 1]

        # MEAN BELIEF ANALYSIS
        # Create mean-belief bins
        mean_bins = np.linspace(mean_belief.min(),mean_belief.max(),n_mean_bins + 1)
        mean_bin_idxs = np.digitize(mean_belief,mean_bins) - 1

        # Average actions within mean-belief bins
        mean_vals = []
        avg_treat_by_mean = []
        avg_sampling_by_mean = []
        for i in range(n_mean_bins):

            mean_set = np.where(
                mean_bin_idxs == i
            )[0]

            if len(mean_set) == 0:
                continue

            mean_vals.append(np.mean(mean_belief[mean_set]))
            avg_treat_by_mean.append(np.mean(treatment_actions[mean_set]))
            avg_sampling_by_mean.append(np.mean(sampling_actions[mean_set]))

        mean_vals = np.array(mean_vals)
        avg_treat_by_mean = np.array(avg_treat_by_mean)
        avg_sampling_by_mean = np.array(avg_sampling_by_mean)

        # Treatment vs mean belief
        fig, ax = plt.subplots(1, 1,figsize=(5, 3.5))
        sns.regplot(x=mean_vals,y=avg_treat_by_mean,ci=None,ax=ax)
        ax.set_xlabel("Mean of belief state")
        ax.set_ylabel("Opt treat action")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(self.output_dir + "/opt_treat_actions_by_mean.png", dpi=200)
        plt.close(fig)

        # Sampling vs mean belief
        fig, ax = plt.subplots(1, 1,figsize=(5, 3.5))
        sns.regplot(x=mean_vals,y=avg_sampling_by_mean,ci=None,ax=ax)
        ax.set_xlabel("Mean of belief state")
        ax.set_ylabel("Opt sampling action")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(self.output_dir + "/opt_sampling_actions_by_mean.png", dpi=200)
        plt.close(fig)

        # ENTROPY ANALYSIS
        # Create entropy bins
        entropy_bins = np.linspace(entropy.min(),entropy.max(),n_entropy_bins + 1)
        entropy_bin_idxs = np.digitize(entropy,entropy_bins) - 1

        # Average actions within entropy bins
        entropy_vals = []
        avg_treat_by_entropy = []
        avg_sampling_by_entropy = []
        for i in range(n_entropy_bins):

            entropy_set = np.where(entropy_bin_idxs == i)[0]

            if len(entropy_set) == 0:
                continue

            entropy_vals.append(np.mean(entropy[entropy_set]))
            avg_treat_by_entropy.append(np.mean(treatment_actions[entropy_set]))
            avg_sampling_by_entropy.append(np.mean(sampling_actions[entropy_set]))
        entropy_vals = np.array(entropy_vals)
        avg_treat_by_entropy = np.array(avg_treat_by_entropy)
        avg_sampling_by_entropy = np.array(avg_sampling_by_entropy)

        # Treatment vs entropy
        fig, ax = plt.subplots(1, 1,figsize=(5, 3.5))
        sns.regplot(x=entropy_vals,y=avg_treat_by_entropy,ci=None,ax=ax)
        ax.set_xlabel("Entropy of belief state")
        ax.set_ylabel("Opt treat action")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(self.output_dir + "/opt_treat_actions_by_entropy.png", dpi=200)
        plt.close(fig)

        # Sampling vs entropy
        fig, ax = plt.subplots(1, 1,figsize=(5, 3.5))
        sns.regplot(x=entropy_vals,y=avg_sampling_by_entropy,ci=None,ax=ax)
        ax.set_xlabel("Entropy of belief state")
        ax.set_ylabel("Opt sampling action")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(self.output_dir + "/opt_sampling_actions_by_entropy.png", dpi=200)
        plt.close(fig)

        # Save Dataframes
        mean_df = pd.DataFrame({"x": mean_vals,"treatment": avg_treat_by_mean,"sampling": avg_sampling_by_mean})
        mean_df.to_csv(self.output_dir + "/policy_by_mean.csv",index=False)
        entropy_df = pd.DataFrame({"x": entropy_vals,"treatment": avg_treat_by_entropy,"sampling": avg_sampling_by_entropy})
        entropy_df.to_csv(self.output_dir + "/policy_by_entropy.csv",index=False)

        # Return results
        return {
            "belief_states": belief_states,
            "mean_belief": mean_belief,
            "entropy": entropy,
            "treatment_actions": treatment_actions,
            "sampling_actions": sampling_actions,
            "mean_vals": mean_vals,
            "avg_treat_by_mean": avg_treat_by_mean,
            "avg_sampling_by_mean": avg_sampling_by_mean,
            "entropy_vals": entropy_vals,
            "avg_treat_by_entropy": avg_treat_by_entropy,
            "avg_sampling_by_entropy": avg_sampling_by_entropy
        }

    def belief_entropy(self, belief_probs):
        
        """ Shannon entropy of a discrete belief, normalized to [0,1] (0 = certain, 1 = uniform over all rho values) """
        
        p = belief_probs[belief_probs > 0]
        return float(-np.sum(p * np.log(p)) / np.log(len(belief_probs)))
    
    def plot_policy_by_visited_entropy(self, visited_df, min_count=10):
        
        """
            Surveillance action vs entropy of the belief states actually visited by the policy
            (complements plot_policy_by_stat, which uses synthetic beta-shaped beliefs the agent may never see).
            Bins with fewer than min_count visited beliefs are left out of the plot but kept in the csv.
        """
        
        entropy_bins = np.arange(0.0, 1.01, 0.1)
        bin_idxs = np.clip(np.digitize(visited_df['belief_entropy'], entropy_bins[1:-1]), 0, len(entropy_bins) - 2)
        binned = visited_df.assign(bin_idx=bin_idxs).groupby('bin_idx').agg(
            surveil=('surveil', 'mean'), surveil_sd=('surveil', 'std'), treat=('treat', 'mean'),
            n_beliefs=('surveil', 'count')).reindex(range(len(entropy_bins) - 1))
        binned['n_beliefs'] = binned['n_beliefs'].fillna(0).astype(int)
        binned.insert(0, 'entropy_bin', (entropy_bins[:-1] + entropy_bins[1:]) / 2) # bin midpoints
        binned.to_csv(self.output_dir + '/opt_surveil_actions_by_visited_entropy.csv', index=False)
        
        plotted = binned[binned['n_beliefs'] >= min_count]
        fig, ax = plt.subplots(1, 1, figsize=(5, 3.5))
        # NaN in sparsely visited bins breaks the line so it isn't drawn across entropies the policy never visits
        ax.plot(binned['entropy_bin'], binned['surveil'].where(binned['n_beliefs'] >= min_count), linewidth=2.0, marker='o', markersize=4)
        ax.set_xlabel('Normalized entropy of visited belief state')
        ax.set_ylabel('Opt surveil action')
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.02, 1.02)
        for _, r in plotted.iterrows():
            ax.annotate(f"n={int(r['n_beliefs'])}", (r['entropy_bin'], r['surveil']), textcoords='offset points',
                        xytext=(0, 6), ha='center', fontsize=6, color='#52514e')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        fig.tight_layout()
        fig.savefig(self.output_dir + '/opt_surveil_actions_by_visited_entropy.png', dpi=200)
        plt.close(fig)
        
        return binned
    
    def eval_policy(self,sims=100,mode='testing',fixed_action=None,seed=None,surveil_override=None,label=None):

        """
            Evaluate a policy over independent sims without storing experiences.
            If seed is given, sim ep uses np.random seed + ep, so different policies evaluated with
            the same seed start from identical initial conditions (common random numbers),
            which makes paired comparisons much less noisy.
            Returns a per-sim results dataframe.
        """

        if mode == 'fixed' and fixed_action is None:
            raise ValueError("eval_policy: mode='fixed' requires fixed_action = (surveil, treat)")
        # label names the output files (default: the mode); surveil_override replaces the fraction sampled at
        # every decision while treatment still comes from the policy (0 = evaluate the policy without surveillance)
        if label is None:
            label = mode
        if surveil_override is not None and label == mode:
            raise ValueError("eval_policy: give a label when using surveil_override so normal results are not overwritten")

        # For tracking XSR dynamics
        X_history = []
        S_history = []
        R_history = []
        rows = []
        visited_rows = [] # belief state the action was chosen from at every step

        for ep in range(sims):

            if seed is not None:
                np.random.seed(seed + ep)
                self.rng = np.random.default_rng(seed + ep)
            self.sim.randomly_seed_sim()

            belief_probs = self.belief_prior.copy() # starting belief = prior over rho (uniform)

            total_reward = 0.
            surveil_list = []
            treat_list = []
            resist_list = []
            belief_err_list = []

            # for plotting dynamics
            ep_X = [np.sum(self.sim.X_now)]
            ep_S = [np.sum(self.sim.S_now)]
            ep_R = [np.sum(self.sim.R_now)]

            for time_idx in range(len(self.times)-1):

                start_time = self.times[time_idx]
                end_time = self.times[time_idx+1]
                visited_belief = belief_probs
                visited_rho = self.true_rho()
                belief_probs, action, step_reward = self.run_one_step(belief_probs, start_time, end_time, mode=mode, fixed_action=fixed_action, store=False, surveil_override=surveil_override)
                visited_rows.append({'sim': ep, 'time': start_time,
                                     'belief_entropy': self.belief_entropy(visited_belief),
                                     'belief_mean': float(np.dot(visited_belief, self.belief_vals)),
                                     'true_rho': visited_rho,
                                     'surveil': float(action[0]), 'treat': float(action[1])})

                total_reward += step_reward
                surveil_list.append(float(action[0]))
                treat_list.append(float(action[1]))
                rho = self.true_rho()
                resist_list.append(rho)
                belief_err_list.append(abs(np.dot(belief_probs, self.belief_vals) - rho))

                ep_X.append(np.sum(self.sim.X_now))
                ep_S.append(np.sum(self.sim.S_now))
                ep_R.append(np.sum(self.sim.R_now))

            rows.append({'sim': ep, 'reward': total_reward / (len(self.times)-1),
                         'surveillance': np.mean(surveil_list), 'treatment': np.mean(treat_list),
                         'resistance': np.mean(resist_list), 'belief_abs_error': np.mean(belief_err_list)})
            print('Eval (' + label + ') sim #' + str(ep) + ' Avg step reward: ' + f"{rows[-1]['reward']:.3f}")

            X_history.append(ep_X)
            S_history.append(ep_S)
            R_history.append(ep_R)

        per_sim_df = pd.DataFrame(rows)
        per_sim_df.to_csv(self.output_dir + "/" + label + "_per_sim_results.csv", index=False)
        
        # Beliefs visited under this policy and the actions taken from them
        visited_df = pd.DataFrame(visited_rows)
        visited_df.to_csv(self.output_dir + "/" + label + "_visited_beliefs.csv", index=False)
        if label == 'testing':
            self.plot_policy_by_visited_entropy(visited_df)

        # Population dynamics
        X_history = np.array(X_history, dtype=float)
        S_history = np.array(S_history, dtype=float)
        R_history = np.array(R_history, dtype=float)
        if mode == 'fixed':
            title = f'Fixed policy (surveil = {fixed_action[0]}, treat = {fixed_action[1]})'
        elif mode == 'testing':
            title = 'Learned (deterministic) policy'
        else:
            title = 'Learned (stochastic) policy'
        if surveil_override is not None:
            title += f' (surveillance fixed at {surveil_override:g})'
        self.plot_dynamics(X_history, S_history, R_history, self.output_dir + '/' + str(label) + '_avg_population_dynamics.png', bars="std", title=title)

        return per_sim_df

    def compare_policies(self,fixed_treat,sims=100,seed=12345):

        """
            Paired comparison of the learned (deterministic) policy vs two fixed-treatment baselines and vs itself
            without surveillance, on the same set of seeded sims:
                fixed:           fixed treatment, no surveillance (observations are never used, so this pays no cost)
                fixed_all:       same fixed treatment, surveying every infection at every step (pays the full cost)
                testing_nosurv:  the learned policy with the fraction sampled forced to 0 at every decision: it never gets
                                 observations (its belief only drifts) but still chooses treatment from that belief
            Writes policy_comparison.csv with means and 95% CIs, including the CIs on the paired differences
            (dynamic - fixed, dynamic - fixed_all, dynamic - testing_nosurv = value of the information,
            testing_nosurv - fixed = gain from the learned treatment alone).
        """

        dyn_df = self.eval_policy(sims=sims,mode='testing',seed=seed)
        fix_df = self.eval_policy(sims=sims,mode='fixed',fixed_action=(0.0, fixed_treat),seed=seed)
        fix_all_df = self.eval_policy(sims=sims,mode='fixed',fixed_action=(1.0, fixed_treat),seed=seed,label='fixed_all')
        nosurv_df = self.eval_policy(sims=sims,mode='testing',seed=seed,surveil_override=0.0,label='testing_nosurv')
        return self.summarize_comparison(dyn_df, fix_df, fix_all_df, nosurv_df, fixed_treat)

    def summarize_comparison(self, dyn_df, fix_df, fix_all_df, nosurv_df, fixed_treat):

        """
            Means and 95% CIs for the learned (dynamic) policy, the two fixed policies (no surveillance,
            survey everyone) and the learned policy without surveillance from their per-sim eval results,
            plus the CIs on the paired differences.
            Sims must be paired (same seeds, same order).
        """

        for other in (fix_df, fix_all_df, nosurv_df):
            if not np.array_equal(dyn_df.sim.values, other.sim.values):
                raise ValueError("summarize_comparison: dynamic and fixed sims are not paired")

        def mean_ci(x):
            half = 1.96 * np.std(x, ddof=1) / np.sqrt(len(x))
            return np.mean(x), np.mean(x) - half, np.mean(x) + half

        rows = []
        for name, df in [('dynamic', dyn_df), ('fixed', fix_df), ('fixed_all', fix_all_df), ('dynamic_no_surveillance', nosurv_df)]:
            m, lo, hi = mean_ci(df.reward.values)
            rows.append({'policy': name, 'fixed_treat': fixed_treat if name.startswith('fixed') else np.nan,
                         'mean_reward': m, 'ci_low': lo, 'ci_high': hi,
                         'mean_surveillance': df.surveillance.mean(), 'mean_treatment': df.treatment.mean(),
                         'mean_resistance': df.resistance.mean(), 'mean_belief_abs_error': df.belief_abs_error.mean()})
        for name, a, b in [('dynamic_minus_fixed', dyn_df, fix_df), ('dynamic_minus_fixed_all', dyn_df, fix_all_df),
                           ('dynamic_minus_dynamic_no_surveillance', dyn_df, nosurv_df), # value of the information
                           ('dynamic_no_surveillance_minus_fixed', nosurv_df, fix_df)]: # gain from the learned treatment alone
            m, lo, hi = mean_ci(a.reward.values - b.reward.values)
            rows.append({'policy': name, 'fixed_treat': fixed_treat,
                         'mean_reward': m, 'ci_low': lo, 'ci_high': hi})
        comp_df = pd.DataFrame(rows)
        comp_df.to_csv(self.output_dir + "/policy_comparison.csv", index=False)
        print(comp_df.to_string(index=False))

        return comp_df

    def write_summary(self, comp_df, fixed_treat, rep, seed):
        
        """ One-row summary.csv of this run for combining sweep results """
        
        dyn, fix, fix_all, nosurv, diff, diff_all, voi, treat_only = [comp_df.set_index('policy').loc[k] for k in
            ['dynamic', 'fixed', 'fixed_all', 'dynamic_no_surveillance', 'dynamic_minus_fixed', 'dynamic_minus_fixed_all',
             'dynamic_minus_dynamic_no_surveillance', 'dynamic_no_surveillance_minus_fixed']]
        train_df = pd.read_csv(self.output_dir + '/training_metrics.csv')
        pd.DataFrame([{
            'fit_cost': self.fit_cost, 'fit_benefit': self.fit_benifit, 'surveil_cost': self.relative_cost,
            'gamma': self.gamma, 'alpha': self.alpha, 'rep': rep, 'episodes': self.total_episodes, 'seed': seed,
            'final_train_reward': train_df['reward'].tail(50).mean(),
            'dynamic_reward': dyn.mean_reward, 'dynamic_reward_ci_low': dyn.ci_low, 'dynamic_reward_ci_high': dyn.ci_high,
            'dynamic_surveillance': dyn.mean_surveillance, 'dynamic_treatment': dyn.mean_treatment,
            'dynamic_resistance': dyn.mean_resistance, 'dynamic_belief_error': dyn.mean_belief_abs_error,
            'fixed_treat': fixed_treat, 'fixed_reward': fix.mean_reward,
            'fixed_resistance': fix.mean_resistance, 'fixed_belief_error': fix.mean_belief_abs_error,
            'diff_reward': diff.mean_reward, 'diff_ci_low': diff.ci_low, 'diff_ci_high': diff.ci_high,
            'fixed_all_reward': fix_all.mean_reward, 'fixed_all_resistance': fix_all.mean_resistance,
            'fixed_all_belief_error': fix_all.mean_belief_abs_error,
            'diff_all_reward': diff_all.mean_reward, 'diff_all_ci_low': diff_all.ci_low, 'diff_all_ci_high': diff_all.ci_high,
            'nosurv_reward': nosurv.mean_reward, 'nosurv_reward_ci_low': nosurv.ci_low, 'nosurv_reward_ci_high': nosurv.ci_high,
            'nosurv_treatment': nosurv.mean_treatment, 'nosurv_resistance': nosurv.mean_resistance,
            'nosurv_belief_error': nosurv.mean_belief_abs_error,
            'voi_reward': voi.mean_reward, 'voi_ci_low': voi.ci_low, 'voi_ci_high': voi.ci_high, # learned - learned without surveillance (net of cost)
            'voi_gross_reward': voi.mean_reward + self.relative_cost * dyn.mean_surveillance, # before paying for sampling
            'treat_only_diff': treat_only.mean_reward, 'treat_only_ci_low': treat_only.ci_low, 'treat_only_ci_high': treat_only.ci_high,
            'surveil_scale': self.surveil_scale, 'surveil_min': self.surveil_min,
            'output_dir': self.output_dir,
        }]).to_csv(self.output_dir + '/summary.csv', index=False)

    def train(self):

        # To store reward history of each episode
        ep_reward_list = []
        ep_critic_q_loss_list = []
        ep_critic_value_loss_list = []
        ep_actor_loss_list = []
        ep_alpha_loss_list = []
        ep_alpha_list = []
        ep_surv_mu_list = []
        ep_surv_sigma_list = []
        ep_treat_mu_list = []
        ep_treat_sigma_list = []
        ep_surveil_list = []
        ep_treat_list = []
        ep_resist_list = []
        ep_true_resist_list = []
        ep_belief_err_list = []

        critic_q_loss = critic_value_loss = actor_loss = alpha_loss = 0.
        alpha = float(np.exp(self.log_alpha.numpy()))
        surv_mu = surv_sigma = treat_mu = treat_sigma = 0.

        for ep in range(self.total_episodes):

            if ep == self.warm_up_episodes:
                self.warm_up = False

            tic = time.perf_counter()

            self.sim.randomly_seed_sim()

            belief_probs = self.belief_prior.copy() # reset to the prior over rho

            total_reward = 0.
            ep_surveil_actions = []
            ep_treat_actions = []
            ep_states = []
            ep_true_states = []
            ep_belief_errs = []
            for time_idx in range(len(self.times)-1):

                start_time = self.times[time_idx]
                end_time = self.times[time_idx+1]

                mode = 'warmup' if self.warm_up else 'training'
                belief_probs, action, step_reward = self.run_one_step(belief_probs, start_time, end_time, mode=mode)

                total_reward += step_reward
                ep_surveil_actions.append(float(action[0]))
                ep_treat_actions.append(float(action[1]))
                mean_state = np.dot(belief_probs, self.belief_vals) # posterior mean estimate of rho
                ep_states.append(float(mean_state))
                true_rho = self.true_rho()
                ep_true_states.append(float(true_rho))
                ep_belief_errs.append(abs(mean_state - true_rho))

            sim_time = time.perf_counter() - tic

            # Several gradient updates per episode (updates_per_step per env step collected);
            # a single update per episode leaves the critics far from converged.
            # Losses reported are from the last update.
            if not self.warm_up and self.buffer_count >= self.batch_size:
                for _ in range(self.updates_per_step * (len(self.times)-1)):
                    critic_q_loss, critic_value_loss, actor_loss, alpha_loss, alpha, surv_mu, surv_sigma, treat_mu, treat_sigma = self.update_models(tune_entropy=self.tune_entropy)

            update_time = time.perf_counter() - tic - sim_time
            avg_step_reward = total_reward / (len(self.times)-1)

            ep_reward_list.append(avg_step_reward)
            ep_actor_loss_list.append(float(actor_loss))
            ep_critic_q_loss_list.append(float(critic_q_loss))
            ep_critic_value_loss_list.append(float(critic_value_loss))
            ep_alpha_loss_list.append(float(alpha_loss))
            ep_alpha_list.append(float(alpha))
            ep_surv_mu_list.append(float(surv_mu))
            ep_surv_sigma_list.append(float(surv_sigma))
            ep_treat_mu_list.append(float(treat_mu))
            ep_treat_sigma_list.append(float(treat_sigma))
            ep_surveil_list.append(np.mean(ep_surveil_actions))
            ep_treat_list.append(np.mean(ep_treat_actions))
            ep_resist_list.append(np.mean(ep_states))
            ep_true_resist_list.append(np.mean(ep_true_states))
            ep_belief_err_list.append(np.mean(ep_belief_errs))

            avg_reward = np.mean(ep_reward_list[-40:]) # Mean of last 40 episodes
            print('Episode: ' + str(ep) + '; Avg Step Reward: ' + f'{avg_step_reward:.3f}' + "; Running Avg Reward: " + f'{avg_reward:.3f}' + "; Actor Loss:" + f'{actor_loss:.3f}' + "; Critic Q Loss:" + f'{critic_q_loss:.4f}' + "; Critic Loss:" + f'{critic_value_loss:.4f}' + "; Alpha:" + f'{alpha:.4f}' +
                  "; Surveil mean:" + f'{surv_mu:.2f}' + "; Surveil sigma:" + f'{surv_sigma:.2f}' + "; Treat mean:" + f'{treat_mu:.2f}' + "; Treat sigma:" + f'{treat_sigma:.2f}')
            print('Episode: ' + str(ep) + "; Average surveillance level: " + f'{np.mean(ep_surveil_actions):.2f}' + "; Average treatment level: " + f'{np.mean(ep_treat_actions):.2f}'
                  + "; Belief abs error: " + f'{np.mean(ep_belief_errs):.3f}' + f"; Time sim/update: {sim_time:.1f}s/{update_time:.1f}s")

        # Plot training progress
        self.plot_training(ep_reward_list,'Avg Step Reward',self.output_dir + '/' + 'rewards_by_episode.png')
        self.plot_training(ep_actor_loss_list,'Actor Loss',self.output_dir + '/' + 'actor_loss_by_episode.png')
        self.plot_training(ep_critic_q_loss_list,'Critic Q Loss',self.output_dir + '/' + 'critic_q_loss_by_episode.png')
        self.plot_training(ep_critic_value_loss_list,'Critic Value Loss',self.output_dir + '/' + 'critic_value_loss_by_episode.png')
        self.plot_training(ep_alpha_loss_list,'Alpha Loss',self.output_dir + '/' + 'alpha_loss_by_episode.png')
        self.plot_training(ep_alpha_list,'Alpha Temp',self.output_dir + '/' + 'alpha_by_episode.png')
        self.plot_training(ep_surv_mu_list,'Surv mean action',self.output_dir + '/' + 'surveil_mu_by_episode.png')
        self.plot_training(ep_surv_sigma_list,'Surv sigma policy',self.output_dir + '/' + 'surveil_sigma_by_episode.png')
        self.plot_training(ep_treat_mu_list,'Treat mean action',self.output_dir + '/' + 'treat_mu_by_episode.png')
        self.plot_training(ep_treat_sigma_list,'Treat sigma policy',self.output_dir + '/' + 'treat_sigma_by_episode.png')
        self.plot_training(ep_surveil_list,'Avg surveillance level',self.output_dir + '/' + 'surveil_by_episode.png')
        self.plot_training(ep_treat_list,'Avg treatment level',self.output_dir + '/' + 'treat_by_episode.png')
        self.plot_training(ep_resist_list,'Avg believed resist level',self.output_dir + '/' + 'resist_by_episode.png')
        self.plot_training(ep_belief_err_list,'Belief abs error',self.output_dir + '/' + 'belief_error_by_episode.png')

        # Output training results in csv (before eval so they aren't lost if eval fails)
        pd.DataFrame({
            "reward": ep_reward_list,
            "actor_loss": ep_actor_loss_list,
            "critic_q_loss": ep_critic_q_loss_list,
            "critic_value_loss": ep_critic_value_loss_list,
            "alpha_loss": ep_alpha_loss_list,
            "alpha": ep_alpha_list,
            "surveil_mean_action": ep_surv_mu_list,
            "surveil_sigma": ep_surv_sigma_list,
            "treat_mean_action": ep_treat_mu_list,
            "treat_sigma": ep_treat_sigma_list,
            "surveillance": ep_surveil_list,
            "treatment": ep_treat_list,
            "believed_resistance": ep_resist_list,
            "true_resistance": ep_true_resist_list,
            "belief_abs_error": ep_belief_err_list,
        }).to_csv(self.output_dir + "/training_metrics.csv", index_label='episode')

        # Save trained actor so the policy can be re-evaluated later without retraining
        self.actor_model.save_weights(self.output_dir + '/actor.weights.h5')

        # Plot trained model values
        self.plot_policy_by_stat(self.output_dir) #David's version of plot using beta dist
        self.plot_policy(self.output_dir + '/actor-policy.png', csv_file=self.output_dir + '/actor-policy.csv')

        return np.mean(ep_reward_list[-100:])

# Optuna Training

def objective(trial):

    learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-3, log=True)
    tau = trial.suggest_float("tau", 0.001, 0.02)
    batch_size = trial.suggest_categorical("batch_size", [64, 128, 256])

    trainer = SAC(
        learning_rate=learning_rate,
        tau=tau,
        batch_size=batch_size,
        seed=42,
        trial_number=trial.number
    )

    score = trainer.train()

    return score

def run_worker(n_trials):

    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend

    # Every process connects to the SAME Optuna study
    storage = JournalStorage(JournalFileBackend("optuna_journal.log"))
    study = optuna.create_study(study_name="SAC_surveil_optimization",storage=storage,direction="maximize",load_if_exists=True)

    # This process runs its assigned trials
    study.optimize(objective,n_trials=n_trials,n_jobs=1)

# Run Training

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--fit_cost", type=float, default=0.8)
    parser.add_argument("--fit_benefit", type=float, default=0.2)
    parser.add_argument("--surveil_cost", type=float, default=0.0, help="cost per unit surveillance action (relative to max step reward)")
    parser.add_argument("--gamma", type=float, default=0.8)
    parser.add_argument("--alpha", type=float, default=0.005, help="SAC temperature (initial value if --tune_entropy)")
    parser.add_argument("--tune_entropy", action="store_true")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--warm_up_episodes", type=int, default=50)
    parser.add_argument("--updates_per_step", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=200, help="episode length in time units = infectious generations (decision every 5)")
    parser.add_argument("--belief_drift_sd", type=float, default=0.05, help="sd (in rho units) of the per-step random walk of the rho belief filter; 0 = static rho")
    parser.add_argument("--surveil_scale", type=str, default="log", choices=["linear", "log"],
                        help="how the surveillance action u in [0,1] maps to the fraction of infected hosts sampled: "
                             "linear (fraction = u) or log (fraction = surveil_min^(1-u), finer control of small fractions)")
    parser.add_argument("--surveil_min", type=float, default=1e-4, help="smallest sampling fraction on the log scale (reached at u = 0)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rep", type=int, default=None, help="replicate number (seed becomes seed + rep)")
    parser.add_argument("--fixed_treat", type=float, default=None, help="optimal fixed treatment level to compare the learned policy against")
    parser.add_argument("--eval_sims", type=int, default=100)
    parser.add_argument("--results_dir", type=str, default=None, help="parent folder for this run's output folder (e.g. for a sweep)")
    args = parser.parse_args()

    seed = args.seed + (args.rep if args.rep is not None else 0)
    sac = SAC(fit_cost=args.fit_cost, fit_benefit=args.fit_benefit, relative_cost=args.surveil_cost,
              gamma=args.gamma, alpha=args.alpha, tune_entropy=args.tune_entropy,
              total_episodes=args.episodes, warm_up_episodes=args.warm_up_episodes,
              updates_per_step=args.updates_per_step, horizon=args.horizon, belief_drift_sd=args.belief_drift_sd,
              surveil_scale=args.surveil_scale, surveil_min=args.surveil_min,
              seed=seed, rep=args.rep, results_dir=args.results_dir)
    sac.train()

    # Compare learned policy with opt fixed policy (paired on the same seeded sims)
    if args.fixed_treat is not None:
        comp_df = sac.compare_policies(fixed_treat=args.fixed_treat, sims=args.eval_sims)
        sac.write_summary(comp_df, fixed_treat=args.fixed_treat, rep=args.rep, seed=seed)
    else:
        print('No --fixed_treat given; evaluating learned policy only')
        sac.eval_policy(sims=args.eval_sims, mode='testing', seed=12345)
