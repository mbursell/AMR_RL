#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model 1: soft actor-critic (SAC) for the fully observed XSR model. At each decision the agent observes the resistant fraction
and chooses a treatment level.

The policy is a tanh-squashed Gaussian (the actor outputs an unbounded mean and log standard deviation). The networks get several
gradient updates per episode, with the target network soft-updated after every update. The learned policy and a fixed treatment level
are evaluated on the same seeded simulations. Time is in infectious generations (XSRSim_scaled.py).

Example (one of the manuscript runs; RL/Model_1/HPC/run_mdp_sweep.sh runs all 120):
    python RL/Model_1/Final_OO_SAC_XSR_infinite.py --fit_cost 0.8 --fit_benefit 0.2 --gamma 0.8 --fixed_action 0.8 --alpha 0.005 \
        --rep 0 --episodes 500 --time_step 5 --final_time 200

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
import pandas as pd
from collections import deque
import matplotlib.pyplot as plt
import seaborn as sns
from XSRSim_scaled import XSR # rates rescaled so that 1 time unit = 1 infectious generation (see rate_scale)
from datetime import date
import time
import os
from dataclasses import dataclass
import multiprocessing as mp
import argparse

class SAC:

    def __init__(self,
                 learning_rate=0.0006,
                 gamma = 0.99, # per decision step
                 tau = 0.005,
                 batch_size = 256,
                 fit_cost = 0.2,
                 fit_benifit = 0.8,
                 alpha = 0.005,
                 seed=None,
                 trial_number=None,
                 total_episodes = 500,
                 warm_up_episodes = 50,
                 updates_per_step = 2,
                 tune_entropy = False,
                 time_step = 5,
                 final_time = 100,
                 replay_size = 10000,
                 rep = None,
                 output_dir = None,
                 results_dir = None):

        # Seed everything (sim uses np.random) so runs are reproducible
        self.seed = seed
        self.rep = rep
        if seed is not None:
            np.random.seed(seed)
            tf.random.set_seed(seed)

        # Hyperparameters to optimize
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.tau = tau # applied after every gradient update
        self.batch_size = batch_size

        self.alpha = alpha
        self.tune_entropy = tune_entropy
        self.num_states = 1
        self.num_actions = 1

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

        # Set up automatic entropy tuning
        self.target_entropy = -np.prod((self.num_actions,)).item() # heuristic for computing entropy constraint
        #self.log_alpha = tf.Variable(-2.3) # log(0.1)
        self.log_alpha = tf.Variable(np.log(self.alpha),dtype=tf.float32,trainable=True)

        # Training Parameters
        self.replay_size = replay_size
        self.buffer_states = np.zeros((self.replay_size, self.num_states), dtype=np.float32)
        self.buffer_actions = np.zeros((self.replay_size, self.num_actions), dtype=np.float32)
        self.buffer_rewards = np.zeros((self.replay_size, 1), dtype=np.float32)
        self.buffer_next_states = np.zeros((self.replay_size, self.num_states), dtype=np.float32)
        self.buffer_idx = 0 # next slot to write
        self.buffer_count = 0 # number of filled slots
        self.treat_cost = 0.5
        self.fit_cost = fit_cost
        self.fit_benifit = fit_benifit
        self.nu = [.33,.33]
        self.rate_scale = 1.0 / self.nu[0] # rescales all rates so 1 time unit = 1 infectious generation (effective nu = 1; R0 unchanged)
        self.treat_tau = 0.1
        self.omega = 0.1
        self.mu = 0.001
        self.params = {'treat_cost': self.treat_cost,
                       'fit_cost': self.fit_cost,
                       'fit_benifit': self.fit_benifit,
                       'nu': self.nu,
                       'rate_scale': self.rate_scale,
                       'tau': self.treat_tau,
                       'omega': self.omega,
                       'mu': self.mu} # 0.001 to get mut on average every 10 time steps
        self.sim = XSR(**self.params)
        self.rng = np.random.default_rng(seed)

        # Training Cont.
        self.time_step = time_step # time between treatment decisions
        self.final_time = final_time # episode length
        self.times = list(range(0,self.final_time+1,self.time_step))
        self.max_step_reward = 1.0 * self.time_step
        self.max_step_cost = 1.0 * self.time_step
        self.warm_up_episodes = warm_up_episodes # pre-training episodes with random actions
        self.warm_up = True
        self.total_episodes = total_episodes
        self.updates_per_step = updates_per_step # gradient updates per env step collected
        self.trial_number = trial_number
        self.ep_reward_list = []

        # Set up output: fc, fb, gamma and alpha in the name so different runs don't overwrite each other
        self.ql_params = {"gamma": self.gamma, "alpha": self.alpha, "tune_entropy": self.tune_entropy,
                          "learning_rate": self.learning_rate, "tau": self.tau, "batch_size": self.batch_size,
                          "total_episodes": self.total_episodes, "warm_up_episodes": self.warm_up_episodes,
                          "updates_per_step": self.updates_per_step, "time_step": self.time_step,
                          "final_time": self.final_time, "replay_size": self.replay_size,
                          "seed": self.seed, "rep": rep}
        if output_dir is None:
            output_dir = (date.today().isoformat() + '_OO_XSR_SAC_results_fc=' + str(self.fit_cost) + '_fb=' + str(self.fit_benifit)
                          + '_gamma=' + str(self.gamma) + '_alpha=' + str(self.alpha)
                          + '_dt=' + str(self.time_step) + '_T=' + str(self.final_time))
            if trial_number is not None:
                output_dir += '_trial=' + str(trial_number)
            if rep is not None:
                output_dir += '_rep=' + str(rep)
            if results_dir is not None:
                output_dir = os.path.join(results_dir, output_dir)
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        pd.DataFrame.from_dict({k: str(v) for k, v in self.params.items()}, orient='index', columns=['value']).to_csv(self.output_dir + '/XSR_params.csv', index_label='param')
        pd.DataFrame.from_dict({k: str(v) for k, v in self.ql_params.items()}, orient='index', columns=['value']).to_csv(self.output_dir + '/QL_params.csv', index_label='param')

    def get_actor(self):

        """
            Actor net takes states s as input
            Outputs are linear (unbounded): mu and log_sigma of the pre-squash Gaussian.
            Bounding to [0,1] is done in policy() by tanh squashing, NOT by a sigmoid here,
            because a sigmoid mu + clipped samples kills the actor gradient near 0 or 1.
        """

        # State as input
        state_input = keras.layers.Input(shape=(self.num_states,)) # or (num_states,) ??
        state_out = keras.layers.Dense(16, activation="relu")(state_input)
        state_out = keras.layers.Dense(32, activation="relu")(state_out)

        mu_hidden_layer = keras.layers.Dense(32, activation='relu')(state_out) # Additional layer
        mu_out = keras.layers.Dense(1, activation=None)(mu_hidden_layer)

        std_hidden_layer = keras.layers.Dense(32, activation='relu')(state_out) # Additional layer
        std_out = keras.layers.Dense(1, activation=None)(std_hidden_layer) # this is log_sigma

        # Create the Model, specifying all inputs and outputs
        model = tf.keras.Model(inputs=state_input, outputs=[mu_out, std_out])

        print("Actor model summary:")
        model.summary()

        return model

    def get_criticQ(self):

        """
            CriticQ net takes both state s and action a as a concatenated input.
            Output is predicted Q-value for this state-action pair.

            Note: Output activation function should be elu rather than relu if rewards can be positive or negative
        """

        # State as input
        state_input = keras.layers.Input(shape=(self.num_states,)) # or (num_states,) ??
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

            Note: Output activation function should be elu rather than relu if rewards can be positive or negative
        """

        model = keras.models.Sequential([
            keras.layers.Input(shape=(self.num_states,)),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(1, activation=None) # can switch to activation="relu" so predicted reward is always > 0
        ])

        print("CriticV model summary:")
        model.summary()

        return model

    def policy(self,state,return_mu_sigma=False,deterministic=False):

        """
            Sample actions from a tanh-squashed Normal dist and their log probs

            z ~ Normal(mu, sigma) is sampled with the reparameterization trick, then squashed
            to an action in [0,1] with a = (tanh(z) + 1) / 2. Unlike clipping, this is
            differentiable everywhere so the actor always gets a gradient from the critic.

            log_probs include the change-of-variables correction:
                log p(a) = log N(z; mu, sigma) - log(da/dz),  da/dz = (1 - tanh(z)^2) / 2
        """

        log_sigma_min, log_sigma_max = -5.0, 1.0

        state = tf.reshape(tf.convert_to_tensor(state, dtype=tf.float32), [-1, self.num_states])
        mu, log_sigma = self.actor_model(state)
        log_sigma = tf.clip_by_value(log_sigma, log_sigma_min, log_sigma_max)
        sigma = tf.math.exp(log_sigma)

        if deterministic:
            z = mu
            log_probs = tf.zeros_like(mu)
        else:
            z = mu + sigma * tf.random.normal(tf.shape(mu))
            pdf = tfp.distributions.Normal(mu, sigma)
            # Numerically stable log(1 - tanh(z)^2) = 2 * (log(2) - z - softplus(-2z))
            log_det = 2. * (np.log(2.) - z - tf.math.softplus(-2. * z)) - np.log(2.)
            log_probs = pdf.log_prob(z) - log_det
            log_probs = tf.math.reduce_sum(log_probs, axis=1, keepdims=True)

        actions = (tf.math.tanh(z) + 1.) / 2.

        if return_mu_sigma:

            # Report the mean action (in [0,1]) and sigma of the pre-squash Gaussian
            return actions, log_probs, tf.reduce_mean((tf.math.tanh(mu) + 1.) / 2.), tf.reduce_mean(sigma)

        else:

            return actions, log_probs

    @tf.function
    def act(self, state, deterministic=False):

        """ Compiled single-state policy for stepping through the env """

        actions, _log_probs = self.policy(state, deterministic=deterministic)
        return actions[0, 0]

    @tf.function
    def train_step(self, states, actions, rewards, next_states, tune_entropy):

        gamma = self.gamma # discount factor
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
            new_actions,log_probs,mu,sigma = self.policy(states,return_mu_sigma=True)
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
        return qf_loss, vf_loss, actor_loss, alpha_loss, alpha, mu, sigma

    def update_models(self,tune_entropy=False):

        """
            One gradient update of all networks (and the soft target update) on a sampled batch
        """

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

    def update_state(self):

        """
            Update state based on current state variables in sim
        """

        #X_now = np.sum(self.sim.X_now)
        S_now = np.sum(self.sim.S_now)
        R_now = np.sum(self.sim.R_now)
        I_now = S_now + R_now
        #N_now = X_now + S_now + R_now
        #S_frac = S_now / N_now # or / I_now???
        #R_frac = R_now / N_now # or / I_now???

        #return np.array([S_frac,R_frac])

        # trying with only R_frac as state
        if I_now > 0:
            R_frac = R_now / (R_now + S_now)
        else:
            R_frac = 0.
        return np.array([R_frac])

    def run_one_step(self, start_time, end_time, mode = 'training', fixed_action = None, store = True):

        """
            Play a single step using current policy

            Action is a 1D array of size n_pops

            Mode determines how actions are chosen:
                warmup: actions are chosen uniformly at random
                training: (default) actions are chosen according to current policy
                testing: actions are chosen deterministically (sigma = 0) according to learned policy
                fixed: actions are fixed at fixed_action

            store: add the transition to the replay buffer (False when evaluating)
        """

        state = self.update_state()
        if mode == 'warmup':
            action = self.rng.uniform()
        elif mode == 'training':
            action = self.act(tf.constant(state, tf.float32), deterministic=False).numpy()
        elif mode == 'testing':
            action = self.act(tf.constant(state, tf.float32), deterministic=True).numpy()
        elif mode == 'fixed':
            action = fixed_action

        # Reset states based on new treatment level
        total_X = np.sum(self.sim.X_now)
        total_S = np.sum(self.sim.S_now)
        total_R = np.sum(self.sim.R_now)
        self.sim.X_now = np.array([(1-action)*total_X, action*total_X]) # XU and XT
        self.sim.S_now = np.array([(1-action)*total_S, action*total_S]) # SU and ST
        self.sim.R_now = np.array([(1-action)*total_R, action*total_R])# RU and RT

        # Store previous rewards /costs
        prev_healthy_days = self.sim.healthy_days / np.sum(self.sim.N_now)
        #prev_cost = sim.treatment_days

        # Run simulation forward one step
        self.sim.run_step(action,start_time,end_time)
        #sim.run_determ_step(action,start_time,end_time,treat_rate=False)

        """
            Healthy days is currently an absolute value rather than a fraction in XSRSim
        """

        # Compute rewards and costs
        step_reward = (((self.sim.healthy_days / np.sum(self.sim.N_now)) - prev_healthy_days) / self.max_step_reward)
        step_cost =  0. # sim.treatment_days - prev_cost / max_step_costs
        net_reward = step_reward - step_cost # omega scales costs relative to rewards

        next_state = self.update_state()

        #print('Step: ' + str(step) + '; State: ' + str(state) + '; Action: ' + str(sample_action) + '; Reward: ' + f'{net_reward:.2f}')

        if store:
            self.store_experience(state, action, net_reward, next_state)

        return state, action, net_reward

    def plot_policy(self, png_file):

        # Get states from which we will consider actions
        states = np.arange(0,1.01,0.01)
        actions, _log_probs = self.policy(states,deterministic=True)
        actions = np.squeeze(actions)
        pd.DataFrame({'R_frac': states, 'action': actions}).to_csv(png_file.replace('.png', '.csv'), index=False)

        fig, ax = plt.subplots(1, 1, figsize=(5, 3.5))
        sns.lineplot(x=states, y=actions, linewidth=2.0)
        ax.set_xlabel('State')
        ax.set_ylabel('Action')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        fig.tight_layout()
        fig.savefig(png_file, dpi=200)
        plt.close(fig)

    def plot_training(self,values,label,fig_name):

        def moving_average(y,window=40):

            avg_y = []
            for idx in range(len(y) - window + 1):
                avg_y.append(np.mean(y[idx:idx+window]))
            for idx in range(window - 1):
                avg_y.insert(0, np.nan)

            return avg_y

        sns.set(style="darkgrid")
        fig, axs = plt.subplots(1, 1)
        sns.lineplot(x=list(range(len(values))), y=values, ax=axs)
        if len(values) >= 40:
            move_avg = moving_average(values)
            plt.plot(list(range(len(values))), move_avg, '--')
        axs.set_xlabel('Episode')
        axs.set_ylabel(label)
        fig.tight_layout()
        fig.set_size_inches(5, 3.5)
        fig.savefig(fig_name, dpi=200)
        plt.close(fig)

    def plot_q_values(self,png_file,csv_file=None):

        states = np.arange(0,1.01,0.1)
        actions = np.arange(0.,1.01,0.1)

        fig, ax = plt.subplots(1, 1, figsize=(5, 5))
        x_strings = [f'{s:.2f}' for s in states]
        y_strings = [f'{a:.2f}' for a in actions]

        # Evaluate all state-action pairs in one batch
        grid = np.array([(st, act) for st in states for act in actions], dtype=np.float32)
        q1_value = self.criticQ1_model([grid[:,:1], grid[:,1:]])
        q2_value = self.criticQ2_model([grid[:,:1], grid[:,1:]])
        q_values = tf.math.minimum(q1_value, q2_value).numpy().reshape(len(states), len(actions))
        rewards = pd.DataFrame(q_values, index=x_strings, columns=y_strings)
        rewards = rewards.T # need to transpose to get x/y on correct axes

        if csv_file:
            rewards.to_csv(csv_file) #,index=False)

        ax = sns.heatmap(rewards.astype(float),cbar_kws={'label': 'Q-values'})
        ax.invert_yaxis()
        ax.set_xlabel('State')
        ax.set_ylabel('Action')
        fig.tight_layout()
        fig.savefig(png_file, dpi=200)
        plt.close(fig)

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

    def eval_policy(self,sims=100,mode='fixed',fixed_action=None,seed=None):

        """
            Evaluate a policy over independent sims. If seed is given, sim ep uses np.random seed + ep,
            so different policies evaluated with the same seed start from identical initial conditions
            (common random numbers), which makes paired comparisons much less noisy.
            Returns per-sim results as a DataFrame.
        """

        if mode == 'fixed' and fixed_action is None:
            raise ValueError("eval_policy: mode='fixed' requires fixed_action")

        # To store reward from each sim/episode
        ep_reward_list = []
        sim_resistance_list = []
        ep_treat_list = []
        ep_disc_return_list = []

        # For tracking XSR dynamics
        X_history = []
        S_history = []
        R_history = []

        for ep in range(sims):

            if seed is not None:
                np.random.seed(seed + ep)

            #sim.randomly_seed_determ_sim() # randomly seed a new simulation
            self.sim.randomly_seed_sim()

            total_reward = 0.
            disc_return = 0.
            step_resist_list = []
            step_treat_list = []

            # for plotting dynamics
            ep_X = [np.sum(self.sim.X_now)]
            ep_S = [np.sum(self.sim.S_now)]
            ep_R = [np.sum(self.sim.R_now)]

            for time_idx in range(len(self.times)-1):

                start_time = self.times[time_idx]
                end_time = self.times[time_idx+1]
                state, action, step_reward = self.run_one_step(start_time, end_time, mode=mode, fixed_action=fixed_action, store=False)

                total_reward += step_reward
                disc_return += self.gamma**time_idx * step_reward
                step_R = float(state[0])
                step_resist_list.append(step_R)
                step_treat_list.append(float(action))

                ep_X.append(np.sum(self.sim.X_now))
                ep_S.append(np.sum(self.sim.S_now))
                ep_R.append(np.sum(self.sim.R_now))

            # Record total reward / cost
            avg_step_reward = total_reward / (len(self.times)-1)
            ep_reward_list.append(avg_step_reward)
            ep_disc_return_list.append(disc_return)
            avg_step_treat = np.mean(step_treat_list)

            avg_resist_level = np.mean(step_resist_list)
            sim_resistance_list.append(avg_resist_level)
            ep_treat_list.append(avg_step_treat)

            X_history.append(ep_X)
            S_history.append(ep_S)
            R_history.append(ep_R)

            print('Sim #', str(ep), 'Total Reward: ' + f'{total_reward:.2f}', 'Avg resistance level: ' + f'{avg_resist_level:.2f}')

        mean_reward = np.mean(ep_reward_list)
        mean_resistance = np.mean(sim_resistance_list)
        mean_treatment = np.mean(ep_treat_list)
        print('Mean Reward: ' + f'{mean_reward:.2f}' + '; Mean Resistance: ' + f'{mean_resistance:.2f}' + '; Treatment: ' + f'{mean_treatment:.2f}')

        df = pd.DataFrame({"Avg_reward": np.asarray(mean_reward).flatten(),
                           "Avg_resistance": np.asarray(mean_resistance).flatten(),
                           "Avg_treatment": np.asarray(mean_treatment).flatten()})
        df.to_csv(self.output_dir + "/" + mode + "_results.csv", index=False)

        # Per-sim results (for plotting distributions / paired comparisons)
        per_sim_df = pd.DataFrame({"sim": range(sims), "reward": ep_reward_list, "discounted_return": ep_disc_return_list,
                                   "resistance": sim_resistance_list, "treatment": ep_treat_list})
        per_sim_df.to_csv(self.output_dir + "/" + mode + "_per_sim_results.csv", index=False)

        # Population dynamics: save trajectories (long format) and plot
        X_history = np.array(X_history, dtype=float)
        S_history = np.array(S_history, dtype=float)
        R_history = np.array(R_history, dtype=float)
        traj_df = pd.DataFrame({'sim': np.repeat(np.arange(sims), len(self.times)),
                                'time': np.tile(self.times, sims),
                                'X': X_history.ravel(), 'S': S_history.ravel(), 'R': R_history.ravel()})
        traj_df.to_csv(self.output_dir + "/" + mode + "_population_trajectories.csv", index=False)
        if mode == 'fixed':
            title = f'Fixed policy (treat = {fixed_action})'
        elif mode == 'testing':
            title = 'Learned (dynamic) policy'
        else:
            title = 'Population Dynamics Across RL Episodes'
        self.plot_dynamics(X_history, S_history, R_history, self.output_dir + '/' + str(mode) + '_avg_population_dynamics.png', bars="std", title=title)

        return per_sim_df

    def compare_policies(self,fixed_action,sims=100,seed=12345):

        """
            Paired comparison of the learned (deterministic) policy vs a fixed policy on the
            same set of seeded sims. Writes policy_comparison.csv with means and 95% CIs,
            including the CI on the paired difference (dynamic - fixed), and a one-row summary.csv.
        """

        dyn_df = self.eval_policy(sims=sims,mode='testing',seed=seed)
        fix_df = self.eval_policy(sims=sims,mode='fixed',fixed_action=fixed_action,seed=seed)

        def mean_ci(x):
            x = np.asarray(x)
            half = 1.96 * np.std(x, ddof=1) / np.sqrt(len(x))
            return np.mean(x), np.mean(x) - half, np.mean(x) + half

        rows = []
        for name, df in [('dynamic', dyn_df), ('fixed', fix_df)]:
            m, lo, hi = mean_ci(df.reward)
            rows.append({'policy': name, 'fixed_action': fixed_action if name == 'fixed' else np.nan,
                         'mean_reward': m, 'ci_low': lo, 'ci_high': hi,
                         'mean_treatment': df.treatment.mean(), 'mean_resistance': df.resistance.mean()})
        diff, diff_lo, diff_hi = mean_ci(dyn_df.reward.values - fix_df.reward.values)
        rows.append({'policy': 'dynamic_minus_fixed', 'fixed_action': fixed_action,
                     'mean_reward': diff, 'ci_low': diff_lo, 'ci_high': diff_hi,
                     'mean_treatment': np.nan, 'mean_resistance': np.nan})
        comp_df = pd.DataFrame(rows)
        comp_df.to_csv(self.output_dir + "/policy_comparison.csv", index=False)
        print(comp_df.to_string(index=False))

        # One row per run (combine across runs with combine_gamma_sweep.py)
        comp = comp_df.set_index('policy')
        summary = pd.DataFrame([{
            'fit_cost': self.fit_cost, 'fit_benefit': self.fit_benifit,
            'gamma': self.gamma, 'alpha': self.alpha, 'rep': self.rep, 'seed': self.seed,
            'time_step': self.time_step, 'final_time': self.final_time,
            'episodes': self.total_episodes, 'eval_sims': sims,
            'dynamic_reward': comp.loc['dynamic','mean_reward'],
            'dynamic_reward_ci_low': comp.loc['dynamic','ci_low'], 'dynamic_reward_ci_high': comp.loc['dynamic','ci_high'],
            'dynamic_treatment': dyn_df.treatment.mean(), 'dynamic_resistance': dyn_df.resistance.mean(),
            'dynamic_discounted_return': dyn_df.discounted_return.mean(),
            'fixed_action': fixed_action,
            'fixed_reward': comp.loc['fixed','mean_reward'],
            'fixed_reward_ci_low': comp.loc['fixed','ci_low'], 'fixed_reward_ci_high': comp.loc['fixed','ci_high'],
            'fixed_treatment': fix_df.treatment.mean(), 'fixed_resistance': fix_df.resistance.mean(),
            'fixed_discounted_return': fix_df.discounted_return.mean(),
            'diff_reward': diff, 'diff_ci_low': diff_lo, 'diff_ci_high': diff_hi,
            'final_train_reward_last50': np.mean(self.ep_reward_list[-50:]) if self.ep_reward_list else np.nan,
        }])
        summary.to_csv(self.output_dir + '/summary.csv', index=False)

        return comp_df

    def train(self):

        # To store reward history of each episode
        ep_reward_list = []
        ep_critic_q_loss_list = []
        ep_critic_value_loss_list = []
        ep_actor_loss_list = []
        ep_alpha_loss_list = []
        ep_alpha_list = []
        ep_mu_list = []
        ep_sigma_list = []
        ep_treat_list = []
        ep_resist_list = []

        # For tracking states and actions through time
        #step_time_list = []
        #step_action_list = []

        # Run training

        for ep in range(self.total_episodes):

            if ep == self.warm_up_episodes:
                self.warm_up = False

            tic = time.perf_counter()

            #sim.randomly_seed_determ_sim() # randomly seed a new simulation
            self.sim.randomly_seed_sim()

            critic_q_loss = 0
            critic_value_loss = 0
            actor_loss = 0
            alpha_loss = 0
            alpha = 0
            mu = 0
            sigma = 0

            total_reward = 0.
            ep_actions = []
            ep_states = []

            for time_idx in range(len(self.times)-1):
                start_time = self.times[time_idx]
                end_time = self.times[time_idx+1]
                if self.warm_up:
                    state, action, step_reward = self.run_one_step(start_time, end_time, mode='warmup')
                else:
                    state, action, step_reward = self.run_one_step(start_time, end_time, mode='training')
                #total_samples += step_action

                total_reward += step_reward
                ep_actions.append(float(action))
                ep_states.append(float(state[0]))

                # For tracking states and actions through time
                #step_time_list.append(start_time)
                #step_action_list.append(float(action))

            toc = time.perf_counter()
            elapsed = toc - tic
            print(f"Time per eval: {elapsed:0.4f} seconds")

            # Several gradient updates per episode (one per env step x updates_per_step); a single
            # update per episode leaves the critics far from converged. Losses reported are from the last update.
            if not self.warm_up:
                for _ in range(self.updates_per_step * (len(self.times)-1)):
                    # (soft target update happens inside the compiled train_step)
                    critic_q_loss, critic_value_loss, actor_loss, alpha_loss, alpha, mu, sigma = self.update_models(tune_entropy=self.tune_entropy)

            avg_step_reward = total_reward / (len(self.times)-1)

            ep_reward_list.append(avg_step_reward)
            ep_actor_loss_list.append(float(actor_loss))
            ep_critic_q_loss_list.append(float(critic_q_loss))
            ep_critic_value_loss_list.append(float(critic_value_loss))
            ep_alpha_loss_list.append(float(alpha_loss))
            ep_alpha_list.append(float(alpha))
            ep_mu_list.append(float(mu))
            ep_sigma_list.append(float(sigma))
            ep_treat_list.append(np.mean(ep_actions))
            ep_resist_list.append(np.mean(ep_states))

            avg_reward = np.mean(ep_reward_list[-40:]) # Mean of last 40 episodes
            print('Episode: ' + str(ep) + '; Avg Step Reward: ' + f'{avg_step_reward:.2f}' + "; Running Avg Reward: " + f'{avg_reward:.2f}' + "; Actor Loss:" + f'{actor_loss:.3f}' + "; Critic Q Loss:" + f'{critic_q_loss:.3f}' + "; Critic Loss:" + f'{critic_value_loss:.2f}' + "; Alpha:" + f'{alpha:.2f}' + "; Mu:" + f'{mu:.2f}' + "; Sigma:" + f'{sigma:.2f}')
            avg_control_level = np.mean(ep_actions)
            print('Episode: ' + str(ep) + "; Average treatment level: " + f'{avg_control_level:.2f}', flush=True)

        self.ep_reward_list = ep_reward_list

        # Plot training progress
        self.plot_training(ep_reward_list,'Avg Step Reward',self.output_dir + '/' + 'rewards_by_episode.png')
        self.plot_training(ep_actor_loss_list,'Actor Loss',self.output_dir + '/' + 'actor_loss_by_episode.png')
        self.plot_training(ep_critic_q_loss_list,'Critic Q Loss',self.output_dir + '/' + 'critic_q_loss_by_episode.png')
        self.plot_training(ep_critic_value_loss_list,'Critic Value Loss',self.output_dir + '/' + 'critic_value_loss_by_episode.png')
        self.plot_training(ep_alpha_loss_list,'Alpha Loss',self.output_dir + '/' + 'alpha_loss_by_episode.png')
        self.plot_training(ep_alpha_list,'Alpha Temp',self.output_dir + '/' + 'alpha_by_episode.png')
        self.plot_training(ep_mu_list,'Mu policy',self.output_dir + '/' + 'mu_by_episode.png')
        self.plot_training(ep_sigma_list,'Sigma policy',self.output_dir + '/' + 'sigma_by_episode.png')
        self.plot_training(ep_treat_list,'Avg treatment level',self.output_dir + '/' + 'treat_by_episode.png')
        self.plot_training(ep_resist_list,'Avg resist level',self.output_dir + '/' + 'resist_by_episode.png')

        # Plot trained model values
        self.plot_policy(self.output_dir + '/' + 'actor-policy.png')
        self.plot_q_values(self.output_dir + '/' + 'critic-q-values.png',csv_file=self.output_dir + '/' + 'learned-q-values.csv')

        # Output training results in csv
        data = {
            "reward": ep_reward_list,
            "critic_q_loss": ep_critic_q_loss_list,
            "critic_value_loss": ep_critic_value_loss_list,
            "actor_loss": ep_actor_loss_list,
            "alpha_loss": ep_alpha_loss_list,
            "alpha": ep_alpha_list,
            "mu": ep_mu_list,
            "sigma": ep_sigma_list,
            "treat": ep_treat_list,
            "resist": ep_resist_list}
        df = pd.DataFrame(data)
        df.to_csv(self.output_dir + "/" + "training_metrics.csv", index=True)

        # Save trained actor so the policy can be re-evaluated later without retraining
        self.actor_model.save_weights(self.output_dir + '/actor.weights.h5')

        # Evaluation is separate (see compare_policies / eval_policy) so Optuna trials don't pay for it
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

    # Imported here so optuna is only needed when tuning hyperparameters
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend

    # Every process connects to the SAME Optuna study
    storage = JournalStorage(JournalFileBackend("optuna_treat_journal.log"))
    study = optuna.create_study(study_name="SAC_treat_optimization",storage=storage,direction="maximize",load_if_exists=True)

    # This process runs its assigned trials
    study.optimize(objective,n_trials=n_trials,n_jobs=1)

# if __name__ == "__main__":

#     # Number of independent Python processes
#     n_processes = 4

#     # Number of trials performed by each process
#     trials_per_process = 10

#     # Start multiprocessing
#     processes = []

#     for _ in range(n_processes):

#         process = mp.Process(target=run_worker,args=(trials_per_process,))
#         process.start()
#         processes.append(process)

#     # Wait for all processes to finish
#     for process in processes:
#         process.join()

#     # Load the final study
#     storage = JournalStorage(JournalFileBackend("optuna_treat_journal.log"))
#     study = optuna.load_study(study_name="SAC_treat_optimization",storage=storage)

#     print("\nOptimization complete!")
#     print("Number of trials:", len(study.trials))
#     print("Best score:", study.best_value)
#     print("Best parameters:")
#     print(study.best_params)

# Run Training

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--fit_cost", type=float, default=0.2)
    parser.add_argument("--fit_benefit", type=float, default=0.8)
    parser.add_argument("--gamma", type=float, default=0.99, help="discount per decision step")
    parser.add_argument("--alpha", type=float, default=0.005)
    parser.add_argument("--fixed_action", type=float, help="optimal fixed treatment level to compare the learned policy against")
    parser.add_argument("--episodes", type=int, default=500, help="total training episodes (incl. warm-up)")
    parser.add_argument("--warm_up_episodes", type=int, default=50)
    parser.add_argument("--updates_per_step", type=int, default=2)
    parser.add_argument("--time_step", type=int, default=5, help="time (infectious generations) between treatment decisions")
    parser.add_argument("--final_time", type=int, default=100, help="episode length in infectious generations")
    parser.add_argument("--eval_sims", type=int, default=100, help="sims used to evaluate each policy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rep", type=int, default=None, help="replicate number (seed becomes seed + rep)")
    parser.add_argument("--results_dir", type=str, default=None, help="parent folder for this run's output folder (e.g. for a sweep)")
    args = parser.parse_args()

    seed = args.seed + (args.rep if args.rep is not None else 0)
    sac = SAC(fit_cost=args.fit_cost, fit_benifit=args.fit_benefit, gamma=args.gamma,
              alpha=args.alpha, total_episodes=args.episodes, warm_up_episodes=args.warm_up_episodes,
              updates_per_step=args.updates_per_step, time_step=args.time_step, final_time=args.final_time,
              seed=seed, rep=args.rep, results_dir=args.results_dir)
    sac.train()

    # Compare learned policy with opt fixed policy on the same seeded sims
    if args.fixed_action is not None:
        sac.compare_policies(fixed_action=args.fixed_action, sims=args.eval_sims)
    else:
        print('No --fixed_action given; evaluating learned policy only')
        sac.eval_policy(sims=args.eval_sims, mode='testing', seed=12345)
