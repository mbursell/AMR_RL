"""
Stochastic event-driven simulation of XSR epi-evo model for exploring
the evo dynamics of resistance spread under treatment.

rate_scale: all per-time rates (beta_*, nu, mu, omega) are multiplied by rate_scale, which rescales the time unit
without changing R0 = beta / nu. With rate_scale = 1 / nu the mean infectious period 1 / nu_effective is 1,
i.e. one time unit = one infectious generation. tau is a treated proportion, not a rate, so it is not scaled.
Inputs (nu, treat_cost, fit_cost, fit_benifit, mu, omega) are still given in the original time units.

TODO:
    -Implement de novo mutations from sensitive <--> resistant genotype

"""
import numpy as np
import random
import math
from dataclasses import dataclass
import operator
import json
from SimPlot import plot_ensemble_traj, plot_traj

import matplotlib.pyplot as plt
import seaborn as sns

import scipy.integrate as spi
import pandas as pd

# terminate_condition = len(self.sample) < 50
global debug
debug = False
 
@dataclass
class Infection:
    index: int
    birth_time: float
    parent: int
    death_time: float = math.inf
    sampled: bool = False
    state: int = 0
    #symptomatic: bool = False
    string: str = None
    ancestral: bool = False

class XSR():
    
    
    def __init__(self,**kwargs):
        
        self.pops = kwargs.get('pops', 2) # for untreated / treated
        
        # Time at which to end sim
        self.final_time = kwargs.get('final_time', 10.0)
        
        self.init_X = kwargs.get('init_X', [499,500]) # untreated / treated healthy hosts
        
        self.init_S = kwargs.get('init_S', [1,0]) # untreated / treated hosts infected with susceptible strain
        
        self.init_R = kwargs.get('init_R', [0,0]) # untreated / treated hosts infected with resistant strain
        
        # Sampling fraction at death/removal
        sampling_fraction = kwargs.get('sampling_fraction', [1.,1.])
        self.sampling_fraction = np.array(sampling_fraction)
            
        # Transmission rate(s) between pops
        """
            Note: it may be easier to parameritize fitness/transmission model in terms
            of the fitness benifits and costs to resistance:
                beta_RU = beta_SU - fit_cost
                beta_RT = beta_ST + fit_benifit
        """
        treat_cost = kwargs.get('treat_cost', 0.5) # fitness cost of treatment to sensitive strain
        fit_cost = kwargs.get('fit_cost', 0.2) # fitness cost of resistance
        fit_benifit = kwargs.get('fit_benifit', 0.5) # fitness benifit of resistance
        self.beta_SU = 1.0 # transmission rate from untreated hosts infected with with susceptible strain
        self.beta_ST = self.beta_SU - treat_cost # transmission rate from treated hosts infected with with susceptible strain (zero if treatment is fully effective)
        self.beta_RU = self.beta_SU - fit_cost # (0.8) transmission rate from untreated hosts infected with with resistant strain (beta_RU < beta_SU if there is a fitness cost to resistance)
        self.beta_RT = self.beta_ST + fit_benifit # (0.5) transmission rate from treated hosts infected with with resistant strain (beta_RT - beta_ST defines fitness benifit or resistance)
        beta_S = kwargs.get('beta_S', [[self.beta_SU,self.beta_SU],[self.beta_ST,self.beta_ST]])
        self.beta_S = np.array(beta_S)
        beta_R = kwargs.get('beta_R', [[self.beta_RU,self.beta_RU],[self.beta_RT,self.beta_RT]])
        self.beta_R = np.array(beta_R)
        
        # Mutation rate for resistance
        mu = kwargs.get('mu', 0.) # rate for resistance mutations
        self.mu = np.array(mu)
            
        # Removal/recovery rate
        nu = kwargs.get('nu', [.5,.5]) # removal rate for untreated / treated hosts
        self.nu = np.array(nu)
        
        # Treatment rate
        tau = kwargs.get('tau', 0.2) # treatment rate
        self.tau = np.array(tau)
        
        # Treatment decay/waining rate
        omega = kwargs.get('omega', 0.1) # rate at which treated hosts revert back to untreated
        self.omega = np.array(omega)
        
        # Rescale the time unit: multiply every per-time rate by rate_scale (R0 = beta / nu is unchanged)
        self.rate_scale = kwargs.get('rate_scale', 1.0)
        self.beta_SU = self.beta_SU * self.rate_scale
        self.beta_ST = self.beta_ST * self.rate_scale
        self.beta_RU = self.beta_RU * self.rate_scale
        self.beta_RT = self.beta_RT * self.rate_scale
        self.beta_S = self.beta_S * self.rate_scale
        self.beta_R = self.beta_R * self.rate_scale
        self.mu = self.mu * self.rate_scale
        self.nu = self.nu * self.rate_scale
        self.omega = self.omega * self.rate_scale
        
        # Tree file
        self.tree_file = kwargs.get('tree_file',"test.tre")
        
        # Newick tree file
        self.newick_tree_file = kwargs.get('newick_tree_file',"test.nwk") 
        
        # Json traj file
        self.traj_file = kwargs.get('traj_file',"test.json")
        
        self.time_intervals = []
        
    def compute_R0(self,treat_rate=True):
        
        """
            Compute R0 for each strain assuming U/T at equilibrium 
        """
        
        if treat_rate:
            
            eta_U = self.omega / (self.omega + self.tau) # proportion of pop untreated at equilibrium
            eta_T = 1 - eta_U # proportion of pop treated at equilibrium
            
            "Compute R0 for sensitive (S) strain"
            denom = (self.nu[0] + self.tau) * (self.nu[0] + self.omega)
            a = (self.beta_SU * eta_U) / (self.nu[0] + self.tau) + (self.beta_ST * eta_U * self.tau) / denom
            b = (self.beta_ST * eta_U) / (self.nu[0] + self.omega) + (self.beta_SU * eta_U * self.omega) / denom
            c = (self.beta_SU * eta_T) / (self.nu[0] + self.tau) + (self.beta_ST * eta_T * self.tau) / denom
            d = (self.beta_ST * eta_T) / (self.nu[0] + self.omega) + (self.beta_SU * eta_T * self.omega) / denom
            
            K = np.array([[a,b],[c,d]]) # the next-gen matrix
            detK = np.linalg.det(K)
            traceK = np.trace(K)
            
            #R0 = (traceK + np.sqrt(traceK**2 - 4*detK)) / 2 # algebriac solution
            #davids_R0_approx = a + d # R0 is tr(K) = a + d, if det(K) = 0
            sensitive_R0 = np.max(np.linalg.eigvals(K)) # same as algebriac solution
            
            "Compute R0 for resistant (R) strain"
            denom = (self.nu[1] + self.tau) * (self.nu[1] + self.omega)
            a = (self.beta_RU * eta_U) / (self.nu[1] + self.tau) + (self.beta_RT * eta_U * self.tau) / denom
            b = (self.beta_RT * eta_U) / (self.nu[1] + self.omega) + (self.beta_RU * eta_U * self.omega) / denom
            c = (self.beta_RU * eta_T) / (self.nu[1] + self.tau) + (self.beta_RT * eta_T * self.tau) / denom
            d = (self.beta_RT * eta_T) / (self.nu[1] + self.omega) + (self.beta_RU * eta_T * self.omega) / denom
            
            K = np.array([[a,b],[c,d]]) # the next-gen matrix
            resistant_R0 = np.max(np.linalg.eigvals(K)) # same as algebriac solution
        
        else:
            
            """
                Other way of computing R0 under simplified model
            """
            
            eta_U = 1 - self.tau
            eta_T = self.tau
            
            a = self.beta_SU * eta_U / self.nu[0]
            b = self.beta_ST * eta_U / self.nu[0]
            c = self.beta_SU * eta_T / self.nu[0]
            d = self.beta_ST * eta_T / self.nu[0]
            
            K = np.array([[a,b],[c,d]]) # the next-gen matrix
            #detK = np.linalg.det(K) # basically zero
            #traceK = np.trace(K)
            #R0 = (traceK + np.sqrt(traceK**2 - 4*detK)) / 2 # algebriac solution
            #davids_R0_approx = a + d # R0 is tr(K) = a + d, if det(K) = 0
            sensitive_R0 = np.max(np.linalg.eigvals(K)) # same as algebriac solution
             
            a = self.beta_RU * eta_U / self.nu[1]
            b = self.beta_RT * eta_U / self.nu[1]
            c = self.beta_RU * eta_T / self.nu[1]
            d = self.beta_RT * eta_T / self.nu[1]
            
            K = np.array([[a,b],[c,d]]) # the next-gen matrix
            resistant_R0 = np.max(np.linalg.eigvals(K)) # same as algebriac solution
            
            # sensitive_R0 = (self.beta_SU * eta_U + self.beta_ST * eta_U + self.beta_SU * eta_T + self.beta_ST * eta_T) / self.nu[0]
            # resistant_R0 = (self.beta_RU * eta_U + self.beta_RT * eta_U + self.beta_RU * eta_T + self.beta_RT * eta_T) / self.nu[1]
            
        return [sensitive_R0,resistant_R0]
        

    def seed_sim(self):
        
        """
            Seed new simulation with init state variables and infection lists
            that will persist between sim steps
        """
        
        # Set init state variables
        self.X_now = np.array(self.init_X)
        self.S_now = np.array(self.init_S)
        self.R_now = np.array(self.init_R)
        self.N_now = self.X_now + self.S_now + self.R_now # total host pop sizes
        
        # Initialize lists for all infections and alive (current) infections
        self.S_alive = [] # list holding S infections currently alive
        self.infections = [] # list holding all infections
        self.next_index = 0
        time = 0.0
        parent = -1
        for p in range(self.pops):
            local_infections = [] # for treated / untreated subpops
            for i in range(self.init_S[p]):
                seed = Infection(self.next_index,time,parent) # should these have a unique ID?
                seed.state = p
                seed.ancestral = False
                self.next_index += 1
                self.infections.append(seed)
                local_infections.append(seed)
            self.S_alive.append(local_infections)
            
        # Initialize lists for all infections and alive (current) infections
        self.R_alive = [] # list holding R infections currently alive
        for p in range(self.pops):
            local_infections = []
            for i in range(self.init_R[p]):
                seed = Infection(self.next_index,time,parent) # should these have a unique ID?
                seed.state = p
                seed.ancestral = False
                self.next_index += 1
                self.infections.append(seed)
                local_infections.append(seed)
            self.R_alive.append(local_infections)
            
        # initialize time tracker and index counter
        self.event_times = [0] # list of sim event times; previously named 't'
        self.event_idx = 0 # event sim index; previously named 'i'
    
        # Event trackers
        self.X_traj = []
        self.S_traj = []
        self.R_traj = []
        for p in range(self.pops):
            self.X_traj.append([])
            self.X_traj[p].append(int(self.X_now[p]))
            self.S_traj.append([])
            self.S_traj[p].append(int(self.S_now[p]))
            self.R_traj.append([])
            self.R_traj[p].append(int(self.R_now[p]))
            
        self.samples = []
        
        # Reset costs and rewards
        self.treatment_days = 0.0
        self.healthy_days = 0
        self.resistant_days = 0
        
    def randomly_seed_sim(self):
        
        """
            Seed new simulation with init state variables and infection lists
            that will persist between sim steps
        """
        
        # Set init X and I randomly
        total_N = 1000.0
        min_init_X = 0.3 * total_N
        max_init_X = 0.5 * total_N
        X_now = np.random.uniform(low=min_init_X, high=max_init_X)
        I_now = total_N - X_now
        
        # Set init resistance fraction
        frac_resistant = np.random.uniform()
        
        # Init all treated states as zero as these will be set by action in each interval
        self.X_now = np.array([X_now,0]) # self.X_now
        self.X_now = np.round(self.X_now)
        self.S_now = np.array([(1-frac_resistant) * I_now, 0])
        self.S_now = np.round(self.S_now)
        self.R_now = np.array([frac_resistant * I_now, 0])
        self.R_now = np.round(self.R_now)
        self.N_now = self.X_now + self.S_now + self.R_now # total host pop sizes
        
        # Initialize lists for all infections and alive (current) infections
        # self.S_alive = [] # list holding S infections currently alive
        # self.infections = [] # list holding all infections
        # self.next_index = 0
        # time = 0.0
        # parent = -1
        # for p in range(self.pops):
        #     local_infections = [] # for treated / untreated subpops
        #     for i in range(self.init_S[p]):
        #         seed = Infection(self.next_index,time,parent) # should these have a unique ID?
        #         seed.state = p
        #         seed.ancestral = False
        #         self.next_index += 1
        #         self.infections.append(seed)
        #         local_infections.append(seed)
        #     self.S_alive.append(local_infections)
            
        # Initialize lists for all infections and alive (current) infections
        # self.R_alive = [] # list holding R infections currently alive
        # for p in range(self.pops):
        #     local_infections = []
        #     for i in range(self.init_R[p]):
        #         seed = Infection(self.next_index,time,parent) # should these have a unique ID?
        #         seed.state = p
        #         seed.ancestral = False
        #         self.next_index += 1
        #         self.infections.append(seed)
        #         local_infections.append(seed)
        #     self.R_alive.append(local_infections)
            
        # initialize time tracker and index counter
        self.event_times = [0] # list of sim event times; previously named 't'
        self.event_idx = 0 # event sim index; previously named 'i'
    
        # Event trackers
        self.X_traj = []
        self.S_traj = []
        self.R_traj = []
        for p in range(self.pops):
            self.X_traj.append([])
            self.X_traj[p].append(int(self.X_now[p]))
            self.S_traj.append([])
            self.S_traj[p].append(int(self.S_now[p]))
            self.R_traj.append([])
            self.R_traj[p].append(int(self.R_now[p]))
            
        self.samples = []
        
        # Reset costs and rewards
        self.treatment_days = 0.0
        self.healthy_days = 0
        self.resistant_days = 0
        
    def seed_determ_sim(self):
        
        """
            Seed new deterministic simulation with init state variables
            that will persist between sim steps
        """
        
        # Set init state variables
        self.X_now = np.array(self.init_X)
        self.S_now = np.array(self.init_S)
        self.R_now = np.array(self.init_R)
        self.N_now = self.X_now + self.S_now + self.R_now # total host pop sizes
    
        # Event trackers
        self.X_traj = []
        self.S_traj = []
        self.R_traj = []
        for p in range(self.pops):
            self.X_traj.append([])
            self.X_traj[p].append(int(self.X_now[p]))
            self.S_traj.append([])
            self.S_traj[p].append(int(self.S_now[p]))
            self.R_traj.append([])
            self.R_traj[p].append(int(self.R_now[p]))
            
        self.samples = []
        
        # Reset costs and rewards
        self.treatment_days = 0.0
        self.healthy_days = 0
        self.resistant_days = 0
        
    def randomly_seed_determ_sim(self):
        
        """
            Seed new deterministic simulation with init state variables
            that will persist between sim steps
        """
        
        # Set init state variables from init params
        #self.X_now = np.array(self.init_X)
        #I_now = np.sum(self.init_S) + np.sum(self.init_R)
        
        # Set init X and I randomly
        total_N = 1000.0
        min_init_X = 0.3 * total_N
        max_init_X = 0.5 * total_N
        X_now = np.random.uniform(low=min_init_X, high=max_init_X)
        I_now = total_N - X_now
        
        # Set init resistance fraction
        frac_resistant = np.random.uniform()
        
        # Init all treated states as zero as these will be set by action in each interval
        self.X_now = np.array([X_now,0]) # self.X_now
        self.S_now = np.array([(1-frac_resistant) * I_now, 0])
        self.R_now = np.array([frac_resistant * I_now, 0])
        self.N_now = self.X_now + self.S_now + self.R_now # total host pop sizes
    
        # Event trackers
        self.X_traj = []
        self.S_traj = []
        self.R_traj = []
        for p in range(self.pops):
            self.X_traj.append([])
            self.X_traj[p].append(int(self.X_now[p]))
            self.S_traj.append([])
            self.S_traj[p].append(int(self.S_now[p]))
            self.R_traj.append([])
            self.R_traj[p].append(int(self.R_now[p]))
            
        self.samples = []
        
        # Reset costs and rewards
        self.treatment_days = 0.0
        self.healthy_days = 0
        self.resistant_days = 0

    def run_step(self,action,start_time,end_time,recovery=True):
        
        """
            Run one step of the simulation from current time
            to end_time. Can also run whole sim if end_time = final_time
            
            If recovery == True, infected individuals in both S and R class
            recover back into susceptible X compartment
        """
        
        self.tau = action
        time = start_time
        complete = False
        
        total_X = np.round(np.sum(self.X_now)) # whole hosts: removes float drift from fractional splits (else tau = 0 or 1 can leave -1e-14 hosts and crash np.random.choice)
        num_treated = np.round(self.tau * total_X)
        #num_treated = np.random.binomial(total_X, self.tau)
        num_untreated = total_X - num_treated
        self.X_now = np.array([num_untreated,num_treated])
        
        total_S = np.round(np.sum(self.S_now)) # whole hosts: removes float drift from fractional splits (else tau = 0 or 1 can leave -1e-14 hosts and crash np.random.choice)
        num_treated = np.round(self.tau * total_S)
        #num_treated = np.random.binomial(total_X, self.tau)
        num_untreated = total_S - num_treated
        self.S_now = np.array([num_untreated,num_treated])
        
        total_R = np.round(np.sum(self.R_now)) # whole hosts: removes float drift from fractional splits (else tau = 0 or 1 can leave -1e-14 hosts and crash np.random.choice)
        num_treated = np.round(self.tau * total_R)
        #num_treated = np.random.binomial(total_X, self.tau)
        num_untreated = total_R - num_treated
        self.R_now = np.array([num_untreated,num_treated])

        while not self.event_times[self.event_idx] > end_time:
    
            # If no one is infected, exit while loop
            #if np.sum(self.S_now + self.R_now) == 0:
            #    break
        
            # Calculate time until each of the events occurs
            events = {}
    
            # Transmission rate from S infections  
            #betaXS = np.multiply(self.beta_S,np.outer(self.S_now,(self.X_now/self.N_now))) # so betaXS has elements beta_i,j * X_j * S_i
            betaXS = np.multiply(self.beta_S,np.outer(self.S_now,(self.X_now/np.sum(self.N_now)))) # corrected so incidence is dependent on entire pop size N (not just NU or NT)
            rate_trans_S = np.sum(betaXS) 
            if rate_trans_S > 0:
                events['transmission_S'] = np.random.exponential((1 / rate_trans_S))
            else:
                events['transmission_S'] = math.inf
            
            # Transmission rate from R infections  
            #betaXR = np.multiply(self.beta_R,np.outer(self.R_now,(self.X_now/self.N_now))) # so betaXS has elements beta_i,j * X_j * S_i
            betaXR = np.multiply(self.beta_R,np.outer(self.R_now,(self.X_now/np.sum(self.N_now)))) # corrected so incidence is dependent on entire pop size N (not just NU or NT)
            rate_trans_R = np.sum(betaXR)
            if rate_trans_R > 0:
                events['transmission_R'] = np.random.exponential((1 / rate_trans_R))
            else:
                events['transmission_R'] = math.inf
            
            # Recovery rate in S
            dS = self.nu * self.S_now
            rate_recov_S = np.sum(dS)
            if rate_recov_S > 0:
                events['recovery_S'] = np.random.exponential((1 / rate_recov_S))
            else:
                events['recovery_S'] = math.inf
            
            # Recovery rate in R
            dR = self.nu * self.R_now
            rate_recov_R = np.sum(dR)
            if rate_recov_R > 0:
                events['recovery_R'] = np.random.exponential((1 / rate_recov_R))
            else:
                events['recovery_R'] = math.inf
            
            # Treatment of X_U hosts
            #rate_treat_X = self.tau * self.X_now[0]
            #if rate_treat_X > 0:
            #    events['treatment_X'] = np.random.exponential((1 / rate_treat_X))
            #else:
            #    events['treatment_X'] = math.inf
            
            # Treatment of S_U hosts
            # rate_treat_S = self.tau * self.S_now[0]
            # if rate_treat_S > 0:
            #     events['treatment_S'] = np.random.exponential((1 / rate_treat_S))
            # else:
            #     events['treatment_S'] = math.inf
            
            # Treatment of R_U hosts
            # rate_treat_R = self.tau * self.R_now[0]
            # if rate_treat_R > 0:
            #     events['treatment_R'] = np.random.exponential((1 / rate_treat_R))
            # else:
            #     events['treatment_R'] = math.inf
            
            # Treatment decay in X_T hosts
            # rate_decay_X = self.omega * self.X_now[1]
            # if rate_decay_X > 0:
            #     events['decay_X'] = np.random.exponential((1 / rate_decay_X))
            # else:
            #     events['decay_X'] = math.inf
            
            # Treatment decay in S_T hosts
            # rate_decay_S = self.omega * self.S_now[1]
            # if rate_decay_S > 0:
            #     events['decay_S'] = np.random.exponential((1 / rate_decay_S))
            # else:
            #     events['decay_S'] = math.inf
            
            # Treatment decay in R_T hosts
            # rate_decay_R = self.omega * self.R_now[1]
            # if rate_decay_R > 0:
            #     events['decay_R'] = np.random.exponential((1 / rate_decay_R))
            # else:
            #     events['decay_R'] = math.inf
                
            # Mutation rate from S -> R
            dMut = self.mu * self.S_now
            rate_mut = np.sum(dMut)
            if rate_mut > 0:
                events['mutation'] = np.random.exponential((1 / rate_mut))
            else:
                events['mutation'] = math.inf

            """
                TODO: Should we allow for back mutations?
            """

            # Get the event that will occur first, and the time that will take
            next_event = min(events, key=lambda key: events[key])
            dt_step = events[next_event] # amount of time we're advancing to next event
    
            # Jump to that time
            #time = time + dt_step
            next_time = time + dt_step
            #time = self.event_times[self.event_idx] + events[next_event]
            
            if np.isinf(dt_step):
                print("Time to next event is infinite!!!")
                
            if next_time > end_time:
                remaining_time = end_time - time # the time remaining from the last time to the end_time
                self.healthy_days += np.sum(self.X_now) * remaining_time # this is the reward
                self.treatment_days += (self.X_now[1] + self.R_now[1] + self.S_now[1]) * remaining_time # this is the current cost
                self.resistant_days += np.sum(self.R_now) * remaining_time
                complete = True
                break

            else:
                self.healthy_days += np.sum(self.X_now) * dt_step # this is the reward
                self.treatment_days += (self.X_now[1] + self.R_now[1] + self.S_now[1]) * dt_step # this is the current cost
                self.resistant_days += np.sum(self.R_now) * dt_step
                time = next_time
            
            # self.healthy_days += np.sum(self.X_now) * dt_step # this is the reward
            # self.treatment_days += (self.X_now[1] + self.R_now[1] + self.S_now[1]) * dt_step # this is the current cost
            # self.resistant_days += np.sum(self.R_now) * dt_step
            
            if time > end_time:
                complete = True
                break
    
            if debug:
                print(f"# susceptible: {self.X_now}  # infected: {self.S_now})  # recovered: {self.R_now}")
                #print(f"Population Beta: {round(beta,3)}  Time to transmission (R_t): {round(events['transmission'],3)}  Time to recovery (R_r): {round(events['recovery'],3)}, Time to mutation: {round(events['mutation'], 3)}")
            
            if 'transmission_S' == next_event:
                if debug: print("transmission_S")
                
                #Choose infector pop based on transmission rates
                pop_probs = np.sum(betaXS,1) / rate_trans_S # sum is over the columns (i.e. the X)
                parent_pop = np.random.choice(self.pops, 1, p=pop_probs)[0]
                
                pop_probs = betaXS[parent_pop] / np.sum(betaXS[parent_pop])
                child_pop = np.random.choice(self.pops, 1, p=pop_probs)[0]
    
                "Just for debugging to make sure we're not drawing from an empty list"
                #if not sim.S_alive[parent_pop]:
                #   print("No individuals alive in parent pop")
    
                #parent = random.choice(self.S_alive[parent_pop])
                #child = self.next_index
                #self.next_index += 1
        
                # ancestry tracking stuff
                #seed = Infection(child,time,parent.index)
                #seed.state = child_pop # untreated / treated
                #seed.ancestral = False
                #self.S_alive[child_pop].append(seed)
                #self.infections.append(seed)
                
                # population level stuff
                self.X_now[child_pop] -= 1
                self.S_now[child_pop] += 1
                
            elif 'transmission_R' == next_event:
                if debug: print("transmission_R")
                
                #Choose infector pop based on transmission rates
                pop_probs = np.sum(betaXR,1) / rate_trans_R # sum is over the columns (i.e. the X)
                parent_pop = np.random.choice(self.pops, 1, p=pop_probs)[0]
                
                pop_probs = betaXR[parent_pop] / np.sum(betaXR[parent_pop])
                child_pop = np.random.choice(self.pops, 1, p=pop_probs)[0]
    
                "Just for debugging to make sure we're not drawing from an empty list"
                #if not sim.R_alive[parent_pop]:
                #   print("No individuals alive in parent pop")
    
                #parent = random.choice(self.R_alive[parent_pop])
                #child = self.next_index
                #self.next_index += 1
        
                # ancestry tracking stuff
                #seed = Infection(child,time,parent.index)
                #seed.state = child_pop # untreated / treated
                #seed.ancestral = False
                #self.R_alive[child_pop].append(seed)
                #self.infections.append(seed)
                
                # population level stuff
                self.X_now[child_pop] -= 1
                self.R_now[child_pop] += 1
            

            elif 'recovery_S' == next_event:
                if debug: print("recovery_S")
                
                # Choose recovery pop based on recovery rates
                pop_probs = dS / rate_recov_S
                recoveree_pop = np.random.choice(self.pops, 1, p=pop_probs)[0]
                
                "Just for debugging to make sure we're not drawing from an empty list"
                #if not self.S_alive[recoveree_pop]:
                #   print("No individuals alive in parent pop")
                
                #recoveree = random.choice(self.S_alive[recoveree_pop])
    
                # ancestry tracking stuff
                # self.S_alive[recoveree_pop].remove(recoveree)
                # a = random.random()
                # recoveree.death_time = time
                # if a < self.sampling_fraction[recoveree_pop]:
                #     recoveree.sampled = True
                #     self.samples.append(recoveree.index)
                # else:
                #     recoveree.sampled = False
                    
                # population level stuff
                self.S_now[recoveree_pop] -= 1
                if recovery:
                    self.X_now[recoveree_pop] += 1
                #recovered_now[recoveree_pop] += 1
        
            elif 'recovery_R' == next_event:
                if debug: print("recovery_R")
                
                # Choose recovery pop based on recovery rates
                pop_probs = dR / rate_recov_R
                recoveree_pop = np.random.choice(self.pops, 1, p=pop_probs)[0]
                
                "Just for debugging to make sure we're not drawing from an empty list"
                #if not sim.R_alive[recoveree_pop]:
                #   print("No individuals alive in parent pop")
                
                #recoveree = random.choice(self.R_alive[recoveree_pop])
    
                # ancestry tracking stuff
                # self.R_alive[recoveree_pop].remove(recoveree)
                # a = random.random()
                # recoveree.death_time = time
                # if a < self.sampling_fraction[recoveree_pop]:
                #     recoveree.sampled = True
                #     self.samples.append(recoveree.index)
                # else:
                #     recoveree.sampled = False
                    
                # population level stuff
                self.R_now[recoveree_pop] -= 1
                if recovery:
                    self.X_now[recoveree_pop] += 1
                #recovered_now[recoveree_pop] += 1
                
            elif 'mutation' == next_event:
                
                # Choose recovery pop based on recovery rates
                pop_probs = dMut / rate_mut
                mut_pop = np.random.choice(self.pops, 1, p=pop_probs)[0]
                
                # remove mutatee from sensitive pop
                #mutatee = random.choice(self.S_alive[mut_pop])
                #mutatee.death_time = time
                #self.S_alive[mut_pop].remove(mutatee)
                
                # add new infection seed for treatee in treated pop
                #seed = Infection(self.next_index,time,mutatee.index)
                # self.next_index += 1
                # seed.state = mut_pop
                # seed.ancestral = False
                # self.R_alive[mut_pop].append(seed)
                # self.infections.append(seed)
                    
                # population level stuff
                self.S_now[mut_pop] -= 1
                self.R_now[mut_pop] += 1
            
            # Update lists and counters
            self.event_times.append(time)
            self.event_idx += 1
            for p in range(self.pops):
                self.X_traj[p].append(int(self.X_now[p]))
                self.S_traj[p].append(int(self.S_now[p]))
                self.R_traj[p].append(int(self.R_now[p]))
    
            if debug:
                print("\n")
            #else:
                # TODO: Print sample population size counter also
                if self.event_idx%200==0: print("t:", time)
    
            "Sanity check: make sure I = number alive in all pops"
            #for p in range(pops):
            #    num_alive = len(alive[p])
            #    if num_alive != I_now[p]:
            #        print("WARNINIG: Number alive does not match number infected")
            
       
        if time >= self.final_time:
            
            # Handle infections remaining at final time
            # for p in range(self.pops):
            #     for recoveree in self.S_alive[p]:
            #         recoveree.death_time = self.final_time
            #         a = random.random()
            #         if a < self.sampling_fraction[p]:
            #             recoveree.sampled = True
            #             self.samples.append(recoveree.index)
            #         else:
            #             recoveree.sampled = False
            #     for recoveree in self.R_alive[p]:
            #         recoveree.death_time = self.final_time
            #         a = random.random()
            #         if a < self.sampling_fraction[p]:
            #             recoveree.sampled = True
            #             self.samples.append(recoveree.index)
            #         else:
            #             recoveree.sampled = False
        
            """
                To do: Move tree building/updating outside
                of main sim loop so its run only when required???
            """                
            
            """
                Sort on birth times in descending order
            """
            #infections = sorted(infections, key=operator.attrgetter('birth_time'), reverse=True) # reversed so in descending order
            
            """Simplify ancestry to only include sampled lineages"""
            #ancestors  = simplify_ancestry(infections,samples)
            
            #if len(samples) > 1:
            #    build_tree(ancestors,tree_file)
            #else:
            #    complete = False
            
            """
                Dump pop trajectories into JSON file
            """
            # traj_dict = {
            #     "X" : self.X_traj,
            #     "S" : self.S_traj,
            #     "R" : self.R_traj,
            #     "t" : self.event_times
            # }
            # with open(self.traj_file, "w") as outfile:
            #     json.dump(traj_dict, outfile)
        
        #print('End time:', str(time))
        return complete
    
    
    def run_determ_step(self,action,start_time,end_time,treat_rate=True,back_mut=False):
        
        """
            Run one step of the deterministic simulation from current time
            to end_time. Can also run whole sim if end_time = final_time
            
        """
        
        def xsr_deriv(y,t):

            """
                Compute derivatives of state variables in the XSR model
            """
            
            # Unpack currentstate variables
            XU = y[0]
            XT = y[1]
            SU = y[2]
            ST = y[3]
            RU = y[4]
            RT = y[5]
            reward = y[6]
            
            # Total untreated / treated pop sizes
            NU = XU + SU + RU
            NT = XT + ST + RT
            N = NU + NT
            
            # Transmission rates          
            d_trans_S_to_XU = (self.beta_SU * SU + self.beta_ST * ST) * XU / N #NU
            d_trans_R_to_XU = (self.beta_RU * RU + self.beta_RT * RT) * XU / N #NU
            d_trans_S_to_XT = (self.beta_SU * SU + self.beta_ST * ST) * XT / N #NT
            d_trans_R_to_XT = (self.beta_RU * RU + self.beta_RT * RT) * XT / N #NT
            
            # Treatment rates
            if treat_rate: # if treatment is treated as a rate
                
                d_treat_XU = self.tau * XU
                d_treat_SU = self.tau * SU
                d_treat_RU = self.tau * RU
            
                # Decay rates
                d_decay_XT = self.omega * XT
                d_decay_ST = self.omega * ST
                d_decay_RT = self.omega * RT
            
            else: # treatment is treated as a fraction
                
                d_treat_XU = 0.
                d_treat_SU = 0.
                d_treat_RU = 0.
            
                # Decay rates
                d_decay_XT = 0.
                d_decay_ST = 0.
                d_decay_RT = 0.
                
            
            # Recovery / removal rates
            d_recov_SU = self.nu[0] * SU
            d_recov_ST = self.nu[1] * ST
            d_recov_RU = self.nu[0] * RU
            d_recov_RT = self.nu[1] * RT
            
            # Mutation rates
            d_mut_SU_to_RU = self.mu * SU
            d_mut_ST_to_RT = self.mu * ST
            
            # If allowing for reversions (back mutations):
            if back_mut:
                d_mut_RU_to_SU = self.mu * RU
                d_mut_RT_to_ST = self.mu * RT
            else:
                d_mut_RU_to_SU = 0.
                d_mut_RT_to_ST = 0.

            # Compute total rates of changes to state variables
            d_XU = -d_trans_S_to_XU - d_trans_R_to_XU - d_treat_XU + d_decay_XT + d_recov_SU + d_recov_RU
            d_XT = -d_trans_S_to_XT - d_trans_R_to_XT + d_treat_XU - d_decay_XT + d_recov_ST + d_recov_RT
            
            d_SU = d_trans_S_to_XU - d_treat_SU + d_decay_ST - d_recov_SU - d_mut_SU_to_RU + d_mut_RU_to_SU
            d_ST = d_trans_S_to_XT + d_treat_SU - d_decay_ST - d_recov_ST - d_mut_ST_to_RT + d_mut_RT_to_ST
            
            d_RU = d_trans_R_to_XU - d_treat_RU + d_decay_RT - d_recov_RU + d_mut_SU_to_RU - d_mut_RU_to_SU
            d_RT = d_trans_R_to_XT + d_treat_RU - d_decay_RT - d_recov_RT + d_mut_ST_to_RT - d_mut_RT_to_ST
            
            d_reward = XU + XT
            
            d_y = np.hstack((d_XU,d_XT,d_SU,d_ST,d_RU,d_RT,d_reward))

            return d_y
        
        self.tau = action
        
        times = [start_time,end_time]
        reward = self.healthy_days
        init = np.hstack((self.X_now,self.S_now,self.R_now,reward))
        ret = spi.odeint(xsr_deriv, init, times)
        y = ret[-1]
        
        self.X_now = np.array([y[0], y[1]]) # XU and XT
        self.S_now = np.array([y[2], y[3]]) # SU and ST
        self.R_now = np.array([y[4], y[5]]) # RU and RT
        self.healthy_days = y[6]
        
        # Ensure no state variables are negative
        self.X_now[self.X_now < 0] = 0.0
        self.S_now[self.S_now < 0] = 0.0
        self.R_now[self.R_now < 0] = 0.0
        
        # if any(self.X_now < 0.0):
        #     print("WARNING: Negative values in X_now")
        # if any(self.S_now < 0.0):
        #     print("WARNING: Negative values in S_now")
        #     #print("S_now =", self.S_now)
        # if any(self.R_now < 0.0):
        #     print("WARNING: Negative values in R_now")
            
        return True
    
    def states_at_times(self,times):
        
        def closest_index(lst, target):
        
            return min(range(len(lst)), key=lambda i: abs(lst[i] - target)) # return index of event time closest to target
        
        time_indexes = [closest_index(self.event_times,x) for x in times]
        X_at_times = np.array(self.X_traj)[:,time_indexes].tolist()
        S_at_times = np.array(self.S_traj)[:,time_indexes].tolist()
        R_at_times = np.array(self.R_traj)[:,time_indexes].tolist()
        
        traj_dict = {
            "t" : times,
            "X" : X_at_times,
            "S" : S_at_times,
            "R" : R_at_times,
        }
        
        return traj_dict
        
    
    def solve_ODEs(self,final_time=100,dt_step=5.0,treat_rate=True,back_mut=False,plot=False):
        
        """
            Numerically solve ODEs for determnisitc model
            
            Treatment rate tau is treated as a rate if treat_rate = True
            otherwise treatment rates is treated as a fraction of host population treated
        """
        
        def xsr_deriv(y,t):

            """
                Compute derivatives of state variables in the XSR model
            """
            
            # Unpack currentstate variables
            XU = y[0]
            XT = y[1]
            SU = y[2]
            ST = y[3]
            RU = y[4]
            RT = y[5]
            reward = y[6]
            
            # Total untreated / treated pop sizes
            NU = XU + SU + RU
            NT = XT + ST + RT
            N = NU + NT
            
            # Transmission rates          
            d_trans_S_to_XU = (self.beta_SU * SU + self.beta_ST * ST) * XU / N #NU
            d_trans_R_to_XU = (self.beta_RU * RU + self.beta_RT * RT) * XU / N #NU
            d_trans_S_to_XT = (self.beta_SU * SU + self.beta_ST * ST) * XT / N #NT
            d_trans_R_to_XT = (self.beta_RU * RU + self.beta_RT * RT) * XT / N #NT
            
            # Treatment rates
            if treat_rate: # if treatment is treated as a rate
                
                d_treat_XU = self.tau * XU
                d_treat_SU = self.tau * SU
                d_treat_RU = self.tau * RU
            
                # Decay rates
                d_decay_XT = self.omega * XT
                d_decay_ST = self.omega * ST
                d_decay_RT = self.omega * RT
            
            else: # treatment is treated as a fraction
                
                d_treat_XU = 0.
                d_treat_SU = 0.
                d_treat_RU = 0.
            
                # Decay rates
                d_decay_XT = 0.
                d_decay_ST = 0.
                d_decay_RT = 0.
            
            # Recovery / removal rates
            d_recov_SU = self.nu[0] * SU
            d_recov_ST = self.nu[1] * ST
            d_recov_RU = self.nu[0] * RU
            d_recov_RT = self.nu[1] * RT
            
            # Mutation rates
            d_mut_SU_to_RU = self.mu * SU
            d_mut_ST_to_RT = self.mu * ST
            
            # If allowing for reversions (back mutations):
            if back_mut:
                d_mut_RU_to_SU = self.mu * RU
                d_mut_RT_to_ST = self.mu * RT
            else:
                d_mut_RU_to_SU = 0.
                d_mut_RT_to_ST = 0.

            # Compute total rates of changes to state variables
            d_XU = -d_trans_S_to_XU - d_trans_R_to_XU - d_treat_XU + d_decay_XT + d_recov_SU + d_recov_RU
            d_XT = -d_trans_S_to_XT - d_trans_R_to_XT + d_treat_XU - d_decay_XT + d_recov_ST + d_recov_RT
            
            d_SU = d_trans_S_to_XU - d_treat_SU + d_decay_ST - d_recov_SU - d_mut_SU_to_RU + d_mut_RU_to_SU
            d_ST = d_trans_S_to_XT + d_treat_SU - d_decay_ST - d_recov_ST - d_mut_ST_to_RT + d_mut_RT_to_ST
            
            d_RU = d_trans_R_to_XU - d_treat_RU + d_decay_RT - d_recov_RU + d_mut_SU_to_RU - d_mut_RU_to_SU
            d_RT = d_trans_R_to_XT + d_treat_RU - d_decay_RT - d_recov_RT + d_mut_ST_to_RT - d_mut_RT_to_ST
            
            d_reward = XU + XT
            
            d_y = np.hstack((d_XU,d_XT,d_SU,d_ST,d_RU,d_RT,d_reward))

            return d_y
        
        def plot_trajs(t,y):
            
            """
                Plot state trajectories through time
            """
            sns.set()
            sns.set_context("talk")
            
            XU = y.T[0]
            XT = y.T[1]
            SU = y.T[2]
            ST = y.T[3]
            RU = y.T[4]
            RT = y.T[5]
            #rewards = y.T[6]
            
            fig, ax = plt.subplots(1, 1, figsize=(5, 3.5))
            #ax.plot(t, XU, 'o-', mew=1, ms=8, mec='w', label="XU")
            #ax.plot(t, XT, 'o-', mew=1, ms=8, mec='w', label="XT")
            ax.plot(t, SU, 'o-', mew=1, ms=8, mec='w', label="SU")
            ax.plot(t, ST, 'o-', mew=1, ms=8, mec='w', label="ST")
            ax.plot(t, RU, 'o-', mew=1, ms=8, mec='w', label="RU")
            ax.plot(t, RT, 'o-', mew=1, ms=8, mec='w', label="RT")
            #ax.plot(t, rewards,'o-', mew=1, ms=8, mec='w', label="rewards")
            ax.set_xlabel('Time')
            ax.set_ylabel('Prevalence')
            ax.legend()
            fig.tight_layout()
            fig.savefig('XSR_determ_trajectories.png', dpi=200)
        
        #final_time = 100 # should make sure this is long enough for dynamcics to equilibrate
        times = np.arange(0,final_time+0.01,dt_step) # A grid of time points (backward in time) at which to solve ODEs
        
        reward = 0.
        init = np.hstack((self.init_X,self.init_S,self.init_R,reward))
        ret = spi.odeint(xsr_deriv, init, times)
        if plot:
            plot_trajs(times, ret)
            
        return ret

def simplify_ancestry(infections,samples):
    
    """
        Simplify tree by only keeping nodes (infections) ancestral to the sample
    """
    
    "Find all nodes ancestral to each sample"
    imap = {i.index:k for k,i in enumerate(infections)}
    for s in samples:
        node = infections[imap[s]]
        node.ancestral = True
        parent = node.parent
        while parent >= 0:
            node = infections[imap[parent]]
            node.ancestral = True
            parent = node.parent
    ancestors = [i for i in infections if i.ancestral]
    
    return ancestors

def build_tree(ancestors,file,rooted=True,nexus=False):
    
    tree_file = open(file, "w") 
    
    imap = {i.index:k for k,i in enumerate(ancestors)}

    for i in ancestors:
        
        # Process child string
        meta = ''
        #child_not_sampled = False
        if not i.string:
            #if i.sampled:
            i.string = str(i.index)
            meta = '' #'[&type="I"' + ',location="' + str(i.state) + '"' + ',reaction=' + '"Recovery"' + ',time=' + f'{i.death_time:.5f}' + ',index=' + str(i.index) + ']'
            #else:
            #    i.string = ''
            #    meta = ''
            #    child_not_sampled = True
        dist = i.death_time - i.birth_time
        child_string = i.string + meta + ':' + f'{dist:.5f}'
        
        # Process parent string
        parent_not_sampled = False
        if i.parent >= 0: # not root
            parent = ancestors[imap[i.parent]]
            meta = ''
            if not parent.string:
                if parent.sampled:
                    parent.string = str(parent.index)
                    meta = '' #'[&type="I"' + ',location="' + str(parent.state)  + '"' + ',reaction=' + '"Recovery"' + ',time=' + f'{parent.death_time:.5f}' + ',index=' + str(parent.index) + ']'
                else:
                    #parent.string = ''
                    #meta = ''
                    parent_not_sampled = True
            
            #if child_not_sampled:
                #print("Child is a non-sampled ancestor")
                # Do nothing ???
                #parent.string = parent.string
            if parent_not_sampled:
                #print("Parent is a non-sampled ancestor")
                parent.death_time = i.death_time # ???
                parent.string = i.string
            else:
                dist = parent.death_time - i.birth_time
                parent_string = parent.string + meta + ':' + f'{dist:.5f}'
                parent.death_time = i.birth_time # reset time to last node time in tree
                meta = '' #'[&type="I"' + ',location="' + str(parent.state)  + '"'  + ',reaction=' + '"Infection"' + ',time=' + f'{i.birth_time:.5f}' + ',donor="' + str(parent.index) + '",recipient="' + str(i.index) + '",index=' + str(parent.index) + ']'
                parent.string = "(" + parent_string + "," + child_string + ")" + meta
    
    root = ancestors[-1]
    tree = root.string
    if rooted:
        dist = root.death_time - root.birth_time
        meta = ''# '[&type="I"' + ',location="' + str(root.state) + '"' + ',reaction=' + '"Infection"' + ',time=' + f'{root.birth_time:.5f}' + ']'
        tree = tree + meta + ':' + f'{dist:.5f}' + ";"
    
    if nexus:
        tree_file.write("#nexus\n") 
        tree_file.write("Begin trees;\n") 
        tree_file.write("tree TREE = " + tree + "\n")
        tree_file.write("End;")
    else:
        tree_file.write(tree)
    tree_file.close()


def eval_policy(policy,sims=100):
        
    times, actions = policy
    
    # To store reward from each sim/episode
    sim_reward_list = []
    sim_cost_list = []
    sim_resistance_list = []
    
    # Track resistance through time
    count_R = []
    count_R.append(np.sum(sim.init_R))
    
    sim_traj_dict = {}

    for ep in range(sims):

        sim.seed_sim() # seed a new simulation

        total_reward = 0.
        total_cost = 0.
        total_R = 0.
        for time_idx in range(len(times)-1):
            
            start_time = times[time_idx]
            end_time = times[time_idx+1]
            
            # Store previous rewards /costs
            prev_healthy_days = sim.healthy_days
            prev_cost = sim.treatment_days
            prev_R = sim.resistant_days

            # Update action for next sim time step
            action = actions[time_idx]
            sim.run_step(action,start_time,end_time)

            # Compute rewards and costs
            step_reward = sim.healthy_days - prev_healthy_days
            step_cost = sim.treatment_days - prev_cost # np.sum(costs * sample_action / (2*max_total_n))
            #net_reward = step_reward - step_cost
            step_R = sim.resistant_days - prev_R
            
            total_reward += step_reward
            total_cost += step_cost
            total_R += step_R
            
            # Add R count
            count_R.append(np.sum(sim.R_now))

        # Record total reward / cost
        sim_reward_list.append(total_reward)
        sim_cost_list.append(total_cost)
        sim_resistance_list.append(total_R)
        
        # Record trajectory of state variables a fixed times
        sim_traj_dict['sim_' + str(ep)] = sim.states_at_times(times)

        print('Sim #', str(ep), 'Total Reward: ' + f'{total_reward:.2f}', 'Total Cost: ' + f'{total_cost:.2f}')
    
    # Dump pop trajectories into JSON file
    with open(sim.traj_file, "w") as outfile:
        json.dump(sim_traj_dict, outfile)
    
    # Plot ensemble of stochastic trajectories
    plot_ensemble_traj('test.json','XSR_traj')
        
    #dd = {}    
    #dd['reward'] = sim_reward_list
    #dd['cost'] = sim_cost_list
    #dd['max_R'] = [max(count_R)] * 100
    #dd['resistant_days'] = sim_resistance_list
    #df = pd.DataFrame.from_dict(dd)
    
    #df.to_csv('xsr_policy_evals.csv',index=False)

if __name__ == '__main__':

    # Solve ODEs numerically to get init conditions for sensitive strain's endemic equilibrium
    sim = XSR() # using default params
    inits = sim.solve_ODEs(plot=True)
    init_XU = int(round(inits.T[0][-1]))
    init_XT = int(round(inits.T[1][-1]))
    init_SU = int(round(inits.T[2][-1]))
    init_ST = int(round(inits.T[3][-1]))
    
    # Compute R0 for sensitive and resistant strains
    # sensitive_R0,resistant_R0 = sim.compute_R0()
    
    # Set init conditions for sensitive strain's endemic equilibrium
    params = {'final_time':100}
    params= {'init_X': [init_XU,init_XT],
             'init_S': [init_SU,init_ST],
             'init_R': [1,1]}
    sim = XSR(**params) # new sim with updated init conditions
    
    # Run simulation straight through from start_time to end_time
    start_time = 0.0
    end_time = 10.0
    sim.randomly_seed_sim() # seed a new simulation
    complete = sim.run_step(sim.tau,start_time,end_time)
    print('Sim completed:', complete)
    plot_traj(sim.traj_file,'XSR_epi_traj.png')
    
    # Run simulation one step at a time
    #times = [0,2,4,6,8,10] # should include first and final time
    # times = list(range(0,101,2))
    # actions = [0.1]*len(times)
    # policy = (times,actions)
    # eval_policy(policy,sims=10)
    
    
    

    
    
    