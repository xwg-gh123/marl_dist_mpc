"""
Configuration file for Multi-Agent Reinforcement Learning via Distributed MPC
Based on: Mallick et al., Automatica 167 (2024) 111803
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Dict

@dataclass
class SystemConfig:
    """System configuration parameters"""
    # Number of agents
    M: int = 3
    
    # State dimension per agent
    n_states: int = 2
    
    # Control input dimension per agent
    n_controls: int = 1
    
    # Prediction horizon
    N: int = 10
    
    # Discount factor
    gamma: float = 0.9
    
    # State constraints
    s_min: np.ndarray = None  # Will be set in __post_init__
    s_max: np.ndarray = None
    
    # Control constraints
    u_min: float = -2.0
    u_max: float = 2.0
    
    def __post_init__(self):
        if self.s_min is None:
            self.s_min = np.array([-10.0, -10.0])
        if self.s_max is None:
            self.s_max = np.array([10.0, 10.0])


@dataclass
class LearningConfig:
    """Learning hyperparameters"""
    # Initial exploration probability
    epsilon_init: float = 0.7
    
    # Exploration decay rate
    epsilon_decay: float = 0.99
    
    # Minimum exploration
    epsilon_min: float = 0.05
    
    # Learning rate
    alpha_init: float = 6e-5
    
    # Learning rate decay
    alpha_decay: float = 0.9996
    
    # Minimum learning rate
    alpha_min: float = 1e-6
    
    # Experience replay buffer size
    replay_size: int = 15
    
    # Update frequency
    update_freq: int = 2
    
    # Number of training episodes
    n_episodes: int = 500
    
    # Episode length
    episode_length: int = 100


@dataclass
class ADMMConfig:
    """ADMM solver configuration"""
    # Penalty parameter
    rho: float = 1.0
    
    # Maximum iterations
    max_iter: int = 50
    
    # Tolerance
    tol: float = 1e-4
    
    # Over-relaxation parameter
    alpha_relax: float = 1.0


@dataclass
class GACConfig:
    """Global Average Consensus configuration"""
    # Maximum iterations
    max_iter: int = 100
    
    # Tolerance
    tol: float = 1e-6
    
    # Step size (Metropolis weight)
    step_size: float = 0.5


def get_true_system_params() -> Dict:
    """
    Get true system parameters (unknown to the agents)
    From the paper: Section 5 - Numerical Example
    """
    # Agent dynamics
    A_ii = np.array([[0.9, 0.0],
                     [0.35, 1.1]])
    
    # Coupling dynamics
    A_ij = np.array([[0.0, 0.0],
                     [0.0, -0.1]])
    
    # Control matrix
    B_i = np.array([[0.0813],
                    [0.2]])
    
    return {
        'A_ii': A_ii,
        'A_ij': A_ij,
        'B_i': B_i
    }


def get_nominal_system_params() -> Dict:
    """
    Get nominal system parameters (used by agents for MPC)
    These are approximations of the true system
    """
    # Nominal dynamics (with some uncertainty)
    A_ii = np.array([[0.85, 0.0],
                     [0.3, 1.05]])
    
    # Nominal coupling (underestimated)
    A_ij = np.array([[0.0, 0.0],
                     [0.0, -0.08]])
    
    # Nominal control matrix
    B_i = np.array([[0.08],
                    [0.19]])
    
    return {
        'A_ii': A_ii,
        'A_ij': A_ij,
        'B_i': B_i
    }


def get_cost_matrices() -> Dict:
    """
    Get cost function matrices
    L_i,t = ||s_i||^2_Q + ||u_i||^2_R + barrier terms
    """
    Q = np.eye(2)
    R = 0.5 * np.eye(1)
    
    return {
        'Q': Q,
        'R': R
    }


def get_chain_topology(M: int = 3) -> List[List[int]]:
    """
    Get chain topology for agents
    Agent 1 <-> Agent 2 <-> Agent 3
    """
    neighbors = []
    for i in range(M):
        if i == 0:
            neighbors.append([1])
        elif i == M - 1:
            neighbors.append([M - 2])
        else:
            neighbors.append([i - 1, i + 1])
    return neighbors
