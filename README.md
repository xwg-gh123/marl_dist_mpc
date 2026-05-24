# Multi-Agent Reinforcement Learning via Distributed MPC

This is a reproduction of the paper: **"Multi-agent reinforcement learning via distributed MPC as a function approximator"** by Mallick et al., published in Automatica 167 (2024) 111803.

## Overview

This project implements a novel approach to multi-agent reinforcement learning (MARL) using distributed Model Predictive Control (MPC) as a function approximator. The key innovation is extending MPC-based function approximation from single-agent to multi-agent settings while maintaining distributed learning and deployment capabilities.

## Key Features

- **Distributed MPC Function Approximator**: Uses convex distributed MPC to approximate Q-functions
- **ADMM-based Distributed Solver**: Implements Alternating Direction Method of Multipliers for distributed optimization
- **Global Average Consensus (GAC)**: Enables distributed Q-learning updates without non-stationarity
- **Theoretical Guarantees**: Convergence to centralized solution with distributed computation

## Project Structure

```
marl_dist_mpc/
├── config.py                    # Configuration parameters
├── core/
│   ├── environment.py           # Multi-agent environment with chain coupling
│   ├── distributed_mpc.py       # Distributed MPC function approximator
│   ├── admm_solver.py          # ADMM and GAC algorithms
│   ├── distributed_qlearning.py # Distributed Q-learning framework
│   └── centralized_mpc.py      # Baseline methods
├── experiments/
│   └── run_experiments.py      # Main experiment script
├── results/                     # Experiment results
└── README.md
```

## Installation

```bash
pip install numpy scipy cvxpy matplotlib
```

## Usage

### Run Full Experiment

```bash
cd marl_dist_mpc/experiments
python run_experiments.py
```

### Quick Test

```python
from config import SystemConfig, LearningConfig
from core.distributed_qlearning import DistributedQLearning

# Initialize
config = SystemConfig()
learning_config = LearningConfig()
ql = DistributedQLearning(config, learning_config)

# Train
stats = ql.train(n_episodes=100, verbose=True)

# Evaluate
eval_stats = ql.evaluate(n_episodes=10)
print(f"Mean cost: {eval_stats['mean_cost']:.2f}")
```

## Algorithm Details

### 1. Distributed MPC as Q-Function Approximator

The Q-function is approximated by solving a distributed MPC problem:

```
Q_θ(s,a) = min Σ_i [Ψ_i(x_i(0)) + Σ_k γ^k·l_i(x_i(k),u_i(k),{x_j(k)}) + γ^N·V_f,i(x_i(N))]
```

Subject to:
- Dynamics constraints
- State and control constraints
- Consensus constraints between agents

### 2. ADMM Distributed Solver

The distributed optimization is solved using ADMM:

**Step 1 - Local Minimization**: Each agent solves local MPC
**Step 2 - Global Average**: Consensus through averaging
**Step 3 - Dual Update**: Update Lagrange multipliers

### 3. Distributed Q-Learning

Parameter updates are performed distributively:

```
θ_i ← θ_i + α·δ_t·∇_θ_i Q(s,a)
```

Where TD error is computed using global consensus:

```
δ_t = r_t + γ·V(s_{t+1}) - Q(s_t, a_t)
```

## Experimental Setup

### System Configuration

- **Number of agents**: 3 (chain topology: 1 ↔ 2 ↔ 3)
- **State dimension**: 2
- **Control dimension**: 1
- **Prediction horizon**: 10
- **Discount factor**: 0.9

### Learning Hyperparameters

- **Exploration**: ε-greedy (ε₀ = 0.7, decay = 0.99)
- **Learning rate**: α = 6e-5 (decay = 0.9996)
- **Experience replay**: 15 samples
- **Update frequency**: Every 2 steps

## Results

The distributed Q-learning approach:

1. **Outperforms Nominal MPC**: Learns to compensate for model inaccuracies
2. **Approaches Centralized Performance**: With fully distributed computation
3. **Maintains Interpretability**: Based on MPC with theoretical guarantees
4. **Scalable**: Communication only with neighbors

## Key Contributions

1. First extension of MPC-based function approximation to multi-agent settings
2. Distributed Q-learning without non-stationarity issues
3. Theoretical results on ADMM dual variable recovery
4. Practical implementation with numerical validation

## References

```bibtex
@article{mallick2024multi,
  title={Multi-agent reinforcement learning via distributed MPC as a function approximator},
  author={Mallick, Samuel and Airaldi, Filippo and Dabiri, Azita and De Schutter, Bart},
  journal={Automatica},
  volume={167},
  pages={111803},
  year={2024},
  publisher={Elsevier}
}
```

## License

This is a research reproduction for educational purposes. Please cite the original paper if you use this work.
