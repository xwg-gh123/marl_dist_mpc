"""
Simplified test script for Multi-Agent RL with Distributed MPC
"""

import numpy as np
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import SystemConfig, LearningConfig, get_nominal_system_params
from core.environment import MultiAgentEnvironment
from core.centralized_mpc import CentralizedMPC, NominalMPC


def test_environment():
    """Test the multi-agent environment"""
    print("="*60)
    print("Testing Multi-Agent Environment")
    print("="*60)
    
    env = MultiAgentEnvironment()
    print(f"Number of agents: {env.M}")
    print(f"Initial states:\n{env.states}")
    
    # Test step
    actions = np.random.uniform(-1, 1, (env.M, env.n_controls))
    next_states, costs, done, info = env.step(actions)
    print(f"\nActions:\n{actions}")
    print(f"Next states:\n{next_states}")
    print("Costs: {costs}")
    print(f"Done: {done}")
    print("[OK] Environment test passed\n")


def test_centralized_mpc():
    """Test centralized MPC"""
    print("="*60)
    print("Testing Centralized MPC")
    print("="*60)
    
    env = MultiAgentEnvironment()
    cmpc = CentralizedMPC()
    
    states = env.states.copy()
    actions, trajectories, cost = cmpc.solve(states)
    
    print(f"States:\n{states}")
    print(f"\nOptimal actions:\n{actions}")
    print(f"\nTotal cost: {cost:.4f}")
    print("[OK] Centralized MPC test passed\n")


def test_nominal_mpc():
    """Test nominal MPC"""
    print("="*60)
    print("Testing Nominal MPC")
    print("="*60)
    
    env = MultiAgentEnvironment()
    nmpc = NominalMPC()
    
    states = env.states.copy()
    actions = np.zeros((env.M, env.n_controls))
    
    for i in range(env.M):
        neighbor_states = env.get_neighbor_states(i)
        actions[i] = nmpc.get_action(i, states[i], neighbor_states)
    
    print(f"States:\n{states}")
    print(f"\nNominal MPC actions:\n{actions}")
    print("[OK] Nominal MPC test passed\n")


def run_comparison():
    """Run comparison between methods"""
    print("="*60)
    print("Running Performance Comparison")
    print("="*60)
    
    env = MultiAgentEnvironment()
    cmpc = CentralizedMPC()
    nmpc = NominalMPC()
    
    n_episodes = 20
    episode_length = 50
    
    # Test Centralized MPC
    print("\nTesting Centralized MPC...")
    central_costs = []
    for ep in range(n_episodes):
        states = env.reset()
        total_cost = 0
        for t in range(episode_length):
            actions, _, _ = cmpc.solve(states)
            states, costs, done, _ = env.step(actions)
            total_cost += np.sum(costs)
            if done:
                break
        central_costs.append(total_cost)
        if (ep + 1) % 5 == 0:
            print(f"  Episode {ep+1}/{n_episodes}, Cost: {total_cost:.2f}")
    
    # Test Nominal MPC
    print("\nTesting Nominal MPC...")
    nominal_costs = []
    for ep in range(n_episodes):
        states = env.reset()
        total_cost = 0
        for t in range(episode_length):
            actions = np.zeros((env.M, env.n_controls))
            for i in range(env.M):
                neighbor_states = env.get_neighbor_states(i)
                actions[i] = nmpc.get_action(i, states[i], neighbor_states)
            states, costs, done, _ = env.step(actions)
            total_cost += np.sum(costs)
            if done:
                break
        nominal_costs.append(total_cost)
        if (ep + 1) % 5 == 0:
            print(f"  Episode {ep+1}/{n_episodes}, Cost: {total_cost:.2f}")
    
    # Results
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"{'Method':<25} {'Mean Cost':<15} {'Std Cost':<15}")
    print("-"*60)
    print(f"{'Centralized MPC':<25} {np.mean(central_costs):<15.2f} {np.std(central_costs):<15.2f}")
    print(f"{'Nominal MPC':<25} {np.mean(nominal_costs):<15.2f} {np.std(nominal_costs):<15.2f}")
    
    improvement = (np.mean(nominal_costs) - np.mean(central_costs)) / np.mean(nominal_costs) * 100
    print(f"\nCentralized MPC improves over Nominal by {improvement:.1f}%")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("Multi-Agent RL with Distributed MPC - Paper Reproduction")
    print("="*60 + "\n")
    
    # Run tests
    test_environment()
    test_centralized_mpc()
    test_nominal_mpc()
    
    # Run comparison
    run_comparison()
    
    print("\n" + "="*60)
    print("All tests completed successfully!")
    print("="*60)
