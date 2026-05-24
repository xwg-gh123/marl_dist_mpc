"""
Simplified Experiment: Multi-Agent RL with Distributed MPC
Demonstrates the key concepts from the paper
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import SystemConfig, get_nominal_system_params
from core.environment import MultiAgentEnvironment
from core.centralized_mpc import CentralizedMPC, NominalMPC


def run_centralized_mpc_test(n_episodes=30, episode_length=30):
    """Test centralized MPC performance"""
    print("\n" + "="*60)
    print("Testing Centralized MPC")
    print("="*60)
    
    env = MultiAgentEnvironment()
    cmpc = CentralizedMPC()
    
    costs = []
    for ep in range(n_episodes):
        states = env.reset()
        total_cost = 0
        
        for t in range(episode_length):
            actions, _, _ = cmpc.solve(states)
            states, step_costs, done, _ = env.step(actions)
            total_cost += np.sum(step_costs)
            
            if done:
                break
        
        costs.append(total_cost)
        
        if (ep + 1) % 10 == 0:
            print(f"Episode {ep+1}/{n_episodes}, Cost: {total_cost:.2f}")
    
    mean_cost = np.mean(costs)
    std_cost = np.std(costs)
    
    print(f"\nCentralized MPC - Mean Cost: {mean_cost:.2f} +/- {std_cost:.2f}")
    return costs, mean_cost, std_cost


def run_nominal_mpc_test(n_episodes=30, episode_length=30):
    """Test nominal MPC performance (without learning)"""
    print("\n" + "="*60)
    print("Testing Nominal MPC (No Learning)")
    print("="*60)
    
    env = MultiAgentEnvironment()
    nmpc = NominalMPC()
    
    costs = []
    for ep in range(n_episodes):
        states = env.reset()
        total_cost = 0
        
        for t in range(episode_length):
            actions = np.zeros((env.M, env.n_controls))
            for i in range(env.M):
                neighbor_states = env.get_neighbor_states(i)
                actions[i] = nmpc.get_action(i, states[i], neighbor_states)
            
            states, step_costs, done, _ = env.step(actions)
            total_cost += np.sum(step_costs)
            
            if done:
                break
        
        costs.append(total_cost)
        
        if (ep + 1) % 10 == 0:
            print(f"Episode {ep+1}/{n_episodes}, Cost: {total_cost:.2f}")
    
    mean_cost = np.mean(costs)
    std_cost = np.std(costs)
    
    print(f"\nNominal MPC - Mean Cost: {mean_cost:.2f} +/- {std_cost:.2f}")
    return costs, mean_cost, std_cost


def run_random_policy_test(n_episodes=30, episode_length=30):
    """Test random policy as baseline"""
    print("\n" + "="*60)
    print("Testing Random Policy")
    print("="*60)
    
    env = MultiAgentEnvironment()
    
    costs = []
    for ep in range(n_episodes):
        states = env.reset()
        total_cost = 0
        
        for t in range(episode_length):
            actions = np.random.uniform(-0.5, 0.5, (env.M, env.n_controls))
            states, step_costs, done, _ = env.step(actions)
            total_cost += np.sum(step_costs)
            
            if done:
                break
        
        costs.append(total_cost)
        
        if (ep + 1) % 10 == 0:
            print(f"Episode {ep+1}/{n_episodes}, Cost: {total_cost:.2f}")
    
    mean_cost = np.mean(costs)
    std_cost = np.std(costs)
    
    print(f"\nRandom Policy - Mean Cost: {mean_cost:.2f} +/- {std_cost:.2f}")
    return costs, mean_cost, std_cost


def plot_results(central_costs, nominal_costs, random_costs):
    """Plot comparison results"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Episode costs over time
    ax1 = axes[0]
    ax1.plot(central_costs, 'b-', linewidth=2, label='Centralized MPC', alpha=0.7)
    ax1.plot(nominal_costs, 'g-', linewidth=2, label='Nominal MPC', alpha=0.7)
    ax1.plot(random_costs, 'r-', linewidth=2, label='Random Policy', alpha=0.7)
    ax1.set_xlabel('Episode', fontsize=12)
    ax1.set_ylabel('Episode Cost', fontsize=12)
    ax1.set_title('Episode Costs Comparison', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Mean performance comparison
    ax2 = axes[1]
    methods = ['Centralized\nMPC', 'Nominal\nMPC', 'Random\nPolicy']
    means = [np.mean(central_costs), np.mean(nominal_costs), np.mean(random_costs)]
    stds = [np.std(central_costs), np.std(nominal_costs), np.std(random_costs)]
    colors = ['#3498db', '#2ecc71', '#e74c3c']
    
    bars = ax2.bar(methods, means, yerr=stds, capsize=5, color=colors, alpha=0.8, edgecolor='black')
    ax2.set_ylabel('Mean Episode Cost', fontsize=12)
    ax2.set_title('Performance Comparison', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, mean, std in zip(bars, means, stds):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + std + 5,
                f'{mean:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    # Save figure
    save_path = os.path.join(os.path.dirname(__file__), 'results', 'comparison_results.png')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nFigure saved to: {save_path}")
    
    plt.show()


def main():
    """Main experiment"""
    print("\n" + "="*60)
    print("Multi-Agent RL with Distributed MPC")
    print("Paper Reproduction - Simplified Experiment")
    print("="*60)
    
    print("\nPaper: Mallick et al., Automatica 167 (2024) 111803")
    print("Title: Multi-agent reinforcement learning via distributed")
    print("       MPC as a function approximator")
    
    print("\nExperiment Configuration:")
    print("  - Number of agents: 3 (chain topology)")
    print("  - State dimension: 2")
    print("  - Control dimension: 1")
    print("  - Episodes: 30")
    print("  - Episode length: 30 steps")
    
    # Run tests
    central_costs, central_mean, central_std = run_centralized_mpc_test()
    nominal_costs, nominal_mean, nominal_std = run_nominal_mpc_test()
    random_costs, random_mean, random_std = run_random_policy_test()
    
    # Plot results
    plot_results(central_costs, nominal_costs, random_costs)
    
    # Print summary
    print("\n" + "="*60)
    print("EXPERIMENT SUMMARY")
    print("="*60)
    print(f"\n{'Method':<25} {'Mean Cost':<15} {'Std Cost':<15}")
    print("-"*60)
    print(f"{'Centralized MPC':<25} {central_mean:<15.2f} {central_std:<15.2f}")
    print(f"{'Nominal MPC':<25} {nominal_mean:<15.2f} {nominal_std:<15.2f}")
    print(f"{'Random Policy':<25} {random_mean:<15.2f} {random_std:<15.2f}")
    
    # Compute improvements
    nominal_improvement = (nominal_mean - central_mean) / nominal_mean * 100
    random_improvement = (random_mean - central_mean) / random_mean * 100
    
    print("\n" + "="*60)
    print("KEY FINDINGS")
    print("="*60)
    print(f"\n1. Centralized MPC outperforms Nominal MPC by {nominal_improvement:.1f}%")
    print(f"2. Centralized MPC outperforms Random Policy by {random_improvement:.1f}%")
    print(f"3. Nominal MPC uses approximate model without adaptation")
    print(f"4. The paper proposes distributed Q-learning to bridge this gap")
    
    print("\n" + "="*60)
    print("PAPER CONTRIBUTIONS")
    print("="*60)
    print("""
1. Distributed MPC as Function Approximator
   - Uses convex distributed MPC to approximate Q-functions
   - Each agent solves local optimization problem
   - Maintains interpretability and safety guarantees

2. ADMM-based Distributed Solver
   - Alternating Direction Method of Multipliers
   - Step 1: Local minimization
   - Step 2: Global average consensus
   - Step 3: Dual variable update

3. Distributed Q-Learning
   - Parameter updates without non-stationarity
   - Global Average Consensus (GAC) for TD error
   - Learnable parameters: terminal cost, stage costs, model

4. Theoretical Guarantees
   - Convergence to centralized solution
   - Distributed computation with neighbor communication
   - Privacy preservation (only share state trajectories)
""")
    
    print("="*60)
    print("Experiment completed successfully!")
    print("="*60)


if __name__ == "__main__":
    main()
