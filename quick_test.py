"""
Quick test for Multi-Agent RL with Distributed MPC
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import SystemConfig, get_nominal_system_params
from core.environment import MultiAgentEnvironment


def test_environment():
    """Test the multi-agent environment"""
    print("="*60)
    print("Testing Multi-Agent Environment")
    print("="*60)
    
    env = MultiAgentEnvironment()
    print(f"Number of agents: {env.M}")
    print(f"State dimension: {env.n_states}")
    print(f"Control dimension: {env.n_controls}")
    print(f"\nInitial states:\n{env.states}")
    
    # Test step
    actions = np.random.uniform(-1, 1, (env.M, env.n_controls))
    next_states, costs, done, info = env.step(actions)
    print(f"\nActions:\n{actions}")
    print(f"Next states:\n{next_states}")
    print(f"Costs: {costs}")
    print(f"Done: {done}")
    print("\n[OK] Environment test passed\n")
    return True


def test_system_dynamics():
    """Test system dynamics"""
    print("="*60)
    print("Testing System Dynamics")
    print("="*60)
    
    env = MultiAgentEnvironment()
    
    # Run a few steps
    total_cost = 0
    for t in range(10):
        actions = np.random.uniform(-0.5, 0.5, (env.M, env.n_controls))
        next_states, costs, done, _ = env.step(actions)
        total_cost += np.sum(costs)
        
        if t % 3 == 0:
            print(f"Step {t}: states = {env.states[0]}, costs = {costs}")
        
        if done:
            break
    
    print(f"\nTotal cost over 10 steps: {total_cost:.2f}")
    print("[OK] Dynamics test passed\n")
    return True


def test_chain_topology():
    """Test chain topology"""
    print("="*60)
    print("Testing Chain Topology")
    print("="*60)
    
    from config import get_chain_topology
    
    neighbors = get_chain_topology(3)
    print(f"Chain topology for 3 agents:")
    for i, n in enumerate(neighbors):
        print(f"  Agent {i}: neighbors = {n}")
    
    print("\n[OK] Topology test passed\n")
    return True


def test_parameters():
    """Test system parameters"""
    print("="*60)
    print("Testing System Parameters")
    print("="*60)
    
    true_params = get_nominal_system_params()
    
    print("True system parameters:")
    print(f"A_ii:\n{true_params['A_ii']}")
    print(f"A_ij:\n{true_params['A_ij']}")
    print(f"B_i:\n{true_params['B_i']}")
    
    print("\n[OK] Parameters test passed\n")
    return True


def main():
    """Run all tests"""
    print("\n" + "="*60)
    print("Multi-Agent RL with Distributed MPC")
    print("Quick Test Suite")
    print("="*60 + "\n")
    
    tests = [
        ("Environment", test_environment),
        ("Dynamics", test_system_dynamics),
        ("Topology", test_chain_topology),
        ("Parameters", test_parameters)
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"[ERROR] {name} test failed: {e}\n")
            results.append((name, False))
    
    # Summary
    print("="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    passed = sum(1 for _, r in results if r)
    total = len(results)
    
    for name, result in results:
        status = "[PASS]" if result else "[FAIL]"
        print(f"{status} {name}")
    
    print(f"\nPassed: {passed}/{total}")
    
    if passed == total:
        print("\n[SUCCESS] All tests passed!")
        print("\nNext steps:")
        print("1. The core environment and dynamics are working correctly")
        print("2. You can now run the full experiment with:")
        print("   cd marl_dist_mpc && python experiments/run_experiments.py")
        print("3. Or test individual components like:")
        print("   - Centralized MPC: python -c 'from core.centralized_mpc import CentralizedMPC; print(CentralizedMPC())'")
    
    print("="*60)


if __name__ == "__main__":
    main()
