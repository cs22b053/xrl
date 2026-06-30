"""
FOL+RL Experiment: Differentiable ILP vs Standard RL Baselines

This script runs the full comparison experiment:
    1. Trains DILP, MLP-PG, and DQN agents on 5×5 Key-Door-Goal GridWorld
    2. Plots learning curves (reward + success rate)
    3. Tests generalization on larger grids (7×7, 10×10)
    4. Extracts and displays learned FOL rules from DILP
    5. Saves all results and plots

Usage:
    python run_experiment.py                     # Full experiment
    python run_experiment.py --episodes 1000     # Quick run
    python run_experiment.py --seeds 5           # More seeds for statistics
"""

import os
import sys
import time
import json
import argparse
import numpy as np
import torch
import random
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for cluster
import matplotlib.pyplot as plt
from collections import defaultdict
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), 'grid_world'))
from minigrid_env import MiniGridWrapper as KeyDoorEnv

# (Commented out original env import)
# from key_door_env import KeyDoorEnv, NUM_PREDICATES, NUM_ACTIONS, PREDICATE_NAMES, ACTION_NAMES
from key_door_env import NUM_PREDICATES, NUM_ACTIONS, PREDICATE_NAMES, ACTION_NAMES
from dilp_agent import DILPAgent
from nlrl_agent import NLRLAgent
from baselines import MLPAgent, DQNAgent
from ppo_agent import PPOAgent

class Logger(object):
    def __init__(self, filename="output.log"):
        self.terminal = sys.stdout
        self.log = open(filename, "w")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush() # Ensure it writes immediately

    def flush(self):
        self.terminal.flush()
        self.log.flush()


# ═══════════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════════

def get_args():
    parser = argparse.ArgumentParser(description='FOL+RL Experiment')
    parser.add_argument('--episodes', type=int, default=3000,
                        help='Number of training episodes per agent')
    parser.add_argument('--seeds', type=int, default=3,
                        help='Number of random seeds for statistics')
    parser.add_argument('--train-grid', type=int, default=8,
                        help='Training grid size')
    parser.add_argument('--eval-interval', type=int, default=50,
                        help='Evaluate every N episodes')
    parser.add_argument('--eval-episodes', type=int, default=20,
                        help='Number of evaluation episodes')
    parser.add_argument('--output-dir', type=str, default='results_aaai_week1_1',
                        help='Directory to save results')
    parser.add_argument('--no-plot', action='store_true',
                        help='Skip plotting (for headless environments)')
    return parser.parse_args()


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_agent(agent, grid_size, num_episodes=20, seed_offset=10000):
    """
    Evaluate agent performance without training.
    Uses greedy action selection.
    """
    rewards = []
    successes = []
    lengths = []
    
    for ep in range(num_episodes):
        env = KeyDoorEnv(grid_size=grid_size, seed=seed_offset + ep)
        state = env.reset()
        total_reward = 0.0
        done = False
        steps = 0
        
        while not done:
            action = agent.select_action_greedy(state)
            state, reward, done, info = env.step(action)
            total_reward += reward
            steps += 1
        
        rewards.append(total_reward)
        successes.append(float(info.get('success', False)))
        lengths.append(steps)
    
    return {
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'success_rate': np.mean(successes),
        'mean_length': np.mean(lengths),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Training Loop
# ═══════════════════════════════════════════════════════════════════════════════

def train_agent(agent, agent_name, num_episodes, train_grid, eval_interval,
                eval_episodes, seed):
    """
    Train a single agent and log metrics.
    
    Returns:
        history: Dict with training and evaluation metrics
    """
    history = {
        'train_rewards': [],
        'train_successes': [],
        'eval_episodes': [],
        'eval_rewards': [],
        'eval_success_rates': [],
    }
    
    start_time = time.time()
    
    for ep in range(1, num_episodes + 1):
        env = KeyDoorEnv(grid_size=train_grid, seed=None)  # Random layout each episode
        reward, success, length = agent.train_episode(env)
        
        history['train_rewards'].append(reward)
        history['train_successes'].append(float(success))
        
        # Periodic evaluation
        if ep % eval_interval == 0:
            eval_result = evaluate_agent(agent, train_grid, eval_episodes)
            history['eval_episodes'].append(ep)
            history['eval_rewards'].append(eval_result['mean_reward'])
            history['eval_success_rates'].append(eval_result['success_rate'])
            
            elapsed = time.time() - start_time
            print(f"  [{agent_name}] Ep {ep:5d}/{num_episodes} | "
                  f"Eval Reward: {eval_result['mean_reward']:7.2f} | "
                  f"Success: {eval_result['success_rate']*100:5.1f}% | "
                  f"Time: {elapsed:.1f}s")
    
    total_time = time.time() - start_time
    print(f"  [{agent_name}] Training complete in {total_time:.1f}s\n")
    
    return history


def run_single_seed(seed, args):
    """Run experiment with a single random seed."""
    print(f"\n{'='*70}")
    print(f"  SEED {seed}")
    print(f"{'='*70}\n")
    
    # Set all random seeds
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    results = {}
    
    # ─── Agent 1: DILP (Our Method) ────────────────────────────────────
    print("Training DILP (Differentiable ILP V2)...")
    dilp_agent = DILPAgent(lr=5e-3, value_lr=1e-3, gamma=0.99,
                           entropy_coeff=0.05, num_rules_per_action=6,
                           batch_size=8)
    results['DILP'] = train_agent(
        dilp_agent, 'DILP', args.episodes, args.train_grid,
        args.eval_interval, args.eval_episodes, seed
    )
    
    # Reset seeds for fair comparison
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    
    # ─── Agent 2: NLRL (Fuzzy Logic Baseline) ─────────────────────────
    print("Training NLRL (Fuzzy Logic Baseline)...")
    nlrl_agent = NLRLAgent(lr=5e-3, value_lr=1e-3, gamma=0.99,
                           entropy_coeff=0.05, num_rules_per_action=6,
                           batch_size=8)
    results['NLRL'] = train_agent(
        nlrl_agent, 'NLRL', args.episodes, args.train_grid,
        args.eval_interval, args.eval_episodes, seed
    )
    
    # Reset seeds for fair comparison
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    
    # ─── Agent 2: MLP Policy Gradient (Ablation) ──────────────────────
    print("Training MLP-PG (MLP + REINFORCE)...")
    mlp_agent = MLPAgent(input_dim=NUM_PREDICATES, lr=1e-3, gamma=0.99,
                         entropy_coeff=0.02, hidden_dim=128)
    results['MLP-PG'] = train_agent(
        mlp_agent, 'MLP-PG', args.episodes, args.train_grid,
        args.eval_interval, args.eval_episodes, seed
    )
    
    # Reset seeds
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    
    # ─── Agent 3: DQN (Standard Baseline) ─────────────────────────────
    print("Training DQN...")
    dqn_agent = DQNAgent(input_dim=NUM_PREDICATES, lr=1e-3, gamma=0.99,
                         epsilon_start=1.0, epsilon_end=0.01,
                         epsilon_decay=0.997, hidden_dim=128)
    results['DQN'] = train_agent(
        dqn_agent, 'DQN', args.episodes, args.train_grid,
        args.eval_interval, args.eval_episodes, seed
    )
    
    # ─── Agent 4: PPO (SOTA Baseline) ──────────────────────────────────
    print("Training PPO...")
    ppo_agent = PPOAgent(input_dim=NUM_PREDICATES, lr=1e-3, gamma=0.99,
                         clip_ratio=0.2, hidden_dim=128)
    results['PPO'] = train_agent(
        ppo_agent, 'PPO', args.episodes, args.train_grid,
        args.eval_interval, args.eval_episodes, seed
    )
    
    # ─── Generalization Test ──────────────────────────────────────────
    print("Testing generalization on larger grids...")
    gen_results = {}
    for grid_size in [args.train_grid, 12, 16]:
        gen_results[grid_size] = {}
        for agent, name in [(dilp_agent, 'DILP'), (nlrl_agent, 'NLRL'), (ppo_agent, 'PPO'), (mlp_agent, 'MLP-PG'), (dqn_agent, 'DQN')]:
            eval_res = evaluate_agent(agent, grid_size, num_episodes=50, seed_offset=99999)
            
            fidelity_str = ""
            if name in ['DILP', 'NLRL'] and hasattr(agent, 'compute_fidelity'):
                # Temporary env for fidelity
                fid_env = KeyDoorEnv(grid_size=grid_size, seed=99999)
                fidelity = agent.compute_fidelity(fid_env, num_episodes=50)
                eval_res['fidelity'] = fidelity
                fidelity_str = f" | Fidelity: {fidelity*100:5.1f}%"
                
            gen_results[grid_size][name] = eval_res
            print(f"  Grid {grid_size}x{grid_size} | {name:8s} | "
                  f"Reward: {eval_res['mean_reward']:7.2f} ± {eval_res['std_reward']:4.2f} | "
                  f"Success: {eval_res['success_rate']*100:5.1f}%{fidelity_str}")
    
    results['generalization'] = gen_results
    
    # ─── Extract DILP Rules ───────────────────────────────────────────
    print("\n" + "─"*50)
    print("LEARNED FOL RULES (DILP V2)")
    print("─"*50)
    rules = dilp_agent.extract_rules(threshold=0.3)
    if rules:
        for rule_str, conf in rules[:16]:
            print(f"  [{conf:.3f}] {rule_str}")
    else:
        print("  No significant rules found (model may need more training)")
    
    results['rules'] = [(r, float(c)) for r, c in rules]
    
    # ─── Model Size Comparison ────────────────────────────────────────
    print(f"\nModel sizes:")
    print(f"  DILP policy:  {dilp_agent.policy.get_num_params()} parameters")
    print(f"  DILP value:   {sum(p.numel() for p in dilp_agent.value_net.parameters())} parameters")
    print(f"  NLRL policy:  {nlrl_agent.policy.get_num_params()} parameters")
    print(f"  NLRL value:   {sum(p.numel() for p in nlrl_agent.value_net.parameters())} parameters")
    print(f"  PPO:          {ppo_agent.network.get_num_params()} parameters")
    print(f"  MLP-PG:       {mlp_agent.policy.get_num_params()} parameters")
    print(f"  DQN:          {dqn_agent.q_network.get_num_params()} parameters")
    
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════════

def smooth(values, window=50):
    """Apply moving average smoothing."""
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode='valid')


def plot_learning_curves(all_results, output_dir):
    """Plot learning curves across multiple seeds."""
    
    agent_names = ['DILP', 'NLRL', 'PPO', 'MLP-PG', 'DQN']
    colors = {'DILP': '#2ecc71', 'NLRL': '#f1c40f', 'PPO': '#9b59b6', 'MLP-PG': '#3498db', 'DQN': '#e74c3c'}
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # ─── Plot 1: Evaluation Reward ──────────────────────────────────────
    ax = axes[0]
    for name in agent_names:
        # Gather eval rewards across seeds
        all_eval_rewards = []
        eval_episodes = None
        for seed_result in all_results:
            if name in seed_result:
                all_eval_rewards.append(seed_result[name]['eval_rewards'])
                eval_episodes = seed_result[name]['eval_episodes']
        
        if not all_eval_rewards or eval_episodes is None:
            continue
        
        # Align lengths
        min_len = min(len(r) for r in all_eval_rewards)
        all_eval_rewards = [r[:min_len] for r in all_eval_rewards]
        eval_episodes = eval_episodes[:min_len]
        
        mean_rewards = np.mean(all_eval_rewards, axis=0)
        std_rewards = np.std(all_eval_rewards, axis=0)
        
        ax.plot(eval_episodes, mean_rewards, label=name, color=colors[name], linewidth=2)
        ax.fill_between(eval_episodes,
                        mean_rewards - std_rewards,
                        mean_rewards + std_rewards,
                        alpha=0.2, color=colors[name])
    
    ax.set_xlabel('Training Episodes', fontsize=12)
    ax.set_ylabel('Mean Evaluation Reward', fontsize=12)
    ax.set_title('Learning Curves: Reward', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # ─── Plot 2: Success Rate ──────────────────────────────────────────
    ax = axes[1]
    for name in agent_names:
        all_success_rates = []
        eval_episodes = None
        for seed_result in all_results:
            if name in seed_result:
                all_success_rates.append(seed_result[name]['eval_success_rates'])
                eval_episodes = seed_result[name]['eval_episodes']
        
        if not all_success_rates or eval_episodes is None:
            continue
        
        min_len = min(len(r) for r in all_success_rates)
        all_success_rates = [r[:min_len] for r in all_success_rates]
        eval_episodes = eval_episodes[:min_len]
        
        mean_sr = np.mean(all_success_rates, axis=0) * 100
        std_sr = np.std(all_success_rates, axis=0) * 100
        
        ax.plot(eval_episodes, mean_sr, label=name, color=colors[name], linewidth=2)
        ax.fill_between(eval_episodes,
                        np.clip(mean_sr - std_sr, 0, 100),
                        np.clip(mean_sr + std_sr, 0, 100),
                        alpha=0.2, color=colors[name])
    
    ax.set_xlabel('Training Episodes', fontsize=12)
    ax.set_ylabel('Success Rate (%)', fontsize=12)
    ax.set_title('Learning Curves: Success Rate', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-5, 105)
    
    plt.tight_layout()
    path = os.path.join(output_dir, 'learning_curves.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Saved: {path}")


def plot_generalization(all_results, output_dir):
    """Plot generalization performance across grid sizes."""
    
    agent_names = ['DILP', 'NLRL', 'PPO', 'MLP-PG', 'DQN']
    colors = {'DILP': '#2ecc71', 'NLRL': '#f1c40f', 'PPO': '#9b59b6', 'MLP-PG': '#3498db', 'DQN': '#e74c3c'}
    grid_sizes = [8, 12, 16]
    
    # Gather generalization data across seeds
    gen_data = {name: {gs: {'rewards': [], 'successes': []} for gs in grid_sizes}
                for name in agent_names}
    
    for seed_result in all_results:
        if 'generalization' not in seed_result:
            continue
        gen = seed_result['generalization']
        for gs in grid_sizes:
            if gs in gen:
                for name in agent_names:
                    if name in gen[gs]:
                        gen_data[name][gs]['rewards'].append(gen[gs][name]['mean_reward'])
                        gen_data[name][gs]['successes'].append(gen[gs][name]['success_rate'])
    
    # ─── Plot 1: Reward by Grid Size ─────────────────────────────────
    plt.figure(figsize=(10, 6))
    ax1 = plt.gca()
    x = np.arange(len(grid_sizes))
    width = 0.15  # Decreased width to prevent overlap with 5 agents (5 * 0.15 = 0.75 < 1)
    
    for i, name in enumerate(agent_names):
        means = [np.mean(gen_data[name][gs]['rewards']) if gen_data[name][gs]['rewards'] else 0
                 for gs in grid_sizes]
        stds = [np.std(gen_data[name][gs]['rewards']) if gen_data[name][gs]['rewards'] else 0
                for gs in grid_sizes]
        
        ax1.bar(x + i * width, means, width, label=name,
                      color=colors[name], alpha=0.85, yerr=stds, capsize=4)
    
    ax1.set_xlabel('Grid Size', fontsize=12)
    ax1.set_ylabel('Mean Reward', fontsize=12)
    ax1.set_title('Generalization: Reward', fontsize=14, fontweight='bold')
    ax1.set_xticks(x + 2 * width)  # Centered ticks for 5 bars
    ax1.set_xticklabels([f'{gs}×{gs}' for gs in grid_sizes], fontsize=11)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    path1 = os.path.join(output_dir, 'generalization_reward.png')
    plt.savefig(path1, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path1}")
    
    # ─── Plot 2: Success Rate by Grid Size ───────────────────────────
    plt.figure(figsize=(10, 6))
    ax2 = plt.gca()
    
    for i, name in enumerate(agent_names):
        means = [np.mean(gen_data[name][gs]['successes']) * 100
                 if gen_data[name][gs]['successes'] else 0
                 for gs in grid_sizes]
        stds = [np.std(gen_data[name][gs]['successes']) * 100
                if gen_data[name][gs]['successes'] else 0
                for gs in grid_sizes]
        
        ax2.bar(x + i * width, means, width, label=name,
               color=colors[name], alpha=0.85, yerr=stds, capsize=4)
    
    ax2.set_xlabel('Grid Size', fontsize=12)
    ax2.set_ylabel('Success Rate (%)', fontsize=12)
    ax2.set_title('Generalization: Success Rate', fontsize=14, fontweight='bold')
    ax2.set_xticks(x + 2 * width)  # Centered ticks for 5 bars
    ax2.set_xticklabels([f'{gs}×{gs}' for gs in grid_sizes], fontsize=11)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.set_ylim(0, 105)
    
    plt.tight_layout()
    path2 = os.path.join(output_dir, 'generalization_success.png')
    plt.savefig(path2, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path2}")


def plot_sample_efficiency(all_results, output_dir):
    """
    Plot sample efficiency: episodes to reach 50% and 80% success rate.
    """
    agent_names = ['DILP', 'NLRL', 'PPO', 'MLP-PG', 'DQN']
    colors = {'DILP': '#2ecc71', 'NLRL': '#f1c40f', 'PPO': '#9b59b6', 'MLP-PG': '#3498db', 'DQN': '#e74c3c'}
    thresholds = [0.5, 0.8]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    efficiency_data = {name: {t: [] for t in thresholds} for name in agent_names}
    
    for seed_result in all_results:
        for name in agent_names:
            if name not in seed_result:
                continue
            eval_eps = seed_result[name]['eval_episodes']
            eval_sr = seed_result[name]['eval_success_rates']
            
            for thresh in thresholds:
                reached = False
                for ep, sr in zip(eval_eps, eval_sr):
                    if sr >= thresh:
                        efficiency_data[name][thresh].append(ep)
                        reached = True
                        break
                if not reached:
                    efficiency_data[name][thresh].append(eval_eps[-1] if eval_eps else float('inf'))
    
    # Bar plot
    x = np.arange(len(agent_names))
    width = 0.35
    
    for i, thresh in enumerate(thresholds):
        means = [np.mean(efficiency_data[name][thresh]) for name in agent_names]
        stds = [np.std(efficiency_data[name][thresh]) if len(efficiency_data[name][thresh]) > 1 else 0
                for name in agent_names]
        
        ax.bar(x + i * width, means, width,
               label=f'{int(thresh*100)}% Success',
               color=[colors[n] for n in agent_names],
               alpha=0.6 + 0.3 * i,
               yerr=stds, capsize=4,
               edgecolor='black', linewidth=0.5)
    
    ax.set_xlabel('Agent', fontsize=12)
    ax.set_ylabel('Episodes to Reach Threshold', fontsize=12)
    ax.set_title('Sample Efficiency', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(agent_names, fontsize=11)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    path = os.path.join(output_dir, 'sample_efficiency.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    args = get_args()
    
    # Create output directory
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    # Save console output to a log file inside the output directory
    log_file = os.path.join(output_dir, "experiment.log")
    sys.stdout = Logger(log_file)
    
    print("=" * 70)
    print("  FOL+RL EXPERIMENT: Differentiable ILP vs Standard RL")
    print("=" * 70)
    print(f"\n  Training grid:     {args.train_grid}×{args.train_grid}")
    print(f"  Episodes:          {args.episodes}")
    print(f"  Seeds:             {args.seeds}")
    print(f"  Eval interval:     every {args.eval_interval} episodes")
    print(f"  Eval episodes:     {args.eval_episodes}")
    print(f"  Output directory:  {output_dir}")
    print()
    
    # ─── Run experiment across seeds ────────────────────────────────────
    all_results = []
    seeds = list(range(42, 42 + args.seeds))
    
    for seed in seeds:
        result = run_single_seed(seed, args)
        all_results.append(result)
    
    # ─── Generate plots ────────────────────────────────────────────────
    if not args.no_plot:
        print("\n" + "="*70)
        print("  GENERATING PLOTS")
        print("="*70)
        
        plot_learning_curves(all_results, output_dir)
        plot_generalization(all_results, output_dir)
        plot_sample_efficiency(all_results, output_dir)
    
    # ─── Save raw results ──────────────────────────────────────────────
    # Convert to JSON-serializable format
    serializable = []
    for result in all_results:
        s = {}
        for key, val in result.items():
            if key == 'generalization':
                s[key] = {}
                for gs, agents in val.items():
                    s[key][str(gs)] = {}
                    for agent_name, metrics in agents.items():
                        s[key][str(gs)][agent_name] = {
                            k: float(v) for k, v in metrics.items()
                        }
            elif key == 'rules':
                s[key] = val
            else:
                s[key] = {
                    k: [float(x) for x in v] if isinstance(v, list) else v
                    for k, v in val.items()
                }
        serializable.append(s)
    
    results_path = os.path.join(output_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"\n  Saved raw results: {results_path}")
    
    # ─── Summary ───────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("  EXPERIMENT SUMMARY")
    print("="*70)
    
    # Average final performance across seeds
    for name in ['DILP', 'NLRL', 'PPO', 'MLP-PG', 'DQN']:
        final_rewards = [r[name]['eval_rewards'][-1] for r in all_results if name in r and r[name]['eval_rewards']]
        final_sr = [r[name]['eval_success_rates'][-1] for r in all_results if name in r and r[name]['eval_success_rates']]
        
        if final_rewards:
            print(f"\n  {name}:")
            print(f"    Final Reward:       {np.mean(final_rewards):7.2f} ± {np.std(final_rewards):.2f}")
            print(f"    Final Success Rate: {np.mean(final_sr)*100:5.1f}% ± {np.std(final_sr)*100:.1f}%")
    
    # Generalization summary
    print(f"\n  Generalization (averaged across seeds):")
    for gs in [8, 12, 16]:
        print(f"\n    Grid {gs}×{gs}:")
        for name in ['DILP', 'NLRL', 'PPO', 'MLP-PG', 'DQN']:
            rewards = []
            successes = []
            fidelities = []
            for r in all_results:
                if 'generalization' in r and gs in r['generalization'] and name in r['generalization'][gs]:
                    rewards.append(r['generalization'][gs][name]['mean_reward'])
                    successes.append(r['generalization'][gs][name]['success_rate'])
                    if 'fidelity' in r['generalization'][gs][name]:
                        fidelities.append(r['generalization'][gs][name]['fidelity'])
            if rewards:
                fid_str = f", fidelity={np.mean(fidelities)*100:5.1f}%" if fidelities else ""
                print(f"      {name:8s}: reward={np.mean(rewards):7.2f}, success={np.mean(successes)*100:5.1f}%{fid_str}")
    
    print(f"\n  Results saved to: {output_dir}/")
    print("  Done!\n")


if __name__ == '__main__':
    main()
