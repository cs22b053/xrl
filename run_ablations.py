import os
import argparse
import numpy as np
import json
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'grid_world'))
from minigrid_env import MiniGridWrapper as KeyDoorEnv
from key_door_env import NUM_PREDICATES
from dilp_agent import DILPAgent
from run_experiment_std import train_agent

def plot_ablation_curves(all_results, output_dir):
    """Plot learning curves for all ablation configurations."""
    plt.figure(figsize=(10, 6))
    
    # Extract config names directly from the first seed's results
    config_names = list(all_results[0].keys())
    
    # Define distinct colors and markers
    colors = ['#2ecc71', '#e74c3c', '#3498db', '#f39c12', '#9b59b6', '#34495e']
    
    for idx, name in enumerate(config_names):
        rewards = []
        for r in all_results:
            if name in r and 'eval_rewards' in r[name]:
                rewards.append(r[name]['eval_rewards'])
                
        if not rewards:
            continue
            
        rewards = np.array(rewards)
        mean = rewards.mean(axis=0)
        std = rewards.std(axis=0)
        steps = np.array(all_results[0][name]['eval_episodes'])[:len(mean)]
        
        plt.plot(steps, mean, label=name, color=colors[idx % len(colors)], linewidth=2.5)
        plt.fill_between(steps, mean - std, mean + std, color=colors[idx % len(colors)], alpha=0.15)
        
    plt.title('Ablation Study: Reward Shaping and Rule Capacity', fontsize=14, fontweight='bold')
    plt.xlabel('Training Episodes', fontsize=12)
    plt.ylabel('Evaluation Reward', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(loc='lower right', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'ablations.png'), dpi=300, bbox_inches='tight')
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='DILP Ablation Study')
    parser.add_argument('--episodes', type=int, default=10000, help='Episodes per config')
    parser.add_argument('--seeds', type=int, default=3, help='Number of random seeds')
    parser.add_argument('--train-grid', type=int, default=8, help='Grid size')
    parser.add_argument('--eval-interval', type=int, default=50)
    parser.add_argument('--eval-episodes', type=int, default=20)
    parser.add_argument('--output-dir', type=str, default='results_ablations')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    ablations = [
        {'name': 'DILP (Base)', 'shaped': True, 'rules': 6},
        {'name': 'DILP (No Shaping)', 'shaped': False, 'rules': 6},
        {'name': 'DILP (Rules=2)', 'shaped': True, 'rules': 2},
        {'name': 'DILP (Rules=10)', 'shaped': True, 'rules': 10}
    ]
    
    all_results = []
    
    for seed in range(args.seeds):
        print(f"\n{'='*50}")
        print(f" RUNNING SEED {seed + 1}/{args.seeds}")
        print(f"{'='*50}")
        
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        seed_results = {}
        
        for config in ablations:
            print(f"\n--- Training {config['name']} ---")
            agent = DILPAgent(
                lr=5e-3, value_lr=1e-3, gamma=0.99, entropy_coeff=0.05,
                num_rules_per_action=config['rules'], batch_size=8
            )
            
            # Note: train_agent creates its own KeyDoorEnv instance internally
            # We override the shaped_reward flag dynamically inside train_agent via monkey patching or custom env creation
            # Since train_agent explicitly instantiates KeyDoorEnv(grid_size=train_grid, seed=...), 
            # we must temporarily replace KeyDoorEnv's default behavior, or just pass a factory.
            # A cleaner way without changing train_agent is modifying the class default temporarily.
            
            original_init = KeyDoorEnv.__init__
            def patched_init(self, grid_size=5, max_steps=None, seed=None, shaped_reward=False):
                original_init(self, grid_size=grid_size, max_steps=max_steps, seed=seed, shaped_reward=config['shaped'])
            
            KeyDoorEnv.__init__ = patched_init
            
            try:
                res = train_agent(
                    agent, config['name'], args.episodes, args.train_grid,
                    args.eval_interval, args.eval_episodes, seed
                )
                seed_results[config['name']] = res
            finally:
                KeyDoorEnv.__init__ = original_init
                
        all_results.append(seed_results)
        
    print("\nGenerating Ablation Plot...")
    plot_ablation_curves(all_results, args.output_dir)
    print(f"Saved to {args.output_dir}/ablations.png")
    
    # Save raw data
    with open(os.path.join(args.output_dir, 'ablation_results.json'), 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        import copy
        json_results = copy.deepcopy(all_results)
        for seed_dict in json_results:
            for conf_name in seed_dict:
                for key in seed_dict[conf_name]:
                    if isinstance(seed_dict[conf_name][key], (np.ndarray, list)):
                        seed_dict[conf_name][key] = [float(x) for x in seed_dict[conf_name][key]]
        json.dump(json_results, f, indent=2)

if __name__ == '__main__':
    main()
