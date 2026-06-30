import os
import sys
import argparse
import numpy as np

# Add NLRL to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'nlrl', 'NLRL'))

# Attempt to handle TF1 compatibility if TF2 is installed
try:
    import tensorflow.compat.v1 as tf
    tf.disable_eager_execution()
except ImportError:
    import tensorflow as tf

from nlrl.NLRL.core.rl import ReinforceLearner
from nlrl.NLRL.core.rules import RLDILP
from nlrl.NLRL.core.keydoor_symbolic import setup_keydoor

def evaluate_agent(agent, grid_size, num_episodes=20):
    man, env = setup_keydoor(grid_size)
    rewards = []
    successes = []
    
    # We must patch the environment into the agent
    agent.env = env
    
    for ep in range(num_episodes):
        state = env.reset()
        done = False
        total_reward = 0
        
        while not done:
            # RLDILP requires state in form of numpy array for NN or atoms for ILP
            action_vec = agent.get_action(state, greedy=True)
            action = env.actions[np.argmax(action_vec)]
            
            reward, done = env.next_step(action)
            total_reward += reward
            state = env._raw_state
            
        rewards.append(total_reward)
        successes.append(1.0 if total_reward > 0 else 0.0)
        
    return np.mean(rewards), np.mean(successes)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=1000)
    args = parser.parse_args()
    
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    
    print("Setting up NLRL KeyDoor Environment...")
    man, env = setup_keydoor(8)
    
    # NLRL Agent initialization
    agent = RLDILP(man, env, state_encoding="atoms")
    
    # NLRL Learner initialization
    learner = ReinforceLearner(agent, env, learning_rate=0.05, critic=None, discounting=0.99,
                               batched=True, steps=args.episodes, name="nlrl_baseline")
    
    print("Training NLRL...")
    learner.train()
    
    print("\nEvaluating NLRL Transferability...")
    for grid_size in [8, 12, 16]:
        reward, success = evaluate_agent(agent, grid_size, num_episodes=50)
        print(f"Grid {grid_size}x{grid_size} | Reward: {reward:.2f} | Success: {success*100:.1f}%")

if __name__ == "__main__":
    main()
