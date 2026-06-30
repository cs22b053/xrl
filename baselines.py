"""
Baseline RL Agents: MLP (REINFORCE) and DQN

These baselines use standard neural network architectures (MLPs) to represent
policies/value functions. They serve as comparisons to show the advantage of
the Differentiable ILP approach in terms of:
    1. Sample efficiency
    2. Generalization across grid sizes
    3. Interpretability (they produce none)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
from collections import deque

from key_door_env import NUM_PREDICATES, NUM_ACTIONS


# ═══════════════════════════════════════════════════════════════════════════════
# MLP Policy Gradient (REINFORCE) Baseline
# ═══════════════════════════════════════════════════════════════════════════════

class MLPPolicy(nn.Module):
    """Standard MLP policy network."""
    
    def __init__(self, input_dim=NUM_PREDICATES, num_actions=NUM_ACTIONS,
                 hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )
    
    def forward(self, x):
        logits = self.net(x)
        probs = F.softmax(logits, dim=-1)
        # Prevent log(0)
        probs = probs + 1e-8
        probs = probs / probs.sum(dim=-1, keepdim=True)
        return probs
    
    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())


class MLPAgent:
    """
    MLP policy trained with REINFORCE.
    
    Same training algorithm as DILPAgent, but with a standard MLP instead of
    differentiable logic. This isolates the effect of the function approximator.
    
    Args:
        input_dim: Dimension of state observation
        lr: Learning rate
        gamma: Discount factor
        entropy_coeff: Entropy bonus coefficient
        hidden_dim: MLP hidden layer size
    """
    
    def __init__(self, input_dim=NUM_PREDICATES, lr=1e-3, gamma=0.99,
                 entropy_coeff=0.02, hidden_dim=128):
        self.policy = MLPPolicy(input_dim=input_dim, hidden_dim=hidden_dim)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.gamma = gamma
        self.entropy_coeff = entropy_coeff
        
        self.baseline = 0.0
        self.baseline_decay = 0.99
    
    def select_action(self, state):
        """Sample action from policy."""
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            probs = self.policy(state_t)
        dist = torch.distributions.Categorical(probs)
        return dist.sample().item()
    
    def select_action_greedy(self, state):
        """Select best action deterministically."""
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            probs = self.policy(state_t)
        return probs.argmax(dim=-1).item()
    
    def train_episode(self, env):
        """
        Collect one episode and update policy using REINFORCE.
        Identical algorithm to DILPAgent.train_episode().
        """
        states, actions, rewards = [], [], []
        state = env.reset()
        done = False
        
        while not done:
            states.append(state)
            action = self.select_action(state)
            actions.append(action)
            state, reward, done, info = env.step(action)
            rewards.append(reward)
        
        total_reward = sum(rewards)
        success = info.get('success', False)
        episode_length = len(rewards)
        
        # Compute returns
        returns = []
        G = 0.0
        for r in reversed(rewards):
            G = r + self.gamma * G
            returns.insert(0, G)
        returns = torch.FloatTensor(returns)
        
        # Baseline
        ep_return = returns[0].item()
        self.baseline = self.baseline_decay * self.baseline + (1 - self.baseline_decay) * ep_return
        
        advantages = returns - self.baseline
        if len(advantages) > 1:
            adv_std = advantages.std()
            if adv_std > 1e-8:
                advantages = (advantages - advantages.mean()) / adv_std
        
        # Policy gradient
        states_t = torch.FloatTensor(np.array(states))
        actions_t = torch.LongTensor(actions)
        
        probs = self.policy(states_t)
        dist = torch.distributions.Categorical(probs)
        log_probs = dist.log_prob(actions_t)
        entropy = dist.entropy().mean()
        
        policy_loss = -(log_probs * advantages.detach()).mean()
        loss = policy_loss - self.entropy_coeff * entropy
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        return total_reward, success, episode_length


# ═══════════════════════════════════════════════════════════════════════════════
# DQN Baseline
# ═══════════════════════════════════════════════════════════════════════════════

class QNetwork(nn.Module):
    """Q-value network (outputs Q-values, not probabilities)."""
    
    def __init__(self, input_dim=NUM_PREDICATES, num_actions=NUM_ACTIONS,
                 hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )
    
    def forward(self, x):
        return self.net(x)
    
    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())


class ReplayBuffer:
    """Simple circular replay buffer for DQN."""
    
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )
    
    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """
    Standard DQN agent with replay buffer and target network.
    
    Args:
        input_dim: Dimension of state observation
        lr: Learning rate
        gamma: Discount factor
        epsilon_start: Initial exploration rate
        epsilon_end: Minimum exploration rate
        epsilon_decay: Decay rate per episode
        buffer_size: Replay buffer capacity
        batch_size: Training batch size
        target_update_freq: Episodes between target network updates
        hidden_dim: Q-network hidden layer size
    """
    
    def __init__(self, input_dim=NUM_PREDICATES, lr=1e-3, gamma=0.99,
                 epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995,
                 buffer_size=10000, batch_size=64, target_update_freq=50,
                 hidden_dim=128):
        self.q_network = QNetwork(input_dim=input_dim, hidden_dim=hidden_dim)
        self.target_network = QNetwork(input_dim=input_dim, hidden_dim=hidden_dim)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)
        
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.num_actions = NUM_ACTIONS
        self.episode_count = 0
    
    def select_action(self, state):
        """Epsilon-greedy action selection."""
        if random.random() < self.epsilon:
            return random.randint(0, self.num_actions - 1)
        
        with torch.no_grad():
            q_values = self.q_network(torch.FloatTensor(state).unsqueeze(0))
        return q_values.argmax(dim=-1).item()
    
    def select_action_greedy(self, state):
        """Greedy action selection (for evaluation)."""
        with torch.no_grad():
            q_values = self.q_network(torch.FloatTensor(state).unsqueeze(0))
        return q_values.argmax(dim=-1).item()
    
    def _update_q(self):
        """One step of Q-learning update from replay buffer."""
        if len(self.buffer) < self.batch_size:
            return
        
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        
        states_t = torch.FloatTensor(states)
        actions_t = torch.LongTensor(actions)
        rewards_t = torch.FloatTensor(rewards)
        next_states_t = torch.FloatTensor(next_states)
        dones_t = torch.FloatTensor(dones)
        
        # Current Q-values for chosen actions
        q_values = self.q_network(states_t)
        q_selected = q_values.gather(1, actions_t.unsqueeze(1)).squeeze(1)
        
        # Target Q-values (using target network)
        with torch.no_grad():
            next_q = self.target_network(next_states_t).max(dim=1).values
            target_q = rewards_t + self.gamma * next_q * (1.0 - dones_t)
        
        # Huber loss (smoother than MSE)
        loss = F.smooth_l1_loss(q_selected, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()
    
    def train_episode(self, env):
        """
        Run one episode with epsilon-greedy exploration and DQN updates.
        """
        state = env.reset()
        total_reward = 0.0
        done = False
        step_count = 0
        
        while not done:
            action = self.select_action(state)
            next_state, reward, done, info = env.step(action)
            
            self.buffer.push(state, action, reward, next_state, float(done))
            
            # Update Q-network every step
            self._update_q()
            
            state = next_state
            total_reward += reward
            step_count += 1
        
        success = info.get('success', False)
        
        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        
        # Update target network periodically
        self.episode_count += 1
        if self.episode_count % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        return total_reward, success, step_count


if __name__ == '__main__':
    from key_door_env import KeyDoorEnv
    
    # Quick test for both baselines
    for AgentClass, name in [(MLPAgent, "MLP-PG"), (DQNAgent, "DQN")]:
        agent = AgentClass()
        env = KeyDoorEnv(grid_size=5, seed=42)
        
        if hasattr(agent, 'policy'):
            print(f"{name} parameters: {agent.policy.get_num_params()}")
        else:
            print(f"{name} parameters: {agent.q_network.get_num_params()}")
        
        for ep in range(3):
            reward, success, length = agent.train_episode(env)
            print(f"  {name} Episode {ep+1}: reward={reward:.2f}, success={success}, steps={length}")
        print()
