import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np

class PPONetwork(nn.Module):
    """
    Neural architecture for PPO. Matches the exact capacity (128 hidden dim, 2 layers)
    as the MLP-PG and DQN agents for fair algorithmic comparison.
    """
    def __init__(self, input_dim, num_actions=4, hidden_dim=128):
        super().__init__()
        # Actor network
        self.actor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions)
        )
        # Critic network (Value function)
        self.critic = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        logits = self.actor(x)
        value = self.critic(x)
        return logits, value.squeeze(-1)

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())


class PPOAgent:
    """
    Custom Proximal Policy Optimization (PPO) agent.
    Optimized for perfect compatibility with `run_experiment_std.py`'s 
    single-episode `train_episode(env)` loop.
    """
    def __init__(self, input_dim, num_actions=4, lr=3e-4, gamma=0.99, 
                 clip_ratio=0.2, hidden_dim=128, entropy_coeff=0.02, ppo_epochs=4, batch_size=32):
        
        self.network = PPONetwork(input_dim, num_actions, hidden_dim)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        
        self.gamma = gamma
        self.clip_ratio = clip_ratio
        self.entropy_coeff = entropy_coeff
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.buffer = []

    def select_action(self, state):
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            logits, _ = self.network(state_t)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)
        return action.item(), log_prob.item()

    def select_action_greedy(self, state):
        """Used during evaluation."""
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            logits, _ = self.network(state_t)
        return logits.argmax(dim=-1).item()

    def train_episode(self, env):
        """
        Collects one trajectory and buffers it. Updates PPO when buffer is full.
        """
        states, actions, rewards, log_probs = [], [], [], []
        state = env.reset()
        done = False

        while not done:
            action, log_prob = self.select_action(state)
            next_state, reward, done, info = env.step(action)
            
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            log_probs.append(log_prob)
            
            state = next_state

        total_reward = sum(rewards)
        success = info.get('success', False)
        episode_length = len(rewards)
        
        if episode_length > 0:
            self.buffer.append((states, actions, rewards, log_probs))
            
        if len(self.buffer) >= self.batch_size:
            self._update()
            self.buffer = []

        return total_reward, success, episode_length
        
    def _update(self):
        all_states = []
        all_actions = []
        all_returns = []
        all_advantages = []
        all_log_probs = []
        
        for states, actions, rewards, log_probs in self.buffer:
            states_t = torch.FloatTensor(np.array(states))
            with torch.no_grad():
                _, values = self.network(states_t)
                
            returns = []
            G = 0
            for r in reversed(rewards):
                G = r + self.gamma * G
                returns.insert(0, G)
            returns_t = torch.FloatTensor(returns)
            advantages = returns_t - values
            
            all_states.append(states_t)
            all_actions.append(torch.LongTensor(actions))
            all_returns.append(returns_t)
            all_advantages.append(advantages)
            all_log_probs.append(torch.FloatTensor(log_probs))
            
        states_t = torch.cat(all_states)
        actions_t = torch.cat(all_actions)
        returns_t = torch.cat(all_returns)
        advantages_t = torch.cat(all_advantages)
        old_log_probs_t = torch.cat(all_log_probs)
        
        if len(advantages_t) > 1:
            adv_std = advantages_t.std()
            if adv_std > 1e-8:
                advantages_t = (advantages_t - advantages_t.mean()) / adv_std

        for _ in range(self.ppo_epochs):
            logits, curr_values = self.network(states_t)
            dist = torch.distributions.Categorical(logits=logits)
            curr_log_probs = dist.log_prob(actions_t)
            entropy = dist.entropy().mean()

            ratios = torch.exp(curr_log_probs - old_log_probs_t)
            surr1 = ratios * advantages_t
            surr2 = torch.clamp(ratios, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * advantages_t
            actor_loss = -torch.min(surr1, surr2).mean()

            critic_loss = F.mse_loss(curr_values, returns_t)

            loss = actor_loss + 0.5 * critic_loss - self.entropy_coeff * entropy

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=0.5)
            self.optimizer.step()
