"""
Differentiable Inductive Logic Programming (DILP) Agent — V2

MAJOR CHANGES FROM V1:
  1. Replaced product-based conjunction with attention-weighted scoring
     (gradient-friendly, no vanishing products over 42 atoms)
  2. Added actor-critic with learned value baseline (instead of running avg)
  3. Smarter initialization with rule specialization
  4. Multi-episode batch updates for stable gradients
  5. Curriculum-aware reward shaping (dense rewards for sub-goals)

Architecture:
    State (predicates) → Extend with negations → Attention-weighted rule scoring
    → Soft disjunction (actions) → Softmax → Action probabilities

The key insight: instead of Π_i (1 - α_i·(1-atom_i)) which vanishes over 42 dims,
we use: score = Σ_i α_i · atom_i - Σ_i α_i · (1-atom_i), then sigmoid.
This is a differentiable "soft match" that measures how well the current state
matches the rule body, with clean gradients.

Reference:
    Jiang & Luo, "Neural Logic Reinforcement Learning", ICML 2019
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from key_door_env import NUM_PREDICATES, NUM_ACTIONS, PREDICATE_NAMES, ACTION_NAMES


class DifferentiableILPPolicy(nn.Module):
    """
    Differentiable ILP Policy Network (V2 — gradient-friendly).

    Instead of a fragile product-based conjunction, each rule computes an
    attention-weighted match score against the current predicate state.
    Rules that "match" the state get high activation; others get low.

    For rule r of action a:
        match_r = Σ_i  w+_i · atom_i          (reward for matching predicates)
                - Σ_i  w-_i · (1 - atom_i)    (penalty for mismatching)
        activation_r = sigmoid(sharpness · match_r)

    This is equivalent to soft conjunction when sharpness → ∞, but has
    well-behaved gradients at all times.

    Args:
        num_predicates: Number of input predicates
        num_actions: Number of possible actions
        num_rules_per_action: Number of rules per action
        init_sharpness: Initial sharpness of the sigmoid (annealed up during training)
    """

    def __init__(self, num_predicates=NUM_PREDICATES, num_actions=NUM_ACTIONS,
                 num_rules_per_action=6, init_sharpness=3.0):
        super().__init__()

        self.num_predicates = num_predicates
        self.num_actions = num_actions
        self.num_rules = num_rules_per_action
        self.num_atoms = num_predicates * 2  # predicates + negations

        # ─── Learnable parameters ──────────────────────────────────────

        # Rule attention weights: which atoms each rule attends to
        # Positive weight = "this atom should be TRUE for this rule"
        # Initialized with small random values + structured bias
        self.rule_weights = nn.Parameter(
            self._init_rule_weights(num_actions, num_rules_per_action, self.num_atoms)
        )

        # Rule bias (threshold for activation)
        self.rule_bias = nn.Parameter(
            torch.zeros(num_actions, num_rules_per_action), requires_grad=False
        )

        # Sharpness (controls how "crisp" the rules are, annealed during training)
        self.log_sharpness = nn.Parameter(torch.tensor(float(np.log(init_sharpness))))

        # Action-level bias (allows some actions to be generally preferred)
        self.action_bias = nn.Parameter(torch.zeros(num_actions), requires_grad=False)

    def _init_rule_weights(self, num_actions, num_rules, num_atoms):
        """
        Initialize rule weights with structured bias so each rule starts
        paying attention to DIFFERENT predicates (breaks symmetry).
        """
        weights = torch.randn(num_actions, num_rules, num_atoms) * 0.3

        # Give each rule a slight bias toward specific predicate groups
        # Rule 0-1: bias toward key-related predicates (atoms 0, 2-5, 18)
        # Rule 2-3: bias toward door-related predicates (atoms 1, 6-9, 19)
        # Rule 4-5: bias toward goal-related predicates (atoms 10-13, 20)
        key_atoms = [0, 2, 3, 4, 5, 18]      # has_key, key_dir, key_here
        door_atoms = [1, 6, 7, 8, 9, 19]     # door_open, door_dir, door_here
        goal_atoms = [10, 11, 12, 13, 20]     # goal_dir, goal_here
        # Also their negations (offset by num_predicates=21)
        key_neg = [a + NUM_PREDICATES for a in [0]]   # ¬has_key
        door_neg = [a + NUM_PREDICATES for a in [1]]  # ¬door_open

        for a in range(num_actions):
            if num_rules >= 2:
                for atom_idx in key_atoms + key_neg:
                    weights[a, 0, atom_idx] += 0.5
                    if num_rules >= 2:
                        weights[a, 1, atom_idx] += 0.5
            if num_rules >= 4:
                for atom_idx in door_atoms + door_neg:
                    weights[a, 2, atom_idx] += 0.5
                    if num_rules >= 4:
                        weights[a, 3, atom_idx] += 0.5
            if num_rules >= 6:
                for atom_idx in goal_atoms:
                    weights[a, 4, atom_idx] += 0.5
                    if num_rules >= 6:
                        weights[a, 5, atom_idx] += 0.5

        return weights

    def forward(self, predicates):
        """
        Compute action probabilities from predicate truth values.

        Args:
            predicates: Tensor [batch, num_predicates] with values in [0, 1]

        Returns:
            action_probs: Tensor [batch, num_actions] summing to 1
        """
        # Step 1: Extend predicates with negations → [batch, 2*num_predicates]
        atoms = torch.cat([predicates, 1.0 - predicates], dim=-1)

        # Step 2: Compute attention weights (how much each rule cares about each atom)
        # Use softplus to get non-negative attention, then normalize per rule
        attention = F.softplus(self.rule_weights)  # [A, R, num_atoms]

        # Step 3: Compute match score for each rule
        # match = Σ_i attention_i · (2·atom_i - 1)
        # When atom=1: contributes +attention_i (match)
        # When atom=0: contributes -attention_i (mismatch)
        centered_atoms = 2.0 * atoms - 1.0  # Map [0,1] → [-1,1]
        # centered_atoms: [B, num_atoms]

        # Match score: [B, A, R]
        match_scores = torch.einsum('bi,ari->bar', centered_atoms, attention)
        # match_scores: [B, A, R]

        # Add bias
        match_scores = match_scores + self.rule_bias[None, :, :]

        # Step 4: Soft activation with learnable sharpness
        sharpness = torch.exp(self.log_sharpness).clamp(min=0.5, max=20.0)
        rule_activation = torch.sigmoid(sharpness * match_scores)
        # rule_activation: [B, A, R], each in (0, 1)

        # Step 5: Aggregate rules per action (max-like via LogSumExp)
        # LSE is a smooth approximation to max
        action_scores = torch.logsumexp(rule_activation * 10.0, dim=-1) / 10.0
        # action_scores: [B, A]

        # Add action bias
        action_scores = action_scores + self.action_bias[None, :]

        # Step 6: Softmax → probabilities
        action_probs = F.softmax(action_scores * 5.0, dim=-1)

        # Prevent log(0)
        action_probs = action_probs.clamp(min=1e-8)
        action_probs = action_probs / action_probs.sum(dim=-1, keepdim=True)

        return action_probs

    def extract_rules(self, threshold=0.3, min_confidence=0.1):
        """
        Extract human-readable FOL rules from learned parameters.

        A predicate is "part of the rule body" if its attention weight is
        significantly above the mean (indicating it matters for this rule).
        """
        # Stay in PyTorch to avoid NumPy version issues
        attention = F.softplus(self.rule_weights).detach().cpu()

        rules = []
        for a in range(self.num_actions):
            for r in range(self.num_rules):
                # Find atoms with high attention (important for this rule)
                rule_att = attention[a, r]  # [num_atoms] tensor
                # Mathematically, the neural net match score is proportional to (att_pos - att_neg).
                # This guarantees mutually exclusive predicates are never both extracted.
                net_att = rule_att[:self.num_predicates] - rule_att[self.num_predicates:]
                mean_att = net_att.abs().mean().item()
                std_att = net_att.abs().std().item()
                adaptive_threshold = mean_att + max(0.5 * std_att, threshold)

                body_positive = []
                body_negative = []
                for i in range(self.num_predicates):
                    net_val = net_att[i].item()
                    if net_val > adaptive_threshold:
                        body_positive.append(PREDICATE_NAMES[i])
                    elif net_val < -adaptive_threshold:
                        body_negative.append(f'¬{PREDICATE_NAMES[i]}')

                body = body_positive + body_negative
                if body:
                    confidence = net_att.abs().max().item() - mean_att
                    rule_str = f"{ACTION_NAMES[a]} :- {', '.join(body)}"
                    rules.append((rule_str, float(confidence)))

        rules.sort(key=lambda x: -x[1])
        return rules

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())


class ValueNetwork(nn.Module):
    """Simple value network for actor-critic baseline."""

    def __init__(self, num_predicates=NUM_PREDICATES, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_predicates, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class DILPAgent:
    """
    RL agent using Differentiable ILP Policy with Actor-Critic (V2).

    Key improvements over V1:
    - Actor-critic with learned value function (much lower variance)
    - Multi-episode batch updates (more stable gradients)
    - Entropy annealing (explore early, exploit later)
    - Sharpness annealing (soft rules early, crisp rules later)

    Args:
        lr: Policy learning rate
        value_lr: Value function learning rate
        gamma: Discount factor
        entropy_coeff: Initial entropy bonus coefficient
        num_rules_per_action: Number of FOL rules per action
        batch_size: Number of episodes per update
    """

    def __init__(self, lr=5e-3, value_lr=1e-3, gamma=0.99, entropy_coeff=0.05,
                 num_rules_per_action=6, batch_size=8):
        self.policy = DifferentiableILPPolicy(
            num_rules_per_action=num_rules_per_action
        )
        self.value_net = ValueNetwork()

        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.value_optimizer = torch.optim.Adam(self.value_net.parameters(), lr=value_lr)

        self.gamma = gamma
        self.entropy_coeff = entropy_coeff
        self.batch_size = batch_size

        # Episode buffer for batch updates
        self.episode_buffer = []
        self.episode_count = 0

    def select_action(self, state):
        """Sample action from current policy (stochastic)."""
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            probs = self.policy(state_t)
        dist = torch.distributions.Categorical(probs)
        return dist.sample().item()

    def select_action_greedy(self, state):
        """Select best action from current policy (deterministic)."""
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            probs = self.policy(state_t)
        return probs.argmax(dim=-1).item()

    def train_episode(self, env):
        """
        Collect one episode, buffer it, and update every batch_size episodes.
        """
        # ─── Collect episode ────────────────────────────────────────────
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

        # Buffer the episode
        self.episode_buffer.append((states, actions, rewards))
        self.episode_count += 1

        # ─── Batch update ──────────────────────────────────────────────
        if len(self.episode_buffer) >= self.batch_size:
            self._batch_update()
            self.episode_buffer = []

        return total_reward, success, episode_length

    def _batch_update(self):
        """Update policy and value network using buffered episodes."""

        all_states = []
        all_actions = []
        all_returns = []

        for states, actions, rewards in self.episode_buffer:
            # Compute discounted returns
            returns = []
            G = 0.0
            for r in reversed(rewards):
                G = r + self.gamma * G
                returns.insert(0, G)

            all_states.extend(states)
            all_actions.extend(actions)
            all_returns.extend(returns)

        states_t = torch.FloatTensor(np.array(all_states))
        actions_t = torch.LongTensor(all_actions)
        returns_t = torch.FloatTensor(all_returns)

        # ─── Update value network ──────────────────────────────────────
        values = self.value_net(states_t)
        value_loss = F.mse_loss(values, returns_t)

        self.value_optimizer.zero_grad()
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), max_norm=1.0)
        self.value_optimizer.step()

        # ─── Compute advantages ────────────────────────────────────────
        with torch.no_grad():
            values = self.value_net(states_t)
        advantages = returns_t - values

        # Normalize advantages
        if len(advantages) > 1:
            adv_std = advantages.std()
            if adv_std > 1e-6:
                advantages = (advantages - advantages.mean()) / (adv_std + 1e-8)

        # ─── Update policy ─────────────────────────────────────────────
        probs = self.policy(states_t)
        dist = torch.distributions.Categorical(probs)
        log_probs = dist.log_prob(actions_t)
        entropy = dist.entropy().mean()

        # Anneal entropy coefficient (less exploration over time)
        effective_entropy = self.entropy_coeff * max(0.1, 1.0 - self.episode_count / 5000.0)

        policy_loss = -(log_probs * advantages.detach()).mean()
        loss = policy_loss - effective_entropy * entropy

        self.policy_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
        self.policy_optimizer.step()

    def extract_rules(self, **kwargs):
        """Extract learned FOL rules from the policy."""
        return self.policy.extract_rules(**kwargs)

    def compute_fidelity(self, env, num_episodes=50):
        """
        Quantifies how often the extracted symbolic logic rules exactly match 
        the neural policy's greedy decisions.
        """
        # Use a high threshold to only extract the strictly dominant predicates
        rules = self.extract_rules(threshold=0.6)
        from key_door_env import ACTION_NAMES, PREDICATE_NAMES
        
        structured_rules = []
        for rule_str, conf in rules:
            head, body = rule_str.split(" :- ")
            a_idx = ACTION_NAMES.index(head.strip())
            pos_preds = []
            neg_preds = []
            if body.strip():
                for atom in body.split(","):
                    atom = atom.strip()
                    if atom.startswith("¬"):
                        neg_preds.append(PREDICATE_NAMES.index(atom[1:]))
                    else:
                        pos_preds.append(PREDICATE_NAMES.index(atom))
            structured_rules.append({'action': a_idx, 'pos': pos_preds, 'neg': neg_preds, 'conf': conf})
            
        matches = 0
        total = 0
        
        for _ in range(num_episodes):
            state = env.reset()
            done = False
            while not done:
                neural_action = self.select_action_greedy(state)
                
                action_scores = {a: 0.0 for a in range(self.policy.num_actions)}
                
                for rule in structured_rules:
                    satisfied = True
                    for p in rule['pos']:
                        if state[p] < 0.5:
                            satisfied = False
                            break
                    if satisfied:
                        for p in rule['neg']:
                            if state[p] > 0.5:
                                satisfied = False
                                break
                    if satisfied:
                        action_scores[rule['action']] += rule['conf']
                        
                best_action = -1
                best_score = 0.0
                for a, score in action_scores.items():
                    if score > best_score:
                        best_score = score
                        best_action = a
                        
                if best_action == neural_action:
                    matches += 1
                total += 1
                
                state, _, done, _ = env.step(neural_action)
                
        return (matches / total) if total > 0 else 0.0


if __name__ == '__main__':
    from key_door_env import KeyDoorEnv

    agent = DILPAgent()
    env = KeyDoorEnv(grid_size=5, seed=42)

    print(f"DILP V2 Policy parameters: {agent.policy.get_num_params()}")
    print(f"Value network parameters: {sum(p.numel() for p in agent.value_net.parameters())}")

    for ep in range(20):
        reward, success, length = agent.train_episode(env)
        if (ep + 1) % 5 == 0:
            print(f"Episode {ep+1}: reward={reward:.2f}, success={success}, steps={length}")

    print("\nExtracted rules:")
    rules = agent.extract_rules()
    for rule_str, conf in rules[:8]:
        print(f"  [{conf:.3f}] {rule_str}")
