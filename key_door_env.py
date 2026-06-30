"""
Key-Door-Goal GridWorld Environment

A relational grid environment designed to demonstrate the advantage of 
First-Order Logic (FOL) representations in Reinforcement Learning.

Task: Agent must collect a Key, then open a Door, then reach the Goal.
The optimal policy is naturally expressible as FOL rules:
    move_toward(key)  :- ¬has_key
    move_toward(door) :- has_key, ¬door_open
    move_toward(goal) :- door_open

State representation uses relational predicates (directional relations,
status flags) which are invariant to grid size — enabling generalization.
"""

import numpy as np

# ─── Constants ──────────────────────────────────────────────────────────────────

ACTION_NAMES = ['UP', 'DOWN', 'LEFT', 'RIGHT']
NUM_ACTIONS = len(ACTION_NAMES)

PREDICATE_NAMES = [
    # Status predicates
    'has_key',          # 0:  Agent has collected the key
    'door_open',        # 1:  Door has been opened
    # Key directional predicates (relative to agent)
    'key_north',        # 2:  Key is above agent
    'key_south',        # 3:  Key is below agent
    'key_east',         # 4:  Key is to the right of agent
    'key_west',         # 5:  Key is to the left of agent
    # Door directional predicates
    'door_north',       # 6:  Door is above agent
    'door_south',       # 7:  Door is below agent
    'door_east',        # 8:  Door is to the right of agent
    'door_west',        # 9:  Door is to the left of agent
    # Goal directional predicates
    'goal_north',       # 10: Goal is above agent
    'goal_south',       # 11: Goal is below agent
    'goal_east',        # 12: Goal is to the right of agent
    'goal_west',        # 13: Goal is to the left of agent
    # Wall predicates (boundaries)
    'wall_north',       # 14: Agent is at top edge
    'wall_south',       # 15: Agent is at bottom edge
    'wall_east',        # 16: Agent is at right edge
    'wall_west',        # 17: Agent is at left edge
    # Proximity predicates
    'key_here',         # 18: Key is at agent's position (transient)
    'door_here',        # 19: Agent is at door position
    'goal_here',        # 20: Agent is at goal position
]
NUM_PREDICATES = len(PREDICATE_NAMES)  # 21

# Movement deltas: UP=(-1,0), DOWN=(+1,0), LEFT=(0,-1), RIGHT=(0,+1)
ACTION_DELTAS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


class KeyDoorEnv:
    """
    Key-Door-Goal GridWorld.
    
    The agent navigates a grid to:
    1. Pick up a Key (step on it)
    2. Open a Door (step on it while holding key)
    3. Reach the Goal (step on it after door is open)
    
    Observations are relational predicates that generalize across grid sizes.
    
    Args:
        grid_size: Size of the square grid (default: 5)
        max_steps: Maximum steps per episode (default: grid_size^2 * 2)
        seed: Random seed for reproducibility (default: None)
    """
    
    def __init__(self, grid_size=5, max_steps=None, seed=None, shaped_reward=False):
        self.grid_size = grid_size
        self.max_steps = max_steps if max_steps else grid_size * grid_size * 2
        self.shaped_reward = shaped_reward
        self.rng = np.random.RandomState(seed)
        self.reset()
    
    def _manhattan(self, pos1, pos2):
        """Manhattan distance between two positions."""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])
    
    def _current_target(self):
        """Return the current sub-goal position based on task phase."""
        if not self.has_key:
            return self.key_pos
        elif not self.door_open:
            return self.door_pos
        else:
            return self.goal_pos
    
    def reset(self):
        """Reset environment with random non-overlapping positions."""
        # Generate 4 unique positions for agent, key, door, goal
        positions = set()
        while len(positions) < 4:
            pos = (self.rng.randint(self.grid_size), self.rng.randint(self.grid_size))
            positions.add(pos)
        positions = list(positions)
        
        self.agent_pos = list(positions[0])
        self.key_pos = list(positions[1])
        self.door_pos = list(positions[2])
        self.goal_pos = list(positions[3])
        
        self.has_key = False
        self.door_open = False
        self.steps = 0
        self.done = False
        
        # Track previous distance for shaping reward
        self._prev_dist = self._manhattan(self.agent_pos, self._current_target())
        
        return self._get_predicate_obs()
    
    def step(self, action):
        """
        Take one step in the environment.
        
        Args:
            action: Integer in [0, 3] for UP, DOWN, LEFT, RIGHT
            
        Returns:
            obs: Predicate observation vector
            reward: Scalar reward
            done: Whether episode is finished
            info: Additional information dict
        """
        assert not self.done, "Episode is done. Call reset()."
        assert 0 <= action < NUM_ACTIONS, f"Invalid action: {action}"
        
        dr, dc = ACTION_DELTAS[action]
        new_r = self.agent_pos[0] + dr
        new_c = self.agent_pos[1] + dc
        
        reward = -0.1  # Step penalty to encourage efficiency
        
        # Check boundary collision
        if 0 <= new_r < self.grid_size and 0 <= new_c < self.grid_size:
            self.agent_pos = [new_r, new_c]
        # If hitting wall, agent stays put (still gets step penalty)
        
        # ─── Interaction checks ─────────────────────────────────────────
        
        # Pick up key
        if not self.has_key and self.agent_pos == self.key_pos:
            self.has_key = True
            reward = 2.0
        
        # Open door (requires key)
        if self.has_key and not self.door_open and self.agent_pos == self.door_pos:
            self.door_open = True
            reward = 2.0
        
        # Reach goal (requires open door)
        if self.door_open and self.agent_pos == self.goal_pos:
            reward = 10.0
            self.done = True
        
        # ─── Distance-based reward shaping ──────────────────────────────
        # Small reward for moving closer to current sub-goal
        if self.shaped_reward and not self.done:
            curr_dist = self._manhattan(self.agent_pos, self._current_target())
            shaping = 0.2 * (self._prev_dist - curr_dist)  # +0.2 for closer, -0.2 for farther
            reward += shaping
            self._prev_dist = curr_dist
        
        # Check step limit
        self.steps += 1
        if self.steps >= self.max_steps:
            self.done = True
        
        info = {
            'has_key': self.has_key,
            'door_open': self.door_open,
            'success': self.door_open and self.agent_pos == self.goal_pos,
        }
        
        return self._get_predicate_obs(), reward, self.done, info
    
    def _get_predicate_obs(self):
        """
        Compute relational predicate observation vector.
        
        Returns binary vector of shape (NUM_PREDICATES,) with values in {0, 1}.
        These predicates are invariant to grid size — the key property
        that enables generalization.
        """
        preds = np.zeros(NUM_PREDICATES, dtype=np.float32)
        ar, ac = self.agent_pos
        
        # ─── Status predicates ──────────────────────────────────────────
        preds[0] = float(self.has_key)
        preds[1] = float(self.door_open)
        
        # ─── Key directional predicates ─────────────────────────────────
        if not self.has_key:
            kr, kc = self.key_pos
            preds[2] = float(kr < ar)   # key_north: key row < agent row
            preds[3] = float(kr > ar)   # key_south
            preds[4] = float(kc > ac)   # key_east:  key col > agent col
            preds[5] = float(kc < ac)   # key_west
        # If key is collected, all key directional predicates stay 0
        
        # ─── Door directional predicates ────────────────────────────────
        dr, dc_door = self.door_pos
        preds[6] = float(dr < ar)   # door_north
        preds[7] = float(dr > ar)   # door_south
        preds[8] = float(dc_door > ac)   # door_east
        preds[9] = float(dc_door < ac)   # door_west
        
        # ─── Goal directional predicates ────────────────────────────────
        gr, gc = self.goal_pos
        preds[10] = float(gr < ar)  # goal_north
        preds[11] = float(gr > ar)  # goal_south
        preds[12] = float(gc > ac)  # goal_east
        preds[13] = float(gc < ac)  # goal_west
        
        # ─── Wall predicates ───────────────────────────────────────────
        preds[14] = float(ar == 0)                     # wall_north (top edge)
        preds[15] = float(ar == self.grid_size - 1)    # wall_south (bottom edge)
        preds[16] = float(ac == self.grid_size - 1)    # wall_east  (right edge)
        preds[17] = float(ac == 0)                     # wall_west  (left edge)
        
        # ─── Proximity predicates ──────────────────────────────────────
        preds[18] = float(not self.has_key and self.agent_pos == self.key_pos)
        preds[19] = float(self.agent_pos == self.door_pos)
        preds[20] = float(self.agent_pos == self.goal_pos)
        
        return preds
    
    def get_raw_obs(self):
        """
        Get raw coordinate-based observation (for DQN baseline).
        
        Returns normalized coordinates + status flags.
        Note: This representation does NOT generalize across grid sizes,
        unlike the predicate representation.
        """
        gs = float(self.grid_size - 1) if self.grid_size > 1 else 1.0
        obs = np.array([
            self.agent_pos[0] / gs,
            self.agent_pos[1] / gs,
            self.key_pos[0] / gs if not self.has_key else -1.0,
            self.key_pos[1] / gs if not self.has_key else -1.0,
            self.door_pos[0] / gs,
            self.door_pos[1] / gs,
            self.goal_pos[0] / gs,
            self.goal_pos[1] / gs,
            float(self.has_key),
            float(self.door_open),
        ], dtype=np.float32)
        return obs
    
    def render(self):
        """Print grid to console."""
        grid = [['·' for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        
        # Place objects (goal first so it can be overwritten)
        grid[self.goal_pos[0]][self.goal_pos[1]] = 'G'
        if not self.door_open:
            grid[self.door_pos[0]][self.door_pos[1]] = 'D'
        else:
            grid[self.door_pos[0]][self.door_pos[1]] = 'd'
        if not self.has_key:
            grid[self.key_pos[0]][self.key_pos[1]] = 'K'
        grid[self.agent_pos[0]][self.agent_pos[1]] = 'A'
        
        border = '+' + '-' * (self.grid_size * 2 + 1) + '+'
        print(border)
        for row in grid:
            print('| ' + ' '.join(row) + ' |')
        print(border)
        print(f"  Key: {'✓' if self.has_key else '✗'}  Door: {'✓' if self.door_open else '✗'}  Steps: {self.steps}/{self.max_steps}")
        print()


# ─── Convenience functions ──────────────────────────────────────────────────────

def make_env(grid_size=5, seed=None):
    """Create a KeyDoorEnv instance."""
    return KeyDoorEnv(grid_size=grid_size, seed=seed)


if __name__ == '__main__':
    # Quick demo
    env = KeyDoorEnv(grid_size=5, seed=42)
    state = env.reset()
    env.render()
    
    print(f"Predicate vector ({NUM_PREDICATES} dims):")
    for i, (name, val) in enumerate(zip(PREDICATE_NAMES, state)):
        if val > 0:
            print(f"  [{i:2d}] {name} = {val:.0f}")
    
    print(f"\nRaw observation ({len(env.get_raw_obs())} dims): {env.get_raw_obs()}")
    
    # Random agent for 10 steps
    print("\n--- Random agent ---")
    for step in range(10):
        action = np.random.randint(NUM_ACTIONS)
        state, reward, done, info = env.step(action)
        print(f"Step {step+1}: {ACTION_NAMES[action]}, reward={reward:.1f}, done={done}")
        if done:
            print(f"  Success: {info['success']}")
            break
