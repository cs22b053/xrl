import os
import sys
import numpy as np
import gymnasium as gym
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Door, Goal, Key
from minigrid.minigrid_env import MiniGridEnv

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from key_door_env import NUM_PREDICATES, NUM_ACTIONS, ACTION_DELTAS, PREDICATE_NAMES

class CustomKeyDoorEnv(MiniGridEnv):
    def __init__(self, grid_size=5, max_steps=None, seed=None, shaped_reward=False):
        self.grid_size = grid_size
        self.shaped_reward = shaped_reward
        self._prev_dist = None
        self.step_count = 0
        
        mission_space = MissionSpace(mission_func=lambda: "get key, open door, reach goal")
        
        super().__init__(
            mission_space=mission_space,
            grid_size=grid_size + 2,
            max_steps=max_steps or (grid_size * grid_size * 2),
            see_through_walls=True
        )

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)
        
        self.key_obj = Key('yellow')
        self.door_obj = Door('yellow', is_locked=True)
        self.goal_obj = Goal()
        
        self.key_pos = self.place_obj(self.key_obj)
        self.door_pos = self.place_obj(self.door_obj)
        self.goal_pos = self.place_obj(self.goal_obj)
        
        self.place_agent()
        
        self.has_key = False
        self.door_open = False
        
        self._prev_dist = self._manhattan(self.agent_pos, self._current_target())

    def _manhattan(self, pos1, pos2):
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

    def _current_target(self):
        if not self.has_key:
            return self.key_pos
        elif not self.door_open:
            return self.door_pos
        else:
            return self.goal_pos

    def step(self, action):
        """
        Intercept the absolute 4-way direction action and translate it to 
        native MiniGrid physics steps (turn, forward, pickup, toggle).
        """
        assert 0 <= action < NUM_ACTIONS
        
        # Mapping RL action to Target Direction:
        # RL actions: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT
        # MiniGrid Dirs: 0=RIGHT, 1=DOWN, 2=LEFT, 3=UP
        target_dir = {0: 3, 1: 1, 2: 2, 3: 0}[action]
        
        # 1. Turn to face the target direction natively
        while self.agent_dir != target_dir:
            diff = (target_dir - self.agent_dir) % 4
            if diff == 1:
                super().step(self.actions.right)
            else:
                super().step(self.actions.left)
                
        # 2. Interact with the environment natively
        fwd_cell = self.grid.get(*self.front_pos)
        
        reward = -0.1
        
        if fwd_cell is not None:
            if fwd_cell.type == 'key' and not self.has_key:
                # Pick up using Native Gym mechanics
                super().step(self.actions.pickup)
                # Move forward onto the cell to match KeyDoorEnv semantics
                super().step(self.actions.forward)
                self.has_key = True
                reward = 2.0
            elif fwd_cell.type == 'door' and not self.door_open:
                if self.has_key:
                    # Toggle using Native Gym mechanics (unlocks because carrying matching key)
                    super().step(self.actions.toggle)
                    # Move forward onto the door cell
                    super().step(self.actions.forward)
                    self.door_open = True
                    reward = 2.0
                else:
                    # Bump into locked door
                    super().step(self.actions.forward)
            else:
                # Normal forward step
                super().step(self.actions.forward)
        else:
            # Normal forward step into empty space
            super().step(self.actions.forward)
            
        # 3. Check Success and calculate custom rewards
        done = False
        if self.door_open and self.agent_pos == self.goal_pos:
            reward = 10.0
            done = True
            
        if self.shaped_reward and not done:
            curr_dist = self._manhattan(self.agent_pos, self._current_target())
            shaping = 0.2 * (self._prev_dist - curr_dist)
            reward += shaping
            self._prev_dist = curr_dist
            
        self.step_count += 1
        if self.step_count >= self.max_steps:
            done = True
            
        info = {
            'has_key': self.has_key,
            'door_open': self.door_open,
            'success': self.door_open and self.agent_pos == self.goal_pos
        }
        
        obs = self._get_predicate_obs()
        return obs, reward, done, False, info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.step_count = 0
        self.has_key = False
        self.door_open = False
        self._prev_dist = self._manhattan(self.agent_pos, self._current_target())
        obs = self._get_predicate_obs()
        return obs, {}

    def _get_predicate_obs(self):
        preds = np.zeros(NUM_PREDICATES, dtype=np.float32)
        
        ar, ac = self.agent_pos[1] - 1, self.agent_pos[0] - 1
        kr, kc = self.key_pos[1] - 1, self.key_pos[0] - 1
        dr, dc_door = self.door_pos[1] - 1, self.door_pos[0] - 1
        gr, gc = self.goal_pos[1] - 1, self.goal_pos[0] - 1
        
        preds[0] = float(self.has_key)
        preds[1] = float(self.door_open)
        
        if not self.has_key:
            preds[2] = float(kr < ar)
            preds[3] = float(kr > ar)
            preds[4] = float(kc > ac)
            preds[5] = float(kc < ac)
            
        preds[6] = float(dr < ar)
        preds[7] = float(dr > ar)
        preds[8] = float(dc_door > ac)
        preds[9] = float(dc_door < ac)
        
        preds[10] = float(gr < ar)
        preds[11] = float(gr > ar)
        preds[12] = float(gc > ac)
        preds[13] = float(gc < ac)
        
        preds[14] = float(ar == 0)
        preds[15] = float(ar == self.grid_size - 1)
        preds[16] = float(ac == self.grid_size - 1)
        preds[17] = float(ac == 0)
        
        preds[18] = float(not self.has_key and ar == kr and ac == kc) if not self.has_key else 0.0
        preds[19] = float(ar == dr and ac == dc_door)
        preds[20] = float(ar == gr and ac == gc)
        
        return preds

    def get_raw_obs(self):
        gs = float(self.grid_size - 1) if self.grid_size > 1 else 1.0
        ar, ac = self.agent_pos[1] - 1, self.agent_pos[0] - 1
        kr, kc = self.key_pos[1] - 1, self.key_pos[0] - 1
        dr, dc_door = self.door_pos[1] - 1, self.door_pos[0] - 1
        gr, gc = self.goal_pos[1] - 1, self.goal_pos[0] - 1
        
        obs = np.array([
            ar / gs,
            ac / gs,
            kr / gs if not self.has_key else -1.0,
            kc / gs if not self.has_key else -1.0,
            dr / gs,
            dc_door / gs,
            gr / gs,
            gc / gs,
            float(self.has_key),
            float(self.door_open),
        ], dtype=np.float32)
        return obs

class MiniGridWrapper:
    def __init__(self, grid_size=5, max_steps=None, seed=None, shaped_reward=False):
        self.env = CustomKeyDoorEnv(grid_size, max_steps, seed, shaped_reward)
        self.seed_val = seed
        
    def reset(self):
        obs, _ = self.env.reset(seed=self.seed_val)
        return obs
        
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, (terminated or truncated), info
        
    def render(self):
        self.env.render()
        
    def get_raw_obs(self):
        return self.env.get_raw_obs()

if __name__ == '__main__':
    # Quick verification
    print("Testing MiniGridWrapper Native Physics...")
    env = MiniGridWrapper(grid_size=5, seed=42)
    obs = env.reset()
    
    print("Running random steps...")
    for step in range(10):
        action = np.random.randint(4)
        obs, reward, done, info = env.step(action)
        print(f"Step {step+1}: action={ACTION_DELTAS[action]}, dir={env.env.agent_dir}, pos={env.env.agent_pos}")
        if done:
            break
