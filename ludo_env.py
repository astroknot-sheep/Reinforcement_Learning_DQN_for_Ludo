"""
Ludo Game Environment for Reinforcement Learning
=================================================

This module implements a complete Ludo game environment following the OpenAI Gym interface.
The environment supports 2-4 players and includes all standard Ludo rules.

Game Rules:
-----------
1. Each player has 4 tokens that start in their home base
2. Roll a 6 to bring a token out of home
3. Move tokens clockwise around the board
4. Land on opponent's token to send it back home
5. First player to get all 4 tokens to the finish wins
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import List, Tuple, Dict, Optional
import copy


class LudoEnv(gym.Env):
    """
    Ludo Game Environment
    
    State Space:
    -----------
    - 4 players × 4 tokens × position (0-56) = 64 values
    - Current player (1 value)
    - Dice value (1 value)
    Total: 66 dimensional state vector
    
    Action Space:
    ------------
    - 4 discrete actions (one for each token)
    - Invalid actions are masked
    
    Rewards:
    --------
    - Move token: +1
    - Bring token out of home: +10
    - Capture opponent token: +20
    - Token reaches finish: +50
    - Win game: +100
    - Invalid move: -10
    """
    
    metadata = {'render_modes': ['human', 'rgb_array']}
    
    # Board constants
    BOARD_SIZE = 52  # Main track positions
    HOME_POSITIONS = -1  # Tokens in home
    FINISH_POSITIONS = 57  # Tokens in finish area
    HOME_STRETCH_LENGTH = 5  # Length of home stretch
    
    def __init__(self, n_players: int = 4, render_mode: Optional[str] = None):
        """
        Initialize Ludo environment
        
        Args:
            n_players: Number of players (2-4)
            render_mode: Rendering mode ('human' or 'rgb_array')
        """
        super(LudoEnv, self).__init__()
        
        assert 2 <= n_players <= 4, "Number of players must be between 2 and 4"
        
        self.n_players = n_players
        self.render_mode = render_mode
        self.n_tokens = 4  # Each player has 4 tokens
        
        # Define action and observation space
        self.action_space = spaces.Discrete(self.n_tokens)
        
        # State: [player_positions (n_players * n_tokens), current_player, dice_value]
        state_size = self.n_players * self.n_tokens + 2
        self.observation_space = spaces.Box(
            low=-1, 
            high=self.BOARD_SIZE + self.HOME_STRETCH_LENGTH,
            shape=(state_size,),
            dtype=np.float32
        )
        
        # Starting positions for each player on the main track
        self.start_positions = [0, 13, 26, 39][:n_players]
        
        # Home stretch entry positions for each player
        self.home_stretch_entry = [50, 11, 24, 37][:n_players]
        
        self.reset()
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        """
        Reset the environment to initial state
        
        Returns:
            state: Initial state
            info: Additional information
        """
        super().reset(seed=seed)
        
        # Initialize all tokens in home (-1)
        self.positions = np.full((self.n_players, self.n_tokens), self.HOME_POSITIONS, dtype=np.int32)
        
        # Track which tokens are in finish area
        self.finished = np.zeros((self.n_players, self.n_tokens), dtype=bool)
        
        # Track tokens in home stretch (separate from main board)
        self.home_stretch_positions = np.full((self.n_players, self.n_tokens), -1, dtype=np.int32)
        
        # Game state
        self.current_player = 0
        self.dice_value = 0
        self.consecutive_sixes = 0
        self.done = False
        self.winner = None
        
        # Roll initial dice
        self.dice_value = self._roll_dice()
        
        return self._get_state(), self._get_info()
    
    def _roll_dice(self) -> int:
        """Roll a 6-sided dice"""
        return np.random.randint(1, 7)
    
    def _get_state(self) -> np.ndarray:
        """
        Get current state representation
        
        State encoding:
        - Positions: -1 (home), 0-51 (board), 52-56 (home stretch), 57 (finished)
        """
        # Flatten positions and combine with home stretch
        state_positions = []
        for player in range(self.n_players):
            for token in range(self.n_tokens):
                if self.finished[player, token]:
                    state_positions.append(self.FINISH_POSITIONS)
                elif self.home_stretch_positions[player, token] >= 0:
                    # In home stretch
                    state_positions.append(self.BOARD_SIZE + self.home_stretch_positions[player, token])
                else:
                    state_positions.append(self.positions[player, token])
        
        state = np.array(state_positions + [self.current_player, self.dice_value], dtype=np.float32)
        return state
    
    def _get_info(self) -> dict:
        """Get additional information about the current state"""
        return {
            'current_player': self.current_player,
            'dice_value': self.dice_value,
            'valid_actions': self._get_valid_actions(),
            'winner': self.winner,
            'positions': self.positions.copy(),
            'finished': self.finished.copy()
        }
    
    def _get_valid_actions(self) -> List[int]:
        """
        Get list of valid actions (tokens that can be moved)
        
        Rules:
        - Need a 6 to bring token out of home
        - Can only move tokens that won't exceed finish
        - Must have at least one valid move
        """
        valid_actions = []
        player = self.current_player
        dice = self.dice_value
        
        for token in range(self.n_tokens):
            if self._is_valid_move(player, token, dice):
                valid_actions.append(token)
        
        return valid_actions
    
    def _is_valid_move(self, player: int, token: int, dice: int) -> bool:
        """Check if a move is valid for a specific token"""
        # Token already finished
        if self.finished[player, token]:
            return False
        
        # Token in home - need a 6 to come out
        if self.positions[player, token] == self.HOME_POSITIONS:
            return dice == 6
        
        # Token in home stretch
        if self.home_stretch_positions[player, token] >= 0:
            new_pos = self.home_stretch_positions[player, token] + dice
            return new_pos <= self.HOME_STRETCH_LENGTH
        
        # Token on main board
        # Check if move would take token to home stretch or beyond
        current_pos = self.positions[player, token]
        steps_to_entry = self._steps_to_home_stretch_entry(player, current_pos)
        
        if steps_to_entry < dice:
            # Would enter home stretch
            home_stretch_steps = dice - steps_to_entry
            return home_stretch_steps <= self.HOME_STRETCH_LENGTH
        
        return True
    
    def _steps_to_home_stretch_entry(self, player: int, position: int) -> int:
        """Calculate steps needed to reach home stretch entry"""
        entry = self.home_stretch_entry[player]
        
        if position <= entry:
            return entry - position
        else:
            return (self.BOARD_SIZE - position) + entry
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        Execute one step in the environment
        
        Args:
            action: Token index to move (0-3)
            
        Returns:
            state: New state
            reward: Reward for this action
            terminated: Whether episode ended
            truncated: Whether episode was truncated
            info: Additional information
        """
        if self.done:
            return self._get_state(), 0.0, True, False, self._get_info()
        
        player = self.current_player
        token = action
        reward = 0.0
        
        # Check if action is valid
        if action not in self._get_valid_actions():
            reward = -10.0  # Penalty for invalid move
            # Skip turn
            self._next_player()
            return self._get_state(), reward, self.done, False, self._get_info()
        
        # Execute move
        old_pos = self.positions[player, token]
        capture_occurred = False
        
        if old_pos == self.HOME_POSITIONS:
            # Bring token out of home
            self.positions[player, token] = self.start_positions[player]
            reward += 10.0  # Reward for bringing token out
        else:
            # Move token
            new_position, entered_home_stretch = self._move_token(player, token, self.dice_value)
            
            if entered_home_stretch:
                reward += 5.0  # Reward for entering home stretch
            else:
                # Check for capture on main board
                capture_occurred = self._check_capture(player, new_position, token)
                if capture_occurred:
                    reward += 20.0  # Reward for capturing opponent
            
            reward += 1.0  # Basic reward for moving
            
            # Check if token finished
            if self.finished[player, token]:
                reward += 50.0  # Big reward for finishing a token
                
                # Check if player won
                if np.all(self.finished[player]):
                    reward += 100.0  # Win bonus
                    self.done = True
                    self.winner = player
        
        # Determine next turn
        if self.dice_value == 6:
            self.consecutive_sixes += 1
            # If 3 sixes in a row, skip turn
            if self.consecutive_sixes >= 3:
                self.consecutive_sixes = 0
                self._next_player()
            else:
                # Roll again
                self.dice_value = self._roll_dice()
        else:
            self.consecutive_sixes = 0
            self._next_player()
        
        return self._get_state(), reward, self.done, False, self._get_info()
    
    def _move_token(self, player: int, token: int, steps: int) -> Tuple[int, bool]:
        """
        Move a token by specified steps
        
        Returns:
            new_position: New position of token
            entered_home_stretch: Whether token entered home stretch
        """
        entered_home_stretch = False
        
        # Check if token is in home stretch
        if self.home_stretch_positions[player, token] >= 0:
            new_stretch_pos = self.home_stretch_positions[player, token] + steps
            if new_stretch_pos == self.HOME_STRETCH_LENGTH:
                # Token finished
                self.finished[player, token] = True
                self.home_stretch_positions[player, token] = -1
            else:
                self.home_stretch_positions[player, token] = new_stretch_pos
            return -1, False
        
        # Token on main board
        current_pos = self.positions[player, token]
        steps_to_entry = self._steps_to_home_stretch_entry(player, current_pos)
        
        if steps > steps_to_entry:
            # Enter home stretch
            home_stretch_steps = steps - steps_to_entry
            if home_stretch_steps == self.HOME_STRETCH_LENGTH:
                # Directly finish
                self.finished[player, token] = True
            else:
                self.home_stretch_positions[player, token] = home_stretch_steps
                self.positions[player, token] = -1  # Remove from main board
            entered_home_stretch = True
            return -1, entered_home_stretch
        else:
            # Stay on main board
            new_pos = (current_pos + steps) % self.BOARD_SIZE
            self.positions[player, token] = new_pos
            return new_pos, False
    
    def _check_capture(self, player: int, position: int, moving_token: int) -> bool:
        """
        Check if landing on position captures an opponent token
        
        Returns:
            True if capture occurred
        """
        # Safe zones (starting positions)
        if position in self.start_positions:
            return False
        
        captured = False
        for opp_player in range(self.n_players):
            if opp_player == player:
                continue
            
            for opp_token in range(self.n_tokens):
                if (self.positions[opp_player, opp_token] == position and 
                    not self.finished[opp_player, opp_token]):
                    # Capture opponent token
                    self.positions[opp_player, opp_token] = self.HOME_POSITIONS
                    captured = True
        
        return captured
    
    def _next_player(self):
        """Move to next player and roll dice"""
        self.current_player = (self.current_player + 1) % self.n_players
        self.dice_value = self._roll_dice()
    
    def render(self):
        """Render the current game state"""
        if self.render_mode == "human":
            print("\n" + "="*50)
            print(f"Current Player: {self.current_player}")
            print(f"Dice Value: {self.dice_value}")
            print(f"Consecutive Sixes: {self.consecutive_sixes}")
            print("="*50)
            
            for player in range(self.n_players):
                print(f"\nPlayer {player}:")
                for token in range(self.n_tokens):
                    if self.finished[player, token]:
                        status = "FINISHED"
                    elif self.home_stretch_positions[player, token] >= 0:
                        status = f"Home Stretch: {self.home_stretch_positions[player, token]}"
                    elif self.positions[player, token] == self.HOME_POSITIONS:
                        status = "HOME"
                    else:
                        status = f"Position: {self.positions[player, token]}"
                    print(f"  Token {token}: {status}")
            
            if self.done:
                print(f"\n{'='*50}")
                print(f"GAME OVER! Winner: Player {self.winner}")
                print(f"{'='*50}")
    
    def get_valid_action_mask(self) -> np.ndarray:
        """
        Get binary mask of valid actions
        
        Returns:
            Array of shape (n_tokens,) with 1 for valid actions, 0 for invalid
        """
        mask = np.zeros(self.n_tokens, dtype=np.float32)
        valid_actions = self._get_valid_actions()
        mask[valid_actions] = 1.0
        return mask
    
    def clone(self):
        """Create a deep copy of the environment"""
        return copy.deepcopy(self)
