"""
DQN Agent Implementation
========================

Mathematical Framework:
----------------------

1. Q-Learning Objective:
   Minimize: L(θ) = E[(y - Q(s,a;θ))²]
   Where: y = r + γ max_a' Q(s',a';θ⁻)
   
   θ: current network parameters
   θ⁻: target network parameters (updated slowly)

2. Gradient Descent Update:
   θ ← θ - α ∇_θ L(θ)
   
   ∇_θ L(θ) = E[(Q(s,a;θ) - y) ∇_θ Q(s,a;θ)]

3. Key Improvements Implemented:

   a) Fixed Q-Targets:
      - Target network θ⁻ updated every C steps
      - Reduces moving target problem
      - Stabilizes training
   
   b) Double DQN:
      - Use online network to select action: a* = argmax Q(s',a;θ)
      - Use target network to evaluate: y = r + γ Q(s',a*;θ⁻)
      - Reduces overestimation bias
   
   c) Dueling Architecture:
      - Q(s,a) = V(s) + A(s,a) - mean(A(s,a))
      - Better learning of state values
   
   d) Prioritized Experience Replay:
      - Sample important transitions more frequently
      - Correct bias with importance sampling
   
   e) ε-greedy Exploration:
      - a = argmax Q(s,a) with prob 1-ε
      - a ~ Uniform(actions) with prob ε
      - ε decays over time

4. Bellman Optimality Equation:
   Q*(s,a) = E[r + γ max_a' Q*(s',a') | s,a]
   
   DQN approximates Q* through iterative updates.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple, Optional, Dict
import copy

from dqn_network import DQN, DuelingDQN, NoisyDuelingDQN
from replay_buffer import ReplayBuffer, PrioritizedReplayBuffer, MultiStepBuffer


class DQNAgent:
    """
    Deep Q-Network Agent with multiple improvements
    
    Features:
    - Double DQN (reduces overestimation)
    - Dueling architecture (better value learning)
    - Prioritized experience replay (better sampling)
    - Multi-step returns (faster learning)
    - Target network (stable training)
    """
    
    def __init__(
        self,
        state_size: int,
        action_size: int,
        device: torch.device,
        config: Optional[Dict] = None
    ):
        """
        Initialize DQN Agent
        
        Args:
            state_size: Dimension of state space
            action_size: Number of possible actions
            device: Torch device (cuda/cpu)
            config: Configuration dictionary
        """
        self.state_size = state_size
        self.action_size = action_size
        self.device = device
        
        # Default configuration
        default_config = {
            'learning_rate': 1e-4,
            'gamma': 0.99,  # Discount factor
            'epsilon_start': 1.0,
            'epsilon_end': 0.01,
            'epsilon_decay': 0.995,
            'target_update_freq': 1000,  # Steps between target updates
            'buffer_size': 100000,
            'batch_size': 64,
            'use_double_dqn': True,
            'use_dueling': True,
            'use_prioritized_replay': False,
            'use_multi_step': False,
            'n_steps': 3,
            'use_noisy_nets': False,
            'gradient_clip': 10.0,
            'hidden_sizes': (256, 256, 128)
        }
        
        self.config = {**default_config, **(config or {})}
        
        # Extract config values
        self.gamma = self.config['gamma']
        self.epsilon = self.config['epsilon_start']
        self.epsilon_end = self.config['epsilon_end']
        self.epsilon_decay = self.config['epsilon_decay']
        self.target_update_freq = self.config['target_update_freq']
        self.batch_size = self.config['batch_size']
        self.use_double_dqn = self.config['use_double_dqn']
        self.gradient_clip = self.config['gradient_clip']
        
        # Initialize networks
        self._initialize_networks()
        
        # Initialize replay buffer
        self._initialize_buffer()
        
        # Training statistics
        self.steps = 0
        self.episodes = 0
        self.losses = []
        self.q_values = []
    
    def _initialize_networks(self):
        """Initialize Q-network and target network"""
        network_class = self._get_network_class()
        
        if self.config['use_noisy_nets']:
            self.q_network = NoisyDuelingDQN(
                self.state_size, 
                self.action_size
            ).to(self.device)
        elif self.config['use_dueling']:
            self.q_network = DuelingDQN(
                self.state_size,
                self.action_size
            ).to(self.device)
        else:
            self.q_network = DQN(
                self.state_size,
                self.action_size,
                self.config['hidden_sizes']
            ).to(self.device)
        
        # Target network (frozen copy)
        self.target_network = copy.deepcopy(self.q_network)
        self.target_network.eval()
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.q_network.parameters(),
            lr=self.config['learning_rate']
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=10000,
            gamma=0.95
        )
    
    def _get_network_class(self):
        """Determine which network class to use"""
        if self.config['use_noisy_nets']:
            return NoisyDuelingDQN
        elif self.config['use_dueling']:
            return DuelingDQN
        else:
            return DQN
    
    def _initialize_buffer(self):
        """Initialize experience replay buffer"""
        if self.config['use_prioritized_replay']:
            self.buffer = PrioritizedReplayBuffer(
                self.config['buffer_size'],
                self.state_size,
                self.device
            )
        elif self.config['use_multi_step']:
            self.buffer = MultiStepBuffer(
                self.config['buffer_size'],
                self.state_size,
                self.device,
                n_steps=self.config['n_steps'],
                gamma=self.gamma
            )
        else:
            self.buffer = ReplayBuffer(
                self.config['buffer_size'],
                self.state_size,
                self.device
            )
    
    def select_action(self, state: np.ndarray, valid_actions: np.ndarray, 
                     training: bool = True) -> int:
        """
        Select action using ε-greedy policy
        
        Mathematical formulation:
        π(a|s) = {
            1 - ε + ε/|A|  if a = argmax Q(s,a)
            ε/|A|          otherwise
        }
        
        Args:
            state: Current state
            valid_actions: Binary mask of valid actions
            training: Whether in training mode
            
        Returns:
            Selected action
        """
        # For noisy networks, no epsilon needed
        if self.config['use_noisy_nets']:
            return self._select_action_greedy(state, valid_actions)
        
        # ε-greedy exploration
        if training and np.random.random() < self.epsilon:
            # Random action from valid actions
            valid_indices = np.where(valid_actions > 0)[0]
            if len(valid_indices) == 0:
                return 0  # Fallback
            return np.random.choice(valid_indices)
        else:
            return self._select_action_greedy(state, valid_actions)
    
    def _select_action_greedy(self, state: np.ndarray, 
                             valid_actions: np.ndarray) -> int:
        """
        Select action greedily: a* = argmax_a Q(s,a)
        with masking for invalid actions
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor).cpu().numpy()[0]
            
            # Mask invalid actions
            masked_q = np.where(valid_actions > 0, q_values, -np.inf)
            
            # Store Q-values for monitoring
            if valid_actions.sum() > 0:
                self.q_values.append(masked_q[masked_q > -np.inf].max())
            
            return int(np.argmax(masked_q))
    
    def train_step(self) -> Optional[float]:
        """
        Perform one training step
        
        Mathematical process:
        1. Sample batch from replay buffer
        2. Compute current Q-values: Q(s,a;θ)
        3. Compute targets:
           - Standard DQN: y = r + γ max_a' Q(s',a';θ⁻)
           - Double DQN: y = r + γ Q(s', argmax_a' Q(s',a';θ); θ⁻)
        4. Compute loss: L = (y - Q(s,a;θ))²
        5. Update parameters: θ ← θ - α ∇_θ L
        
        Returns:
            Loss value or None if not enough samples
        """
        if len(self.buffer) < self.batch_size:
            return None
        
        # Sample batch
        if self.config['use_prioritized_replay']:
            states, actions, rewards, next_states, dones, masks, indices, weights = \
                self.buffer.sample(self.batch_size)
        else:
            states, actions, rewards, next_states, dones, masks = \
                self.buffer.sample(self.batch_size)
            weights = torch.ones(self.batch_size).to(self.device)
            indices = None
        
        # Compute current Q values
        # Q(s,a;θ)
        current_q_values = self.q_network(states)
        current_q = current_q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Compute next Q values
        with torch.no_grad():
            if self.use_double_dqn:
                # Double DQN: use online network to select, target network to evaluate
                # a* = argmax_a Q(s',a;θ)
                next_actions = self.q_network(next_states)
                # Mask invalid actions
                next_actions = torch.where(
                    masks > 0,
                    next_actions,
                    torch.tensor(-np.inf).to(self.device)
                )
                next_actions = next_actions.argmax(1).unsqueeze(1)
                
                # y = r + γ Q(s',a*;θ⁻)
                next_q_values = self.target_network(next_states)
                next_q = next_q_values.gather(1, next_actions).squeeze(1)
            else:
                # Standard DQN: y = r + γ max_a Q(s',a;θ⁻)
                next_q_values = self.target_network(next_states)
                # Mask invalid actions
                next_q_values = torch.where(
                    masks > 0,
                    next_q_values,
                    torch.tensor(-np.inf).to(self.device)
                )
                next_q = next_q_values.max(1)[0]
            
            # Compute target: y = r + γ(1-done) max Q(s',a)
            target_q = rewards + (1 - dones) * self.gamma * next_q
        
        # Compute loss with importance sampling weights
        # L = E[w_i * (Q(s,a) - y)²]
        td_errors = target_q - current_q
        loss = (weights * td_errors.pow(2)).mean()
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping for stability
        # Prevents exploding gradients
        if self.gradient_clip:
            torch.nn.utils.clip_grad_norm_(
                self.q_network.parameters(),
                self.gradient_clip
            )
        
        self.optimizer.step()
        self.scheduler.step()
        
        # Update priorities in replay buffer
        if self.config['use_prioritized_replay']:
            priorities = td_errors.abs().cpu().detach().numpy() + 1e-6
            self.buffer.update_priorities(indices, priorities)
        
        # Update target network
        self.steps += 1
        if self.steps % self.target_update_freq == 0:
            self.update_target_network()
        
        # Decay epsilon
        if not self.config['use_noisy_nets']:
            self.epsilon = max(
                self.epsilon_end,
                self.epsilon * self.epsilon_decay
            )
        
        # Reset noise in noisy networks
        if self.config['use_noisy_nets']:
            self.q_network.reset_noise()
            self.target_network.reset_noise()
        
        # Store loss
        self.losses.append(loss.item())
        
        return loss.item()
    
    def update_target_network(self):
        """
        Update target network parameters
        
        Hard update: θ⁻ ← θ
        
        Alternative (soft update):
        θ⁻ ← τθ + (1-τ)θ⁻  where τ << 1
        
        Hard updates are simpler and work well in practice.
        """
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def store_transition(self, state: np.ndarray, action: int, reward: float,
                        next_state: np.ndarray, done: bool, mask: np.ndarray):
        """Store transition in replay buffer"""
        self.buffer.add(state, action, reward, next_state, done, mask)
    
    def save(self, filepath: str):
        """Save model checkpoint"""
        checkpoint = {
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'epsilon': self.epsilon,
            'steps': self.steps,
            'episodes': self.episodes,
            'config': self.config
        }
        torch.save(checkpoint, filepath)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath: str):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.scheduler.load_state_dict(checkpoint['scheduler'])
        self.epsilon = checkpoint['epsilon']
        self.steps = checkpoint['steps']
        self.episodes = checkpoint['episodes']
        print(f"Model loaded from {filepath}")
    
    def get_stats(self) -> Dict:
        """Get training statistics"""
        stats = {
            'steps': self.steps,
            'episodes': self.episodes,
            'epsilon': self.epsilon,
            'buffer_size': len(self.buffer),
            'avg_loss': np.mean(self.losses[-100:]) if self.losses else 0,
            'avg_q_value': np.mean(self.q_values[-100:]) if self.q_values else 0,
        }
        return stats
