"""
Experience Replay Buffer
========================

Mathematical Foundation:
-----------------------

Experience Replay addresses two key problems in online RL:

1. Correlation in sequential samples:
   - Online learning from consecutive states creates strong correlations
   - This violates the i.i.d. assumption needed for SGD
   - Solution: Store experiences and sample randomly

2. Inefficient use of experience:
   - Each experience is used once then discarded
   - Solution: Reuse experiences multiple times

Algorithm:
----------
1. Store experiences (s, a, r, s', done) in buffer D
2. When buffer is full, overwrite oldest experiences
3. Sample random minibatch B ~ D for training
4. This breaks temporal correlations and improves sample efficiency

Prioritized Experience Replay (PER):
-----------------------------------
Mathematical formulation:

P(i) = (p_i)^α / Σ_k (p_k)^α

Where:
- p_i: priority of transition i (typically TD error)
- α: controls how much prioritization is used (0 = uniform, 1 = full prioritization)

Importance Sampling Weight:
w_i = (1 / (N * P(i)))^β

Where:
- N: buffer size
- β: importance sampling exponent (anneals from β_0 to 1)

This corrects for bias introduced by non-uniform sampling.
"""

import numpy as np
import torch
from typing import Tuple, List, Optional
from collections import deque
import random


class ReplayBuffer:
    """
    Standard Experience Replay Buffer
    
    Stores transitions and samples uniformly for training.
    Time complexity: O(1) for add, O(batch_size) for sample
    Space complexity: O(capacity)
    """
    
    def __init__(self, capacity: int, state_size: int, device: torch.device):
        """
        Initialize replay buffer
        
        Args:
            capacity: Maximum number of transitions to store
            state_size: Dimension of state space
            device: Device to store tensors on
        """
        self.capacity = capacity
        self.state_size = state_size
        self.device = device
        self.position = 0
        self.size = 0
        
        # Preallocate memory for efficiency
        self.states = np.zeros((capacity, state_size), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_size), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.masks = np.zeros((capacity, 4), dtype=np.float32)  # Action masks for Ludo
    
    def add(self, state: np.ndarray, action: int, reward: float, 
            next_state: np.ndarray, done: bool, mask: np.ndarray):
        """
        Add a transition to the buffer
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode ended
            mask: Valid action mask
        """
        self.states[self.position] = state
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_states[self.position] = next_state
        self.dones[self.position] = float(done)
        self.masks[self.position] = mask
        
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """
        Sample a random batch of transitions
        
        Mathematical justification:
        By sampling uniformly, we approximate the expectation:
        E_{(s,a,r,s')~D}[L(θ)] ≈ 1/B Σ L_i(θ)
        
        This breaks temporal correlations and stabilizes training.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones, masks)
        """
        # Sample random indices
        indices = np.random.randint(0, self.size, size=batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(self.states[indices]).to(self.device)
        actions = torch.LongTensor(self.actions[indices]).to(self.device)
        rewards = torch.FloatTensor(self.rewards[indices]).to(self.device)
        next_states = torch.FloatTensor(self.next_states[indices]).to(self.device)
        dones = torch.FloatTensor(self.dones[indices]).to(self.device)
        masks = torch.FloatTensor(self.masks[indices]).to(self.device)
        
        return states, actions, rewards, next_states, dones, masks
    
    def __len__(self) -> int:
        """Return current size of buffer"""
        return self.size


class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay (PER)
    
    Mathematical Foundation:
    -----------------------
    Samples transitions with probability proportional to their TD error.
    
    Priority: p_i = |δ_i| + ε
    Where δ_i = r + γ max Q(s',a') - Q(s,a) is the TD error
    
    Sampling probability: P(i) = (p_i)^α / Σ_k (p_k)^α
    
    Importance sampling weight: w_i = (N * P(i))^(-β)
    
    This addresses two issues:
    1. Loss of diversity (corrected by α < 1)
    2. Bias in updates (corrected by importance sampling weights)
    """
    
    def __init__(self, capacity: int, state_size: int, device: torch.device,
                 alpha: float = 0.6, beta_start: float = 0.4, beta_frames: int = 100000):
        """
        Initialize prioritized replay buffer
        
        Args:
            capacity: Maximum buffer size
            state_size: State dimension
            device: Torch device
            alpha: Prioritization exponent (0 = uniform, 1 = full prioritization)
            beta_start: Initial importance sampling exponent
            beta_frames: Number of frames to anneal beta to 1.0
        """
        self.capacity = capacity
        self.state_size = state_size
        self.device = device
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.frame = 1
        self.position = 0
        self.size = 0
        
        # Storage
        self.states = np.zeros((capacity, state_size), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_size), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.masks = np.zeros((capacity, 4), dtype=np.float32)
        
        # Priority storage using sum tree for efficient sampling
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.max_priority = 1.0
    
    def add(self, state: np.ndarray, action: int, reward: float,
            next_state: np.ndarray, done: bool, mask: np.ndarray):
        """
        Add transition with maximum priority
        
        New transitions are given max priority to ensure they're sampled
        at least once before their priority is updated.
        """
        self.states[self.position] = state
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_states[self.position] = next_state
        self.dones[self.position] = float(done)
        self.masks[self.position] = mask
        
        # New experiences get maximum priority
        self.priorities[self.position] = self.max_priority
        
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """
        Sample batch according to priorities
        
        Mathematical process:
        1. Compute sampling probabilities: P(i) ∝ (p_i)^α
        2. Sample indices according to P
        3. Compute importance weights: w_i = (N * P(i))^(-β)
        4. Normalize weights by max weight for stability
        
        Returns:
            (states, actions, rewards, next_states, dones, masks, indices, weights)
        """
        # Get current priorities
        priorities = self.priorities[:self.size]
        
        # Compute sampling probabilities
        # P(i) = (p_i)^α / Σ_k (p_k)^α
        probs = priorities ** self.alpha
        probs = probs / probs.sum()
        
        # Sample indices according to priorities
        indices = np.random.choice(self.size, batch_size, p=probs, replace=False)
        
        # Compute importance sampling weights
        # β anneals from β_start to 1.0
        beta = min(1.0, self.beta_start + self.frame * (1.0 - self.beta_start) / self.beta_frames)
        self.frame += 1
        
        # w_i = (N * P(i))^(-β)
        weights = (self.size * probs[indices]) ** (-beta)
        # Normalize by max weight for stability
        weights = weights / weights.max()
        
        # Get transitions
        states = torch.FloatTensor(self.states[indices]).to(self.device)
        actions = torch.LongTensor(self.actions[indices]).to(self.device)
        rewards = torch.FloatTensor(self.rewards[indices]).to(self.device)
        next_states = torch.FloatTensor(self.next_states[indices]).to(self.device)
        dones = torch.FloatTensor(self.dones[indices]).to(self.device)
        masks = torch.FloatTensor(self.masks[indices]).to(self.device)
        weights = torch.FloatTensor(weights).to(self.device)
        
        return states, actions, rewards, next_states, dones, masks, indices, weights
    
    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray):
        """
        Update priorities based on TD errors
        
        Args:
            indices: Indices of transitions to update
            priorities: New priority values (typically |TD error| + ε)
        """
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority
            self.max_priority = max(self.max_priority, priority)
    
    def __len__(self) -> int:
        return self.size


class MultiStepBuffer:
    """
    Multi-step Learning Buffer
    
    Mathematical Foundation:
    -----------------------
    Instead of 1-step TD target: r_t + γ max Q(s_{t+1}, a)
    
    Use n-step return: Σ_{k=0}^{n-1} γ^k r_{t+k} + γ^n max Q(s_{t+n}, a)
    
    Benefits:
    1. Faster propagation of rewards
    2. Better credit assignment
    3. Reduced bias (at cost of increased variance)
    
    Trade-off controlled by n:
    - n=1: Lower variance, higher bias (standard TD)
    - n=∞: Higher variance, no bias (Monte Carlo)
    - n=3-5: Good practical compromise
    """
    
    def __init__(self, capacity: int, state_size: int, device: torch.device,
                 n_steps: int = 3, gamma: float = 0.99):
        """
        Initialize multi-step buffer
        
        Args:
            capacity: Maximum buffer size
            state_size: State dimension
            device: Torch device
            n_steps: Number of steps for n-step return
            gamma: Discount factor
        """
        self.capacity = capacity
        self.state_size = state_size
        self.device = device
        self.n_steps = n_steps
        self.gamma = gamma
        
        # Main buffer
        self.buffer = ReplayBuffer(capacity, state_size, device)
        
        # Temporary buffer for accumulating n-step returns
        self.n_step_buffer = deque(maxlen=n_steps)
    
    def add(self, state: np.ndarray, action: int, reward: float,
            next_state: np.ndarray, done: bool, mask: np.ndarray):
        """
        Add transition and compute n-step return
        
        Computes: R_t^n = Σ_{k=0}^{n-1} γ^k r_{t+k}
        """
        self.n_step_buffer.append((state, action, reward, next_state, done, mask))
        
        # Only add to main buffer when we have n steps
        if len(self.n_step_buffer) < self.n_steps:
            return
        
        # Compute n-step return
        n_step_return = 0.0
        for i, (_, _, r, _, d, _) in enumerate(self.n_step_buffer):
            n_step_return += (self.gamma ** i) * r
            if d:
                break
        
        # Get first and last states
        first_state, first_action, _, _, _, first_mask = self.n_step_buffer[0]
        _, _, _, last_next_state, last_done, _ = self.n_step_buffer[-1]
        
        # Add to main buffer
        self.buffer.add(first_state, first_action, n_step_return,
                       last_next_state, last_done, first_mask)
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """Sample from buffer (delegates to underlying buffer)"""
        return self.buffer.sample(batch_size)
    
    def __len__(self) -> int:
        return len(self.buffer)
