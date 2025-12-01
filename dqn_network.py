"""
Deep Q-Network (DQN) Architecture
==================================

Mathematical Foundation:
-----------------------

1. Q-Learning Update Rule:
   Q(s,a) ← Q(s,a) + α[r + γ max Q(s',a') - Q(s,a)]
   
   Where:
   - s: current state
   - a: action taken
   - r: reward received
   - s': next state
   - α: learning rate
   - γ: discount factor
   
2. DQN Loss Function (Temporal Difference Error):
   L(θ) = E[(r + γ max Q(s',a';θ⁻) - Q(s,a;θ))²]
          
   Where:
   - θ: current network parameters
   - θ⁻: target network parameters (frozen)
   
3. Network Architecture:
   Input Layer → Hidden Layers → Output Layer
   
   - Input: State representation (66 dimensions for Ludo)
   - Hidden: Fully connected layers with ReLU activation
   - Output: Q-values for each action (4 actions for 4 tokens)
   
4. Action Selection (ε-greedy):
   a = argmax Q(s,a;θ)  with probability 1-ε
       random action     with probability ε
       
5. Dueling DQN Architecture:
   Q(s,a) = V(s) + (A(s,a) - mean(A(s,a')))
   
   Where:
   - V(s): State value function
   - A(s,a): Advantage function
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple


class DQN(nn.Module):
    """
    Standard Deep Q-Network
    
    Architecture:
    ------------
    Input(66) → FC(256) → ReLU → FC(256) → ReLU → FC(128) → ReLU → Output(4)
    
    The network learns to approximate Q(s,a) - the expected cumulative reward
    for taking action a in state s and following the optimal policy thereafter.
    """
    
    def __init__(self, state_size: int, action_size: int, hidden_sizes: Tuple[int, ...] = (256, 256, 128)):
        """
        Initialize DQN
        
        Args:
            state_size: Dimension of state space
            action_size: Number of possible actions
            hidden_sizes: Tuple of hidden layer sizes
        """
        super(DQN, self).__init__()
        
        self.state_size = state_size
        self.action_size = action_size
        
        # Build network layers
        layers = []
        input_size = state_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            input_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(input_size, action_size))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights using Xavier initialization
        self._initialize_weights()
    
    def _initialize_weights(self):
        """
        Xavier/Glorot initialization for better convergence
        
        Mathematical basis:
        Var(W) = 2 / (n_in + n_out)
        
        This maintains the variance of activations across layers
        """
        for module in self.network.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0.0)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through network
        
        Args:
            state: Batch of states [batch_size, state_size]
            
        Returns:
            Q-values for each action [batch_size, action_size]
        """
        return self.network(state)


class DuelingDQN(nn.Module):
    """
    Dueling Deep Q-Network
    
    Mathematical Formulation:
    -------------------------
    Q(s,a;θ,α,β) = V(s;θ,β) + (A(s,a;θ,α) - 1/|A| Σ A(s,a';θ,α))
    
    Where:
    - V(s): Value function (how good is this state?)
    - A(s,a): Advantage function (how much better is this action than average?)
    - The mean subtraction ensures identifiability
    
    Advantages:
    -----------
    1. Better learning: Separates state value from action advantages
    2. More stable: Updates value function even when actions don't matter
    3. Faster convergence: Can learn state values without trying all actions
    
    Architecture:
    ------------
    Input(66) → Shared FC(256) → ReLU → FC(256) → ReLU
                                                    ├→ Value Stream → V(s)
                                                    └→ Advantage Stream → A(s,a)
    """
    
    def __init__(self, state_size: int, action_size: int, 
                 hidden_size: int = 256, stream_size: int = 128):
        """
        Initialize Dueling DQN
        
        Args:
            state_size: Dimension of state space
            action_size: Number of possible actions
            hidden_size: Size of shared hidden layers
            stream_size: Size of value/advantage stream hidden layers
        """
        super(DuelingDQN, self).__init__()
        
        self.state_size = state_size
        self.action_size = action_size
        
        # Shared feature extraction layers
        self.feature_layer = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU()
        )
        
        # Value stream: V(s)
        # Estimates "how good is this state?"
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_size, stream_size),
            nn.ReLU(),
            nn.Linear(stream_size, 1)
        )
        
        # Advantage stream: A(s,a)
        # Estimates "how much better is action a compared to others?"
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_size, stream_size),
            nn.ReLU(),
            nn.Linear(stream_size, action_size)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Xavier initialization for all layers"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0.0)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through dueling architecture
        
        Mathematical computation:
        1. Extract shared features: f = φ(s)
        2. Compute value: V(s) = v(f)
        3. Compute advantages: A(s,a) = a(f)
        4. Combine using aggregation:
           Q(s,a) = V(s) + (A(s,a) - mean_a(A(s,a)))
        
        The mean subtraction ensures that the advantage function has
        zero mean, making V(s) and A(s,a) identifiable.
        
        Args:
            state: Batch of states [batch_size, state_size]
            
        Returns:
            Q-values for each action [batch_size, action_size]
        """
        # Shared feature extraction
        features = self.feature_layer(state)
        
        # Value stream: V(s) - scalar for each state
        value = self.value_stream(features)  # [batch_size, 1]
        
        # Advantage stream: A(s,a) - vector for each state
        advantages = self.advantage_stream(features)  # [batch_size, action_size]
        
        # Combine using dueling architecture formula
        # Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        # The mean subtraction is crucial for identifiability
        q_values = value + (advantages - advantages.mean(dim=1, keepdim=True))
        
        return q_values


class NoisyLinear(nn.Module):
    """
    Noisy Linear Layer for exploration
    
    Mathematical Formulation:
    -------------------------
    y = (μ_w + σ_w ⊙ ε_w)x + μ_b + σ_b ⊙ ε_b
    
    Where:
    - μ_w, μ_b: learnable mean parameters
    - σ_w, σ_b: learnable standard deviation parameters
    - ε_w, ε_b: random noise sampled from N(0,1)
    - ⊙: element-wise multiplication
    
    This replaces ε-greedy exploration with learned parametric noise,
    allowing the network to learn which states need more exploration.
    """
    
    def __init__(self, in_features: int, out_features: int, sigma_init: float = 0.5):
        """
        Initialize Noisy Linear Layer
        
        Args:
            in_features: Input dimension
            out_features: Output dimension
            sigma_init: Initial value for sigma parameters
        """
        super(NoisyLinear, self).__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.sigma_init = sigma_init
        
        # Learnable parameters for weight mean and std
        self.weight_mu = nn.Parameter(torch.Tensor(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.Tensor(out_features, in_features))
        self.register_buffer('weight_epsilon', torch.Tensor(out_features, in_features))
        
        # Learnable parameters for bias mean and std
        self.bias_mu = nn.Parameter(torch.Tensor(out_features))
        self.bias_sigma = nn.Parameter(torch.Tensor(out_features))
        self.register_buffer('bias_epsilon', torch.Tensor(out_features))
        
        self._initialize_parameters()
        self.reset_noise()
    
    def _initialize_parameters(self):
        """
        Initialize parameters using factorized Gaussian noise
        
        μ ~ U[-√(1/n), √(1/n)]
        σ = σ_init / √n
        """
        mu_range = 1.0 / np.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.sigma_init / np.sqrt(self.in_features))
        
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.sigma_init / np.sqrt(self.out_features))
    
    def reset_noise(self):
        """Sample new noise for weights and biases"""
        epsilon_in = self._scale_noise(self.in_features)
        epsilon_out = self._scale_noise(self.out_features)
        
        # Factorized Gaussian noise for efficiency
        self.weight_epsilon.copy_(epsilon_out.outer(epsilon_in))
        self.bias_epsilon.copy_(epsilon_out)
    
    def _scale_noise(self, size: int) -> torch.Tensor:
        """
        Generate scaled noise: sign(x) * sqrt(|x|)
        This provides better scaling properties
        """
        x = torch.randn(size)
        return x.sign() * x.abs().sqrt()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with noisy weights
        
        y = (μ_w + σ_w ⊙ ε_w)x + (μ_b + σ_b ⊙ ε_b)
        """
        if self.training:
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        
        return F.linear(x, weight, bias)


class NoisyDuelingDQN(nn.Module):
    """
    Noisy Dueling DQN combining both improvements
    
    This network uses:
    1. Dueling architecture for better value/advantage separation
    2. Noisy networks for learned exploration (no ε-greedy needed)
    """
    
    def __init__(self, state_size: int, action_size: int,
                 hidden_size: int = 256, stream_size: int = 128):
        super(NoisyDuelingDQN, self).__init__()
        
        self.state_size = state_size
        self.action_size = action_size
        
        # Shared layers
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        
        # Noisy value stream
        self.value_fc = NoisyLinear(hidden_size, stream_size)
        self.value = NoisyLinear(stream_size, 1)
        
        # Noisy advantage stream
        self.advantage_fc = NoisyLinear(hidden_size, stream_size)
        self.advantage = NoisyLinear(stream_size, action_size)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize non-noisy layers"""
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.constant_(self.fc1.bias, 0.0)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.constant_(self.fc2.bias, 0.0)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass through noisy dueling network"""
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        
        # Value stream
        value = F.relu(self.value_fc(x))
        value = self.value(value)
        
        # Advantage stream
        advantage = F.relu(self.advantage_fc(x))
        advantage = self.advantage(advantage)
        
        # Combine
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        
        return q_values
    
    def reset_noise(self):
        """Reset noise in all noisy layers"""
        self.value_fc.reset_noise()
        self.value.reset_noise()
        self.advantage_fc.reset_noise()
        self.advantage.reset_noise()
