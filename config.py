"""
Configuration Manager for DQN Hyperparameters
=============================================

This module provides predefined configurations and utilities for managing
hyperparameters across different experiments.

Mathematical Considerations for Hyperparameters:
-----------------------------------------------

1. Learning Rate (α):
   - Controls step size in gradient descent: θ ← θ - α∇L
   - Too high: Divergence, oscillations
   - Too low: Slow convergence
   - Typically: 1e-4 to 1e-3
   
2. Discount Factor (γ):
   - Controls importance of future rewards
   - γ → 0: Short-sighted (immediate rewards)
   - γ → 1: Far-sighted (long-term planning)
   - For Ludo: 0.95-0.99 (long episodes)
   
3. Exploration Rate (ε):
   - Balances exploration vs exploitation
   - ε-greedy: Random action with probability ε
   - Should decay over time: ε_t = max(ε_min, ε_0 * decay^t)
   
4. Buffer Size:
   - Larger buffer: More diverse experiences, requires more memory
   - Smaller buffer: Less diverse, faster sampling
   - Trade-off between diversity and computational efficiency
"""

import json
import os
from typing import Dict, Any


# Predefined configurations for different scenarios
CONFIGS = {
    'baseline': {
        'name': 'Baseline DQN',
        'description': 'Standard DQN without improvements',
        'learning_rate': 1e-4,
        'gamma': 0.99,
        'epsilon_start': 1.0,
        'epsilon_end': 0.01,
        'epsilon_decay': 0.995,
        'target_update_freq': 1000,
        'buffer_size': 50000,
        'batch_size': 64,
        'use_double_dqn': False,
        'use_dueling': False,
        'use_prioritized_replay': False,
        'use_multi_step': False,
        'use_noisy_nets': False,
        'gradient_clip': 10.0,
        'hidden_sizes': (256, 256, 128)
    },
    
    'mac_m4_cpu_optimal': {
        'name': 'Mac M4 CPU - Maximum Accuracy',
        'description': 'Optimized for highest win rate on Mac M4 Air CPU - slower but better results',
        'learning_rate': 5e-5,  # Lower LR for stable convergence
        'gamma': 0.995,  # Higher discount for long-term planning
        'epsilon_start': 1.0,
        'epsilon_end': 0.005,  # Lower final epsilon for more exploitation
        'epsilon_decay': 0.9985,  # Slower decay = more exploration
        'target_update_freq': 500,  # More frequent updates for stability
        'buffer_size': 100000,  # Larger buffer for diversity
        'batch_size': 128,  # Larger batches for stable gradients
        'use_double_dqn': True,  # Reduces overestimation
        'use_dueling': True,  # Better value learning
        'use_prioritized_replay': True,  # Learn from important transitions
        'use_multi_step': True,  # Faster reward propagation
        'n_steps': 5,  # 5-step returns
        'use_noisy_nets': False,  # CPU overhead not worth it
        'gradient_clip': 5.0,  # Tighter clipping for stability
        'hidden_sizes': (512, 512, 256, 128)  # Larger network
    },
    
    'mac_m4_cpu_aggressive': {
        'name': 'Mac M4 CPU - Aggressive Training',
        'description': 'Fast convergence with high capacity - best for 5000+ episodes',
        'learning_rate': 3e-4,  # Higher LR for faster learning
        'gamma': 0.99,
        'epsilon_start': 1.0,
        'epsilon_end': 0.01,
        'epsilon_decay': 0.998,  # Faster exploration decay
        'target_update_freq': 300,  # Very frequent updates
        'buffer_size': 75000,
        'batch_size': 256,  # Very large batches
        'use_double_dqn': True,
        'use_dueling': True,
        'use_prioritized_replay': True,
        'use_multi_step': True,
        'n_steps': 3,
        'use_noisy_nets': False,
        'gradient_clip': 3.0,
        'hidden_sizes': (512, 512, 256)
    },
    
    'mac_m4_cpu_balanced': {
        'name': 'Mac M4 CPU - Balanced',
        'description': 'Best balance of speed and accuracy for 3000-5000 episodes',
        'learning_rate': 1e-4,
        'gamma': 0.99,
        'epsilon_start': 1.0,
        'epsilon_end': 0.01,
        'epsilon_decay': 0.997,
        'target_update_freq': 400,
        'buffer_size': 80000,
        'batch_size': 128,
        'use_double_dqn': True,
        'use_dueling': True,
        'use_prioritized_replay': True,
        'use_multi_step': False,  # Disable for speed
        'use_noisy_nets': False,
        'gradient_clip': 7.0,
        'hidden_sizes': (384, 384, 192)
    },
    
    'double_dqn': {
        'name': 'Double DQN',
        'description': 'DQN with Double Q-learning to reduce overestimation',
        'learning_rate': 1e-4,
        'gamma': 0.99,
        'epsilon_start': 1.0,
        'epsilon_end': 0.01,
        'epsilon_decay': 0.995,
        'target_update_freq': 1000,
        'buffer_size': 50000,
        'batch_size': 64,
        'use_double_dqn': True,
        'use_dueling': False,
        'use_prioritized_replay': False,
        'use_multi_step': False,
        'use_noisy_nets': False,
        'gradient_clip': 10.0,
        'hidden_sizes': (256, 256, 128)
    },
    
    'dueling_dqn': {
        'name': 'Dueling DQN',
        'description': 'DQN with Dueling architecture',
        'learning_rate': 1e-4,
        'gamma': 0.99,
        'epsilon_start': 1.0,
        'epsilon_end': 0.01,
        'epsilon_decay': 0.995,
        'target_update_freq': 1000,
        'buffer_size': 50000,
        'batch_size': 64,
        'use_double_dqn': False,
        'use_dueling': True,
        'use_prioritized_replay': False,
        'use_multi_step': False,
        'use_noisy_nets': False,
        'gradient_clip': 10.0,
        'hidden_sizes': (256, 256, 128)
    },
    
    'full_improvements': {
        'name': 'Full DQN with All Improvements',
        'description': 'Double DQN + Dueling + PER',
        'learning_rate': 1e-4,
        'gamma': 0.99,
        'epsilon_start': 1.0,
        'epsilon_end': 0.01,
        'epsilon_decay': 0.995,
        'target_update_freq': 1000,
        'buffer_size': 50000,
        'batch_size': 64,
        'use_double_dqn': True,
        'use_dueling': True,
        'use_prioritized_replay': True,
        'use_multi_step': False,
        'use_noisy_nets': False,
        'gradient_clip': 10.0,
        'hidden_sizes': (256, 256, 128)
    },
    
    'multi_step': {
        'name': 'Multi-Step DQN',
        'description': 'DQN with n-step returns for faster learning',
        'learning_rate': 1e-4,
        'gamma': 0.99,
        'epsilon_start': 1.0,
        'epsilon_end': 0.01,
        'epsilon_decay': 0.995,
        'target_update_freq': 1000,
        'buffer_size': 50000,
        'batch_size': 64,
        'use_double_dqn': True,
        'use_dueling': True,
        'use_prioritized_replay': False,
        'use_multi_step': True,
        'n_steps': 3,
        'use_noisy_nets': False,
        'gradient_clip': 10.0,
        'hidden_sizes': (256, 256, 128)
    },
    
    'noisy_nets': {
        'name': 'Noisy Networks DQN',
        'description': 'DQN with learned parametric noise for exploration',
        'learning_rate': 1e-4,
        'gamma': 0.99,
        'epsilon_start': 1.0,  # Not used with noisy nets
        'epsilon_end': 0.01,
        'epsilon_decay': 0.995,
        'target_update_freq': 1000,
        'buffer_size': 50000,
        'batch_size': 64,
        'use_double_dqn': True,
        'use_dueling': True,
        'use_prioritized_replay': False,
        'use_multi_step': False,
        'use_noisy_nets': True,
        'gradient_clip': 10.0,
        'hidden_sizes': (256, 256, 128)
    },
    
    'fast_training': {
        'name': 'Fast Training Configuration',
        'description': 'Optimized for faster training with smaller networks',
        'learning_rate': 5e-4,
        'gamma': 0.95,
        'epsilon_start': 1.0,
        'epsilon_end': 0.01,
        'epsilon_decay': 0.99,
        'target_update_freq': 500,
        'buffer_size': 10000,
        'batch_size': 32,
        'use_double_dqn': True,
        'use_dueling': True,
        'use_prioritized_replay': False,
        'use_multi_step': False,
        'use_noisy_nets': False,
        'gradient_clip': 5.0,
        'hidden_sizes': (128, 128)
    },
    
    'high_capacity': {
        'name': 'High Capacity Network',
        'description': 'Larger network for complex patterns',
        'learning_rate': 5e-5,
        'gamma': 0.99,
        'epsilon_start': 1.0,
        'epsilon_end': 0.01,
        'epsilon_decay': 0.995,
        'target_update_freq': 1000,
        'buffer_size': 100000,
        'batch_size': 128,
        'use_double_dqn': True,
        'use_dueling': True,
        'use_prioritized_replay': True,
        'use_multi_step': False,
        'use_noisy_nets': False,
        'gradient_clip': 10.0,
        'hidden_sizes': (512, 512, 256, 128)
    }
}


class ConfigManager:
    """
    Configuration manager for DQN experiments
    
    Provides utilities for:
    - Loading predefined configurations
    - Creating custom configurations
    - Saving/loading configurations
    - Validating hyperparameters
    """
    
    def __init__(self):
        self.configs = CONFIGS
    
    def get_config(self, name: str) -> Dict[str, Any]:
        """
        Get a predefined configuration
        
        Args:
            name: Configuration name
            
        Returns:
            Configuration dictionary
        """
        if name not in self.configs:
            raise ValueError(f"Configuration '{name}' not found. "
                           f"Available: {list(self.configs.keys())}")
        
        return self.configs[name].copy()
    
    def create_custom_config(self, base: str = 'baseline', **kwargs) -> Dict[str, Any]:
        """
        Create custom configuration based on a base config
        
        Args:
            base: Base configuration name
            **kwargs: Parameters to override
            
        Returns:
            Custom configuration dictionary
        """
        config = self.get_config(base)
        config.update(kwargs)
        return config
    
    def save_config(self, config: Dict[str, Any], filepath: str):
        """
        Save configuration to JSON file
        
        Args:
            config: Configuration dictionary
            filepath: Path to save file
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(config, f, indent=4)
        
        print(f"Configuration saved to {filepath}")
    
    def load_config(self, filepath: str) -> Dict[str, Any]:
        """
        Load configuration from JSON file
        
        Args:
            filepath: Path to config file
            
        Returns:
            Configuration dictionary
        """
        with open(filepath, 'r') as f:
            config = json.load(f)
        
        return config
    
    def validate_config(self, config: Dict[str, Any]) -> bool:
        """
        Validate configuration parameters
        
        Args:
            config: Configuration dictionary
            
        Returns:
            True if valid, raises ValueError otherwise
        """
        # Required parameters
        required = [
            'learning_rate', 'gamma', 'epsilon_start', 'epsilon_end',
            'target_update_freq', 'buffer_size', 'batch_size'
        ]
        
        for param in required:
            if param not in config:
                raise ValueError(f"Missing required parameter: {param}")
        
        # Validate ranges
        if not 0 < config['learning_rate'] < 1:
            raise ValueError("Learning rate must be in (0, 1)")
        
        if not 0 <= config['gamma'] <= 1:
            raise ValueError("Gamma must be in [0, 1]")
        
        if not 0 <= config['epsilon_start'] <= 1:
            raise ValueError("Epsilon start must be in [0, 1]")
        
        if not 0 <= config['epsilon_end'] <= 1:
            raise ValueError("Epsilon end must be in [0, 1]")
        
        if config['epsilon_start'] < config['epsilon_end']:
            raise ValueError("Epsilon start must be >= epsilon end")
        
        if config['buffer_size'] < config['batch_size']:
            raise ValueError("Buffer size must be >= batch size")
        
        if config['target_update_freq'] < 1:
            raise ValueError("Target update frequency must be >= 1")
        
        return True
    
    def list_configs(self):
        """List all available configurations"""
        print("\nAvailable Configurations:")
        print("=" * 60)
        
        for name, config in self.configs.items():
            print(f"\n{name}:")
            print(f"  Name: {config['name']}")
            print(f"  Description: {config['description']}")
            print(f"  Double DQN: {config['use_double_dqn']}")
            print(f"  Dueling: {config['use_dueling']}")
            print(f"  PER: {config['use_prioritized_replay']}")
    
    def compare_configs(self, config_names: list):
        """
        Compare multiple configurations
        
        Args:
            config_names: List of configuration names to compare
        """
        import pandas as pd
        
        # Collect configs
        configs_to_compare = {name: self.get_config(name) for name in config_names}
        
        # Extract key parameters
        params = [
            'learning_rate', 'gamma', 'epsilon_decay', 'buffer_size',
            'batch_size', 'use_double_dqn', 'use_dueling',
            'use_prioritized_replay', 'use_multi_step'
        ]
        
        # Create comparison table
        data = {name: [config.get(param, 'N/A') for param in params]
                for name, config in configs_to_compare.items()}
        
        df = pd.DataFrame(data, index=params)
        print("\nConfiguration Comparison:")
        print("=" * 60)
        print(df.to_string())


def get_optimal_config_for_resources(
    available_memory_gb: float,
    available_time_hours: float
) -> str:
    """
    Suggest optimal configuration based on available resources
    
    Args:
        available_memory_gb: Available GPU/RAM memory in GB
        available_time_hours: Available training time in hours
        
    Returns:
        Recommended configuration name
    """
    if available_memory_gb < 2 or available_time_hours < 2:
        return 'fast_training'
    elif available_memory_gb < 4 or available_time_hours < 6:
        return 'double_dqn'
    elif available_memory_gb < 8:
        return 'full_improvements'
    else:
        return 'high_capacity'


# Example usage
if __name__ == "__main__":
    manager = ConfigManager()
    
    # List all configurations
    manager.list_configs()
    
    # Get a specific configuration
    config = manager.get_config('full_improvements')
    print("\n\nFull Improvements Config:")
    print(json.dumps(config, indent=2))
    
    # Create custom configuration
    custom = manager.create_custom_config(
        'baseline',
        learning_rate=5e-4,
        use_double_dqn=True
    )
    print("\n\nCustom Config:")
    print(json.dumps(custom, indent=2))
    
    # Validate configuration
    try:
        manager.validate_config(config)
        print("\n✓ Configuration is valid")
    except ValueError as e:
        print(f"\n✗ Configuration error: {e}")
    
    # Get recommendation
    recommended = get_optimal_config_for_resources(
        available_memory_gb=8,
        available_time_hours=12
    )
    print(f"\n\nRecommended configuration: {recommended}")