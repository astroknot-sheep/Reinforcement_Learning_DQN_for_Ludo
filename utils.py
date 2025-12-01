"""
Utility Functions for DQN Training
==================================

This module provides helper functions for:
- Plotting training results
- Saving/loading metrics
- Computing statistics
- Visualization
"""

import numpy as np
import matplotlib.pyplot as plt
import json
import os
from typing import Dict, List, Tuple
import seaborn as sns


def plot_training_results(metrics: Dict, save_path: str = None):
    """
    Plot comprehensive training results
    
    Creates a 2x2 grid showing:
    1. Episode rewards over time
    2. Episode lengths over time
    3. Win rate over time
    4. Moving averages
    
    Args:
        metrics: Dictionary containing training metrics
        save_path: Path to save plot (optional)
    """
    episode_rewards = metrics['episode_rewards']
    episode_lengths = metrics['episode_lengths']
    episode_wins = metrics['episode_wins']
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('DQN Training Results for Ludo', fontsize=16, fontweight='bold')
    
    # Plot 1: Episode Rewards
    ax1 = axes[0, 0]
    episodes = np.arange(len(episode_rewards))
    ax1.plot(episodes, episode_rewards, alpha=0.3, label='Raw Rewards')
    
    # Moving average
    window = 100
    if len(episode_rewards) >= window:
        moving_avg = np.convolve(episode_rewards, np.ones(window)/window, mode='valid')
        ax1.plot(episodes[window-1:], moving_avg, linewidth=2, 
                label=f'{window}-Episode Moving Avg', color='red')
    
    ax1.set_xlabel('Episode', fontsize=12)
    ax1.set_ylabel('Total Reward', fontsize=12)
    ax1.set_title('Episode Rewards Over Time', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Episode Lengths
    ax2 = axes[0, 1]
    ax2.plot(episodes, episode_lengths, alpha=0.3, label='Raw Lengths')
    
    if len(episode_lengths) >= window:
        moving_avg = np.convolve(episode_lengths, np.ones(window)/window, mode='valid')
        ax2.plot(episodes[window-1:], moving_avg, linewidth=2,
                label=f'{window}-Episode Moving Avg', color='green')
    
    ax2.set_xlabel('Episode', fontsize=12)
    ax2.set_ylabel('Episode Length', fontsize=12)
    ax2.set_title('Episode Lengths Over Time', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Win Rate
    ax3 = axes[1, 0]
    if len(episode_wins) >= window:
        win_rate = np.convolve(episode_wins, np.ones(window)/window, mode='valid') * 100
        ax3.plot(episodes[window-1:], win_rate, linewidth=2, color='purple')
        ax3.axhline(y=25, color='red', linestyle='--', label='Random Baseline (25%)')
    
    ax3.set_xlabel('Episode', fontsize=12)
    ax3.set_ylabel('Win Rate (%)', fontsize=12)
    ax3.set_title(f'Win Rate Over Time ({window}-Episode Window)', 
                 fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim([0, 100])
    
    # Plot 4: Distribution of Rewards
    ax4 = axes[1, 1]
    ax4.hist(episode_rewards, bins=50, alpha=0.7, color='blue', edgecolor='black')
    ax4.axvline(np.mean(episode_rewards), color='red', linestyle='--',
               linewidth=2, label=f'Mean: {np.mean(episode_rewards):.2f}')
    ax4.set_xlabel('Episode Reward', fontsize=12)
    ax4.set_ylabel('Frequency', fontsize=12)
    ax4.set_title('Distribution of Episode Rewards', fontsize=14, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def plot_q_values(agent, env, n_steps: int = 1000, save_path: str = None):
    """
    Plot Q-value evolution during an episode
    
    Args:
        agent: Trained DQN agent
        env: Ludo environment
        n_steps: Maximum steps to run
        save_path: Path to save plot
    """
    state, _ = env.reset()
    q_values_history = []
    
    for step in range(n_steps):
        valid_actions = env.get_valid_action_mask()
        
        # Get Q-values
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
        with torch.no_grad():
            q_values = agent.q_network(state_tensor).cpu().numpy()[0]
        
        # Store max Q-value of valid actions
        masked_q = np.where(valid_actions > 0, q_values, -np.inf)
        if masked_q.max() > -np.inf:
            q_values_history.append(masked_q.max())
        
        # Take action
        action = agent.select_action(state, valid_actions, training=False)
        state, _, done, _, _ = env.step(action)
        
        if done:
            break
    
    # Plot
    plt.figure(figsize=(12, 6))
    plt.plot(q_values_history, linewidth=2)
    plt.xlabel('Step', fontsize=12)
    plt.ylabel('Max Q-Value', fontsize=12)
    plt.title('Q-Value Evolution During Episode', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_action_distribution(agent, env, n_episodes: int = 100, save_path: str = None):
    """
    Plot distribution of actions taken by the agent
    
    Args:
        agent: Trained DQN agent
        env: Ludo environment
        n_episodes: Number of episodes to analyze
        save_path: Path to save plot
    """
    action_counts = np.zeros(env.action_space.n)
    
    for _ in range(n_episodes):
        state, _ = env.reset()
        done = False
        
        while not done:
            valid_actions = env.get_valid_action_mask()
            action = agent.select_action(state, valid_actions, training=False)
            action_counts[action] += 1
            
            state, _, done, _, _ = env.step(action)
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.bar(range(env.action_space.n), action_counts, color='steelblue', edgecolor='black')
    plt.xlabel('Action (Token)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title(f'Action Distribution Over {n_episodes} Episodes', 
             fontsize=14, fontweight='bold')
    plt.xticks(range(env.action_space.n), [f'Token {i}' for i in range(env.action_space.n)])
    plt.grid(True, alpha=0.3, axis='y')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def save_metrics(metrics: Dict, filepath: str):
    """
    Save training metrics to JSON file
    
    Args:
        metrics: Dictionary of metrics
        filepath: Path to save file
    """
    # Convert numpy arrays to lists for JSON serialization
    serializable_metrics = {}
    for key, value in metrics.items():
        if isinstance(value, np.ndarray):
            serializable_metrics[key] = value.tolist()
        elif isinstance(value, (list, dict, str, int, float, bool, type(None))):
            serializable_metrics[key] = value
        else:
            serializable_metrics[key] = str(value)
    
    with open(filepath, 'w') as f:
        json.dump(serializable_metrics, f, indent=4)
    
    print(f"Metrics saved to {filepath}")


def load_metrics(filepath: str) -> Dict:
    """
    Load training metrics from JSON file
    
    Args:
        filepath: Path to metrics file
        
    Returns:
        Dictionary of metrics
    """
    with open(filepath, 'r') as f:
        metrics = json.load(f)
    
    # Convert lists back to numpy arrays where appropriate
    for key in ['episode_rewards', 'episode_lengths', 'episode_wins']:
        if key in metrics:
            metrics[key] = np.array(metrics[key])
    
    return metrics


def compute_statistics(values: List[float], window: int = 100) -> Dict:
    """
    Compute comprehensive statistics for a list of values
    
    Args:
        values: List of numerical values
        window: Window size for moving statistics
        
    Returns:
        Dictionary of statistics
    """
    values = np.array(values)
    
    stats = {
        'mean': np.mean(values),
        'std': np.std(values),
        'min': np.min(values),
        'max': np.max(values),
        'median': np.median(values),
        'q25': np.percentile(values, 25),
        'q75': np.percentile(values, 75)
    }
    
    # Moving averages
    if len(values) >= window:
        moving_avg = np.convolve(values, np.ones(window)/window, mode='valid')
        stats['moving_avg'] = moving_avg
        stats['final_moving_avg'] = moving_avg[-1]
    
    return stats


def compare_models(metrics_list: List[Dict], labels: List[str], save_path: str = None):
    """
    Compare multiple trained models
    
    Args:
        metrics_list: List of metrics dictionaries
        labels: List of labels for each model
        save_path: Path to save comparison plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('Model Comparison', fontsize=16, fontweight='bold')
    
    # Plot 1: Reward comparison
    ax1 = axes[0]
    for metrics, label in zip(metrics_list, labels):
        rewards = metrics['episode_rewards']
        episodes = np.arange(len(rewards))
        
        # Moving average
        window = 100
        if len(rewards) >= window:
            moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
            ax1.plot(episodes[window-1:], moving_avg, linewidth=2, label=label)
    
    ax1.set_xlabel('Episode', fontsize=12)
    ax1.set_ylabel('Average Reward', fontsize=12)
    ax1.set_title('Reward Comparison', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Win rate comparison
    ax2 = axes[1]
    for metrics, label in zip(metrics_list, labels):
        wins = metrics['episode_wins']
        episodes = np.arange(len(wins))
        
        window = 100
        if len(wins) >= window:
            win_rate = np.convolve(wins, np.ones(window)/window, mode='valid') * 100
            ax2.plot(episodes[window-1:], win_rate, linewidth=2, label=label)
    
    ax2.axhline(y=25, color='red', linestyle='--', label='Random (25%)')
    ax2.set_xlabel('Episode', fontsize=12)
    ax2.set_ylabel('Win Rate (%)', fontsize=12)
    ax2.set_title('Win Rate Comparison', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def analyze_convergence(rewards: List[float], window: int = 100, 
                       threshold: float = 0.1) -> Dict:
    """
    Analyze convergence of training
    
    Args:
        rewards: List of episode rewards
        window: Window for moving average
        threshold: Threshold for considering convergence
        
    Returns:
        Dictionary with convergence analysis
    """
    if len(rewards) < window * 2:
        return {'converged': False, 'reason': 'Insufficient data'}
    
    # Compute moving average
    moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
    
    # Compute rate of change
    differences = np.diff(moving_avg)
    recent_changes = np.abs(differences[-window:])
    
    converged = np.mean(recent_changes) < threshold
    
    analysis = {
        'converged': converged,
        'mean_change': np.mean(recent_changes),
        'final_reward': moving_avg[-1],
        'peak_reward': np.max(moving_avg),
        'convergence_episode': np.argmax(moving_avg) if converged else None
    }
    
    return analysis


# Import torch for Q-value plotting
import torch
