"""
Testing and Evaluation Script for DQN Ludo Agent
================================================

This script provides comprehensive testing and evaluation of trained DQN agents.

Features:
- Load and test trained models
- Compare against random/rule-based agents
- Visualize agent behavior
- Analyze decision making
- Generate evaluation reports
"""

import torch
import numpy as np
import argparse
import os
from tqdm import tqdm
import matplotlib.pyplot as plt

from ludo_env import LudoEnv
from dqn_agent import DQNAgent
from utils import plot_q_values, plot_action_distribution, compute_statistics


class RandomAgent:
    """Random agent for baseline comparison"""
    
    def select_action(self, state, valid_actions, training=False):
        """Select random valid action"""
        valid_indices = np.where(valid_actions > 0)[0]
        if len(valid_indices) == 0:
            return 0
        return np.random.choice(valid_indices)


class RuleBasedAgent:
    """
    Rule-based agent using heuristics
    
    Strategy:
    1. Prioritize capturing opponent tokens
    2. Move tokens closer to finish
    3. Bring tokens out of home when possible
    4. Avoid tokens being captured
    """
    
    def __init__(self, env):
        self.env = env
    
    def select_action(self, state, valid_actions, training=False):
        """Select action using heuristic rules"""
        valid_indices = np.where(valid_actions > 0)[0]
        if len(valid_indices) == 0:
            return 0
        
        # Parse state to get positions
        player = int(state[-2])
        dice = int(state[-1])
        
        # Get current player's token positions
        start_idx = player * 4
        token_positions = state[start_idx:start_idx + 4]
        
        # Evaluate each valid action
        scores = []
        for action in valid_indices:
            score = self._evaluate_action(action, token_positions, dice, state)
            scores.append(score)
        
        # Select best action
        best_idx = np.argmax(scores)
        return valid_indices[best_idx]
    
    def _evaluate_action(self, action, token_positions, dice, state):
        """
        Evaluate action using heuristics
        
        Returns score (higher is better)
        """
        score = 0
        pos = token_positions[action]
        
        # Prioritize bringing tokens out
        if pos == -1:
            score += 100
        
        # Prioritize moving tokens forward
        elif pos >= 0:
            score += pos  # Favor tokens that are further ahead
            
            # Check if move would capture opponent
            new_pos = (pos + dice) % 52
            if self._would_capture(new_pos, state):
                score += 200
            
            # Check if move would enter home stretch
            if self._would_enter_home_stretch(pos, dice, state):
                score += 150
            
            # Avoid being captured
            if self._is_in_danger(pos, state):
                score -= 50
        
        return score
    
    def _would_capture(self, position, state):
        """Check if moving to position would capture opponent"""
        # Simplified check - would need full game state
        return False
    
    def _would_enter_home_stretch(self, pos, dice, state):
        """Check if move would enter home stretch"""
        # Simplified check
        return False
    
    def _is_in_danger(self, position, state):
        """Check if token is in danger of being captured"""
        # Simplified check
        return False


def test_agent(agent, env, n_episodes=100, render=False, opponent='random'):
    """
    Test agent against opponents
    
    Args:
        agent: Trained DQN agent
        env: Ludo environment
        n_episodes: Number of test episodes
        render: Whether to render episodes
        opponent: Type of opponent ('random' or 'rule_based')
        
    Returns:
        Dictionary with test results
    """
    print(f"\nTesting agent against {opponent} opponent...")
    
    # Initialize opponent
    if opponent == 'random':
        opponent_agent = RandomAgent()
    elif opponent == 'rule_based':
        opponent_agent = RuleBasedAgent(env)
    else:
        opponent_agent = RandomAgent()
    
    results = {
        'wins': 0,
        'losses': 0,
        'draws': 0,
        'rewards': [],
        'lengths': [],
        'tokens_finished': []
    }
    
    for episode in tqdm(range(n_episodes), desc="Testing"):
        state, info = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        while not done:
            current_player = info['current_player']
            valid_actions = env.get_valid_action_mask()
            
            # Select action based on current player
            if current_player == 0:  # Our agent
                action = agent.select_action(state, valid_actions, training=False)
            else:  # Opponent
                action = opponent_agent.select_action(state, valid_actions)
            
            # Execute action
            next_state, reward, done, truncated, info = env.step(action)
            
            if current_player == 0:
                episode_reward += reward
            
            episode_length += 1
            state = next_state
            
            if render and episode == 0:
                env.render()
            
            if done or truncated:
                # Record result
                winner = info['winner']
                if winner == 0:
                    results['wins'] += 1
                elif winner is not None:
                    results['losses'] += 1
                else:
                    results['draws'] += 1
                
                # Count finished tokens
                finished = info['finished'][0].sum()
                results['tokens_finished'].append(finished)
                break
        
        results['rewards'].append(episode_reward)
        results['lengths'].append(episode_length)
    
    # Compute statistics
    results['win_rate'] = (results['wins'] / n_episodes) * 100
    results['avg_reward'] = np.mean(results['rewards'])
    results['std_reward'] = np.std(results['rewards'])
    results['avg_length'] = np.mean(results['lengths'])
    results['avg_tokens_finished'] = np.mean(results['tokens_finished'])
    
    return results


def visualize_agent_game(agent, env, save_path=None):
    """
    Visualize a complete game played by the agent
    
    Args:
        agent: Trained agent
        env: Environment
        save_path: Path to save visualization
    """
    state, info = env.reset()
    states = [state.copy()]
    actions = []
    rewards = []
    done = False
    
    print("\n" + "="*60)
    print("Playing example game...")
    print("="*60)
    
    step = 0
    while not done and step < 500:
        env.render()
        
        current_player = info['current_player']
        valid_actions = env.get_valid_action_mask()
        
        if current_player == 0:  # Our agent
            action = agent.select_action(state, valid_actions, training=False)
            print(f"\nStep {step}: Agent selects token {action}")
        else:
            # Random opponent
            valid_indices = np.where(valid_actions > 0)[0]
            action = np.random.choice(valid_indices) if len(valid_indices) > 0 else 0
        
        state, reward, done, truncated, info = env.step(action)
        
        if current_player == 0:
            actions.append(action)
            rewards.append(reward)
        
        states.append(state.copy())
        step += 1
    
    env.render()
    
    if info['winner'] == 0:
        print("\n🎉 Agent won!")
    elif info['winner'] is not None:
        print(f"\n❌ Agent lost. Winner: Player {info['winner']}")
    else:
        print("\n⚖️ Game ended in draw")
    
    print(f"Total steps: {step}")
    print(f"Agent's total reward: {sum(rewards):.2f}")


def analyze_agent_decisions(agent, env, n_states=100):
    """
    Analyze agent's decision making
    
    Args:
        agent: Trained agent
        env: Environment
        n_states: Number of states to analyze
    """
    print("\n" + "="*60)
    print("Analyzing Agent Decisions")
    print("="*60)
    
    q_values_all = []
    actions_taken = []
    
    for _ in tqdm(range(n_states), desc="Collecting states"):
        state, _ = env.reset()
        valid_actions = env.get_valid_action_mask()
        
        # Get Q-values
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
        with torch.no_grad():
            q_values = agent.q_network(state_tensor).cpu().numpy()[0]
        
        # Mask invalid actions
        masked_q = np.where(valid_actions > 0, q_values, np.nan)
        q_values_all.append(masked_q)
        
        # Get action
        action = agent.select_action(state, valid_actions, training=False)
        actions_taken.append(action)
    
    # Analyze Q-values
    q_values_all = np.array(q_values_all)
    
    print("\nQ-Value Statistics:")
    for action in range(4):
        valid_q = q_values_all[:, action][~np.isnan(q_values_all[:, action])]
        if len(valid_q) > 0:
            print(f"  Token {action}:")
            print(f"    Mean Q-value: {np.mean(valid_q):.2f}")
            print(f"    Std Q-value: {np.std(valid_q):.2f}")
            print(f"    Max Q-value: {np.max(valid_q):.2f}")
            print(f"    Min Q-value: {np.min(valid_q):.2f}")
    
    # Action distribution
    print("\nAction Distribution:")
    action_counts = np.bincount(actions_taken, minlength=4)
    for action in range(4):
        percentage = (action_counts[action] / len(actions_taken)) * 100
        print(f"  Token {action}: {action_counts[action]} ({percentage:.1f}%)")


def compare_configurations(model_paths, labels, env, n_episodes=100):
    """
    Compare different model configurations
    
    Args:
        model_paths: List of paths to model checkpoints
        labels: List of labels for each model
        env: Environment
        n_episodes: Number of episodes for evaluation
    """
    print("\n" + "="*60)
    print("Comparing Model Configurations")
    print("="*60)
    
    results_all = []
    
    for model_path, label in zip(model_paths, labels):
        print(f"\nEvaluating: {label}")
        
        # Load agent
        agent = DQNAgent(
            state_size=env.observation_space.shape[0],
            action_size=env.action_space.n,
            device=torch.device('cpu')
        )
        agent.load(model_path)
        
        # Test
        results = test_agent(agent, env, n_episodes=n_episodes)
        results['label'] = label
        results_all.append(results)
        
        print(f"  Win Rate: {results['win_rate']:.1f}%")
        print(f"  Avg Reward: {results['avg_reward']:.2f}")
    
    # Plot comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Win rates
    ax1 = axes[0]
    win_rates = [r['win_rate'] for r in results_all]
    ax1.bar(labels, win_rates, color='steelblue')
    ax1.set_ylabel('Win Rate (%)')
    ax1.set_title('Win Rate Comparison')
    ax1.axhline(y=25, color='red', linestyle='--', label='Random (25%)')
    ax1.legend()
    
    # Average rewards
    ax2 = axes[1]
    avg_rewards = [r['avg_reward'] for r in results_all]
    ax2.bar(labels, avg_rewards, color='green')
    ax2.set_ylabel('Average Reward')
    ax2.set_title('Average Reward Comparison')
    
    # Tokens finished
    ax3 = axes[2]
    tokens_finished = [r['avg_tokens_finished'] for r in results_all]
    ax3.bar(labels, tokens_finished, color='orange')
    ax3.set_ylabel('Avg Tokens Finished')
    ax3.set_title('Tokens Finished Comparison')
    ax3.axhline(y=4, color='red', linestyle='--', label='All tokens')
    ax3.legend()
    
    plt.tight_layout()
    plt.savefig('logs/model_comparison.png', dpi=300)
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='Test DQN Ludo Agent')
    parser.add_argument('--model', type=str, default='checkpoints/best_model.pth',
                       help='Path to model checkpoint')
    parser.add_argument('--episodes', type=int, default=100,
                       help='Number of test episodes')
    parser.add_argument('--render', action='store_true',
                       help='Render episodes')
    parser.add_argument('--opponent', type=str, default='random',
                       choices=['random', 'rule_based'],
                       help='Type of opponent')
    parser.add_argument('--visualize', action='store_true',
                       help='Visualize one complete game')
    parser.add_argument('--analyze', action='store_true',
                       help='Analyze agent decisions')
    
    args = parser.parse_args()
    
    # Initialize environment
    env = LudoEnv(n_players=4)
    
    # Load agent
    print(f"Loading model from {args.model}...")
    agent = DQNAgent(
        state_size=env.observation_space.shape[0],
        action_size=env.action_space.n,
        device=torch.device('cpu')
    )
    
    if os.path.exists(args.model):
        agent.load(args.model)
    else:
        print(f"Error: Model file {args.model} not found!")
        return
    
    # Test agent
    results = test_agent(
        agent, env,
        n_episodes=args.episodes,
        render=args.render,
        opponent=args.opponent
    )
    
    # Print results
    print("\n" + "="*60)
    print("Test Results")
    print("="*60)
    print(f"Episodes: {args.episodes}")
    print(f"Opponent: {args.opponent}")
    print(f"\nWins: {results['wins']}")
    print(f"Losses: {results['losses']}")
    print(f"Draws: {results['draws']}")
    print(f"\nWin Rate: {results['win_rate']:.1f}%")
    print(f"Average Reward: {results['avg_reward']:.2f} ± {results['std_reward']:.2f}")
    print(f"Average Episode Length: {results['avg_length']:.2f}")
    print(f"Average Tokens Finished: {results['avg_tokens_finished']:.2f}/4")
    print("="*60)
    
    # Visualize game
    if args.visualize:
        visualize_agent_game(agent, env)
    
    # Analyze decisions
    if args.analyze:
        analyze_agent_decisions(agent, env)
        plot_action_distribution(agent, env, n_episodes=100,
                                save_path='logs/action_distribution.png')
        plot_q_values(agent, env, save_path='logs/q_values.png')


if __name__ == "__main__":
    main()
