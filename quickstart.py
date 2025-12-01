#!/usr/bin/env python3
"""
Quick Start Script for DQN Ludo
================================

This script provides simple commands to:
1. Train a new model
2. Test an existing model
3. Run experiments with different configurations
4. Compare models

Usage:
    python quickstart.py train --config baseline
    python quickstart.py test --model checkpoints/best_model.pth
    python quickstart.py experiment --configs baseline double_dqn dueling_dqn
    python quickstart.py demo
"""

import argparse
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train import train_dqn, evaluate_agent
from test import test_agent, visualize_agent_game
from config import ConfigManager
from ludo_env import LudoEnv
from dqn_agent import DQNAgent
import torch


def train_command(args):
    """Train a new model"""
    print("\n" + "="*60)
    print("TRAINING NEW MODEL")
    print("="*60)
    
    # Load configuration
    config_manager = ConfigManager()
    config = config_manager.get_config(args.config)
    
    print(f"\nUsing configuration: {args.config}")
    print(f"Configuration details: {config['name']}")
    print(f"Description: {config['description']}")
    
    # Train
    agent, metrics = train_dqn(
        n_episodes=args.episodes,
        max_steps_per_episode=1000,
        n_players=4,
        save_dir=args.save_dir,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        config=config
    )
    
    print("\n✓ Training complete!")
    print(f"Model saved to: {args.save_dir}")


def test_command(args):
    """Test an existing model"""
    print("\n" + "="*60)
    print("TESTING MODEL")
    print("="*60)
    
    # Initialize environment
    env = LudoEnv(n_players=4)
    
    # Load agent
    print(f"\nLoading model from: {args.model}")
    agent = DQNAgent(
        state_size=env.observation_space.shape[0],
        action_size=env.action_space.n,
        device=torch.device('cpu')
    )
    
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        return
    
    agent.load(args.model)
    
    # Test
    results = test_agent(
        agent, env,
        n_episodes=args.episodes,
        render=args.render,
        opponent='random'
    )
    
    # Print results
    print("\n" + "="*60)
    print("TEST RESULTS")
    print("="*60)
    print(f"Win Rate: {results['win_rate']:.1f}%")
    print(f"Average Reward: {results['avg_reward']:.2f}")
    print(f"Average Episode Length: {results['avg_length']:.2f}")
    print("="*60)


def experiment_command(args):
    """Run experiments with multiple configurations"""
    print("\n" + "="*60)
    print("RUNNING EXPERIMENTS")
    print("="*60)
    
    config_manager = ConfigManager()
    
    for config_name in args.configs:
        print(f"\n\n{'='*60}")
        print(f"Experiment: {config_name}")
        print(f"{'='*60}")
        
        # Get configuration
        config = config_manager.get_config(config_name)
        
        # Train
        save_dir = os.path.join('experiments', config_name)
        agent, metrics = train_dqn(
            n_episodes=args.episodes,
            max_steps_per_episode=1000,
            n_players=4,
            save_dir=save_dir,
            log_interval=50,
            save_interval=500,
            config=config
        )
        
        # Evaluate
        env = LudoEnv(n_players=4)
        eval_results = evaluate_agent(agent, env, n_episodes=100)
        
        print(f"\n✓ Experiment complete: {config_name}")
        print(f"  Final Win Rate: {eval_results['win_rate']:.1f}%")
        print(f"  Average Reward: {eval_results['avg_reward']:.2f}")


def demo_command(args):
    """Run a quick demo"""
    print("\n" + "="*60)
    print("DEMO: Training a Quick Model")
    print("="*60)
    
    config_manager = ConfigManager()
    config = config_manager.get_config('fast_training')
    
    # Quick training
    agent, metrics = train_dqn(
        n_episodes=100,
        max_steps_per_episode=500,
        n_players=4,
        save_dir='demo_checkpoints',
        log_interval=10,
        save_interval=50,
        config=config
    )
    
    # Quick test
    env = LudoEnv(n_players=4)
    print("\n\nPlaying example game...")
    visualize_agent_game(agent, env)


def list_configs_command(args):
    """List available configurations"""
    config_manager = ConfigManager()
    config_manager.list_configs()


def main():
    parser = argparse.ArgumentParser(
        description='Quick Start for DQN Ludo',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Train with baseline config
    python quickstart.py train --config baseline --episodes 1000

    # Train with full improvements
    python quickstart.py train --config full_improvements --episodes 2000

    # Test a model
    python quickstart.py test --model checkpoints/best_model.pth --episodes 100

    # Run experiments with multiple configs
    python quickstart.py experiment --configs baseline double_dqn dueling_dqn --episodes 1000

    # Run quick demo
    python quickstart.py demo

    # List available configurations
    python quickstart.py list-configs
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train a new model')
    train_parser.add_argument('--config', type=str, default='full_improvements',
                             help='Configuration name (default: full_improvements)')
    train_parser.add_argument('--episodes', type=int, default=2000,
                             help='Number of training episodes (default: 2000)')
    train_parser.add_argument('--save-dir', type=str, default='checkpoints',
                             help='Directory to save checkpoints (default: checkpoints)')
    train_parser.add_argument('--log-interval', type=int, default=10,
                             help='Episodes between logging (default: 10)')
    train_parser.add_argument('--save-interval', type=int, default=100,
                             help='Episodes between saving (default: 100)')
    
    # Test command
    test_parser = subparsers.add_parser('test', help='Test an existing model')
    test_parser.add_argument('--model', type=str, required=True,
                            help='Path to model checkpoint')
    test_parser.add_argument('--episodes', type=int, default=100,
                            help='Number of test episodes (default: 100)')
    test_parser.add_argument('--render', action='store_true',
                            help='Render episodes')
    
    # Experiment command
    exp_parser = subparsers.add_parser('experiment', 
                                      help='Run experiments with multiple configs')
    exp_parser.add_argument('--configs', nargs='+', required=True,
                           help='List of configuration names')
    exp_parser.add_argument('--episodes', type=int, default=1000,
                           help='Number of training episodes per config (default: 1000)')
    
    # Demo command
    subparsers.add_parser('demo', help='Run a quick demo')
    
    # List configs command
    subparsers.add_parser('list-configs', help='List available configurations')
    
    # Parse arguments
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    # Execute command
    if args.command == 'train':
        train_command(args)
    elif args.command == 'test':
        test_command(args)
    elif args.command == 'experiment':
        experiment_command(args)
    elif args.command == 'demo':
        demo_command(args)
    elif args.command == 'list-configs':
        list_configs_command(args)


if __name__ == "__main__":
    main()
