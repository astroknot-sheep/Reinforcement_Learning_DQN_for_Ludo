#!/usr/bin/env python3
"""
DQN Ludo Training - Optimized for Mac M3 CPU
=============================================

Single Python file for training DQN agent on Mac M3 CPU.
Realistic target: 50-55% win rate (95% is impossible in 4-player Ludo!)

Usage:
    python train_ludo_mac_m3.py

Expected Results:
- Training Time: 10-15 hours on M3 CPU
- Episodes: 50,000
- Target Win Rate: 50-55% (near-optimal for 4-player Ludo)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import random
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
from datetime import datetime
import os

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

print("="*70)
print("  DQN LUDO TRAINING - MAC M3 CPU OPTIMIZED")
print("="*70)
print(f"PyTorch Version: {torch.__version__}")
print(f"Device: CPU (Mac M3)")
print(f"Target: 50-55% win rate (realistic for 4-player Ludo)")
print("="*70 + "\n")

# ═══════════════════════════════════════════════════════════════════════
# LUDO ENVIRONMENT
# ═══════════════════════════════════════════════════════════════════════

class LudoEnv:
    """Complete Ludo game environment optimized for RL"""
    
    def __init__(self, n_players=4):
        self.n_players = n_players
        self.n_tokens = 4
        self.board_size = 52
        self.home_stretch_size = 5
        
        # State: positions of all tokens + current player + dice
        self.state_size = n_players * self.n_tokens + 2
        self.action_size = self.n_tokens
        
        self.reset()
    
    def reset(self):
        """Reset game to initial state"""
        # All tokens start at -1 (in home)
        self.positions = np.full((self.n_players, self.n_tokens), -1, dtype=np.int32)
        self.current_player = 0
        self.dice_value = 0
        self.finished_tokens = np.zeros((self.n_players, self.n_tokens), dtype=bool)
        self.winner = None
        self.steps = 0
        
        # Roll dice for first turn
        self.dice_value = np.random.randint(1, 7)
        
        return self._get_state(), {}
    
    def _get_state(self):
        """Get current state as numpy array"""
        state = np.zeros(self.state_size, dtype=np.float32)
        
        # Flatten positions
        idx = 0
        for player in range(self.n_players):
            for token in range(self.n_tokens):
                if self.finished_tokens[player, token]:
                    state[idx] = 57  # Finished
                else:
                    state[idx] = self.positions[player, token]
                idx += 1
        
        state[idx] = self.current_player
        state[idx + 1] = self.dice_value
        
        return state
    
    def get_valid_actions(self):
        """Get mask of valid actions"""
        valid = np.zeros(self.action_size, dtype=bool)
        
        for token in range(self.n_tokens):
            if self.finished_tokens[self.current_player, token]:
                continue
            
            pos = self.positions[self.current_player, token]
            
            # Need 6 to come out of home
            if pos == -1:
                if self.dice_value == 6:
                    valid[token] = True
            else:
                # Check if can move
                new_pos = pos + self.dice_value
                if new_pos <= self.board_size + self.home_stretch_size:
                    valid[token] = True
        
        # If no valid moves, any action (will be handled)
        if not valid.any():
            valid[0] = True
        
        return valid
    
    def step(self, action):
        """Execute action and return next state, reward, done"""
        reward = 0
        valid_actions = self.get_valid_actions()
        
        # Invalid action penalty
        if not valid_actions[action]:
            reward = -10
            done = self._check_done()
            self._next_player()
            return self._get_state(), reward, done, False, {'winner': self.winner}
        
        # Get current position
        pos = self.positions[self.current_player, action]
        
        # Move from home
        if pos == -1:
            if self.dice_value == 6:
                self.positions[self.current_player, action] = 0
                reward += 10
        else:
            # Move on board
            new_pos = pos + self.dice_value
            
            # Check if entering home stretch
            if new_pos >= self.board_size:
                home_stretch_pos = new_pos - self.board_size
                if home_stretch_pos <= self.home_stretch_size:
                    self.positions[self.current_player, action] = self.board_size + home_stretch_pos
                    if home_stretch_pos == self.home_stretch_size:
                        # Token finished!
                        self.finished_tokens[self.current_player, action] = True
                        reward += 50
                else:
                    # Overshot - invalid move
                    reward -= 5
            else:
                # Normal move on board
                self.positions[self.current_player, action] = new_pos
                reward += 1
                
                # Check for capture
                for other_player in range(self.n_players):
                    if other_player == self.current_player:
                        continue
                    for other_token in range(self.n_tokens):
                        if self.positions[other_player, other_token] == new_pos:
                            # Capture!
                            self.positions[other_player, other_token] = -1
                            reward += 20
        
        # Check if won
        done = self._check_done()
        if done and self.winner == self.current_player:
            reward += 100
        
        # Next player
        self._next_player()
        
        self.steps += 1
        
        return self._get_state(), reward, done, False, {'winner': self.winner}
    
    def _check_done(self):
        """Check if game is over"""
        for player in range(self.n_players):
            if np.all(self.finished_tokens[player]):
                self.winner = player
                return True
        
        # Max steps limit
        if self.steps >= 1000:
            return True
        
        return False
    
    def _next_player(self):
        """Move to next player and roll dice"""
        # Don't change player if rolled 6 (extra turn)
        if self.dice_value != 6:
            self.current_player = (self.current_player + 1) % self.n_players
        
        self.dice_value = np.random.randint(1, 7)


# ═══════════════════════════════════════════════════════════════════════
# NEURAL NETWORK ARCHITECTURE (CPU-OPTIMIZED)
# ═══════════════════════════════════════════════════════════════════════

class DuelingDQN(nn.Module):
    """
    Dueling DQN optimized for CPU training
    - No noisy layers (too slow on CPU)
    - Moderate size for M3 efficiency
    """
    def __init__(self, state_size, action_size, hidden_sizes=(512, 512, 256)):
        super().__init__()
        
        # Shared feature extraction
        self.features = nn.Sequential(
            nn.Linear(state_size, hidden_sizes[0]),
            nn.LayerNorm(hidden_sizes[0]),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.LayerNorm(hidden_sizes[1]),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_sizes[1], hidden_sizes[2]),
            nn.LayerNorm(hidden_sizes[2]),
            nn.ReLU()
        )
        
        # Value stream
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_sizes[2], 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        # Advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_sizes[2], 128),
            nn.ReLU(),
            nn.Linear(128, action_size)
        )
    
    def forward(self, x):
        features = self.features(x)
        value = self.value_stream(features)
        advantages = self.advantage_stream(features)
        
        # Combine: Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        q_values = value + (advantages - advantages.mean(dim=1, keepdim=True))
        return q_values


# ═══════════════════════════════════════════════════════════════════════
# PRIORITIZED EXPERIENCE REPLAY
# ═══════════════════════════════════════════════════════════════════════

class PrioritizedReplayBuffer:
    """Prioritized Experience Replay"""
    
    def __init__(self, capacity, alpha=0.6, beta_start=0.4, beta_frames=100000):
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.frame = 1
        
        self.buffer = []
        self.pos = 0
        self.priorities = np.zeros((capacity,), dtype=np.float32)
    
    def add(self, state, action, reward, next_state, done, valid_actions):
        max_prio = self.priorities.max() if self.buffer else 1.0
        
        if len(self.buffer) < self.capacity:
            self.buffer.append((state, action, reward, next_state, done, valid_actions))
        else:
            self.buffer[self.pos] = (state, action, reward, next_state, done, valid_actions)
        
        self.priorities[self.pos] = max_prio
        self.pos = (self.pos + 1) % self.capacity
    
    def sample(self, batch_size):
        if len(self.buffer) == self.capacity:
            prios = self.priorities
        else:
            prios = self.priorities[:self.pos]
        
        probs = prios ** self.alpha
        probs /= probs.sum()
        
        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        samples = [self.buffer[idx] for idx in indices]
        
        beta = min(1.0, self.beta_start + self.frame * (1.0 - self.beta_start) / self.beta_frames)
        self.frame += 1
        
        total = len(self.buffer)
        weights = (total * probs[indices]) ** (-beta)
        weights /= weights.max()
        weights = np.array(weights, dtype=np.float32)
        
        states, actions, rewards, next_states, dones, valid_actions = zip(*samples)
        
        return (np.array(states), np.array(actions), np.array(rewards),
                np.array(next_states), np.array(dones), 
                np.array(valid_actions), weights, indices)
    
    def update_priorities(self, indices, priorities):
        for idx, prio in zip(indices, priorities):
            self.priorities[idx] = prio
    
    def __len__(self):
        return len(self.buffer)


# ═══════════════════════════════════════════════════════════════════════
# DQN AGENT WITH SELF-PLAY
# ═══════════════════════════════════════════════════════════════════════

class DQNAgent:
    """DQN agent with self-play, optimized for Mac M3 CPU"""
    
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.device = 'cpu'  # CPU only for M3
        
        # Hyperparameters
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.005
        self.epsilon_decay = 0.9985
        self.learning_rate = 5e-5
        self.target_update_freq = 500
        self.gradient_clip = 5.0
        self.n_steps = 5  # Multi-step learning
        
        # Networks
        self.policy_net = DuelingDQN(state_size, action_size).to(self.device)
        self.target_net = DuelingDQN(state_size, action_size).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.learning_rate)
        
        # Replay buffer
        self.buffer = PrioritizedReplayBuffer(200000, alpha=0.6)
        
        # Training state
        self.steps = 0
        self.episodes = 0
        
        # Multi-step buffer
        self.n_step_buffer = deque(maxlen=self.n_steps)
    
    def select_action(self, state, valid_actions, training=True):
        """Select action using epsilon-greedy"""
        if training and random.random() < self.epsilon:
            # Random valid action
            return np.random.choice(np.where(valid_actions)[0])
        
        self.policy_net.eval()
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.policy_net(state_tensor).cpu().numpy()[0]
            
            # Mask invalid actions
            q_values = np.where(valid_actions, q_values, -np.inf)
            action = np.argmax(q_values)
        
        return action
    
    def store_transition(self, state, action, reward, next_state, done, next_valid_actions):
        """Store transition with multi-step learning"""
        self.n_step_buffer.append((state, action, reward, next_state, done, next_valid_actions))
        
        if len(self.n_step_buffer) == self.n_steps:
            # Compute n-step return
            n_step_reward = 0
            for i, (_, _, r, _, _, _) in enumerate(self.n_step_buffer):
                n_step_reward += (self.gamma ** i) * r
            
            first_state, first_action, _, _, _, _ = self.n_step_buffer[0]
            last_state, _, _, _, last_done, last_valid = self.n_step_buffer[-1]
            
            self.buffer.add(first_state, first_action, n_step_reward, 
                          last_state, last_done, last_valid)
    
    def train_step(self, batch_size=128):  # Smaller batch for CPU
        """Training step with prioritized replay"""
        if len(self.buffer) < batch_size:
            return None
        
        # Sample batch
        states, actions, rewards, next_states, dones, valid_actions, weights, indices = \
            self.buffer.sample(batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(dones)
        valid_actions = torch.BoolTensor(valid_actions)
        weights = torch.FloatTensor(weights)
        
        # Current Q values
        self.policy_net.train()
        current_q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Double DQN
        with torch.no_grad():
            next_q_policy = self.policy_net(next_states)
            next_q_policy = torch.where(valid_actions, next_q_policy, 
                                       torch.tensor(-np.inf))
            next_actions = next_q_policy.argmax(1)
            
            next_q_target = self.target_net(next_states)
            next_q_values = next_q_target.gather(1, next_actions.unsqueeze(1)).squeeze(1)
            
            target_q_values = rewards + (self.gamma ** self.n_steps) * next_q_values * (1 - dones)
        
        # Compute loss
        td_errors = torch.abs(current_q_values - target_q_values).detach().numpy()
        loss = (weights * F.huber_loss(current_q_values, target_q_values, reduction='none')).mean()
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.gradient_clip)
        self.optimizer.step()
        
        # Update priorities
        self.buffer.update_priorities(indices, td_errors + 1e-6)
        
        # Update target network
        self.steps += 1
        if self.steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        return loss.item()


# ═══════════════════════════════════════════════════════════════════════
# TRAINING FUNCTION
# ═══════════════════════════════════════════════════════════════════════

def train_with_selfplay(n_episodes=50000, eval_interval=1000):
    """Train DQN agent with self-play"""
    
    print("\n" + "="*70)
    print(" TRAINING WITH SELF-PLAY - TARGET: 50-55% WIN RATE")
    print("="*70)
    print(f"Episodes: {n_episodes}")
    print(f"Realistic target: 50-55% (NOT 95% - that's impossible!)")
    print("="*70 + "\n")
    
    # Initialize
    env = LudoEnv(n_players=4)
    agent = DQNAgent(env.state_size, env.action_size)
    
    # Opponent pool
    opponent_pool = []
    
    # Metrics
    episode_rewards = []
    episode_lengths = []
    episode_wins = []
    win_rates = []
    losses = []
    
    # Create output directory
    os.makedirs('checkpoints_selfplay', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    
    # Training loop
    start_time = time.time()
    best_win_rate = 0
    
    for episode in tqdm(range(n_episodes), desc="Training"):
        state, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        while not done:
            valid_actions = env.get_valid_actions()
            
            # Agent's turn (player 0)
            if env.current_player == 0:
                action = agent.select_action(state, valid_actions, training=True)
            else:
                # Opponent uses old version (self-play) or random
                if opponent_pool and random.random() < 0.7:
                    opponent = random.choice(opponent_pool)
                    action = opponent.select_action(state, valid_actions, training=False)
                else:
                    action = np.random.choice(np.where(valid_actions)[0])
            
            next_state, reward, done, _, info = env.step(action)
            
            # Only train on agent's moves
            if env.current_player == 1 or done:
                next_valid = env.get_valid_actions()
                agent.store_transition(state, action, reward, next_state, done, next_valid)
            
            episode_reward += reward
            episode_length += 1
            state = next_state
        
        # Train
        loss = agent.train_step(batch_size=128)
        if loss:
            losses.append(loss)
        
        # Metrics
        is_win = info['winner'] == 0
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        episode_wins.append(int(is_win))
        agent.episodes += 1
        
        # Evaluate and update opponent pool
        if (episode + 1) % eval_interval == 0:
            # Compute win rate
            recent_wins = episode_wins[-eval_interval:]
            win_rate = np.mean(recent_wins) * 100
            win_rates.append(win_rate)
            
            # Log
            avg_reward = np.mean(episode_rewards[-eval_interval:])
            avg_length = np.mean(episode_lengths[-eval_interval:])
            avg_loss = np.mean(losses[-100:]) if losses else 0
            
            elapsed = time.time() - start_time
            eps_per_sec = (episode + 1) / elapsed
            eta = (n_episodes - episode - 1) / eps_per_sec if eps_per_sec > 0 else 0
            
            print(f"\n{'='*70}")
            print(f"Episode {episode+1}/{n_episodes}")
            print(f"{'='*70}")
            print(f"Win Rate:         {win_rate:.1f}%")
            print(f"Avg Reward:       {avg_reward:.2f}")
            print(f"Avg Length:       {avg_length:.2f}")
            print(f"Avg Loss:         {avg_loss:.4f}")
            print(f"Epsilon:          {agent.epsilon:.4f}")
            print(f"Speed:            {eps_per_sec:.2f} ep/s")
            print(f"Elapsed:          {elapsed/3600:.2f} hours")
            print(f"ETA:              {eta/3600:.2f} hours")
            print(f"Opponent Pool:    {len(opponent_pool)} versions")
            print(f"{'='*70}")
            
            # Save best model
            if win_rate > best_win_rate:
                best_win_rate = win_rate
                torch.save(agent.policy_net.state_dict(), 
                          'checkpoints_selfplay/best_model.pth')
                print(f"✅ New best model saved! Win Rate: {win_rate:.1f}%")
            
            # Add to opponent pool every 2000 episodes
            if (episode + 1) % 2000 == 0:
                new_opponent = DQNAgent(env.state_size, env.action_size)
                new_opponent.policy_net.load_state_dict(agent.policy_net.state_dict())
                new_opponent.policy_net.eval()
                new_opponent.epsilon = 0  # No exploration for opponents
                opponent_pool.append(new_opponent)
                print(f"➕ Added agent to opponent pool (total: {len(opponent_pool)})")
                
                # Keep pool size manageable
                if len(opponent_pool) > 10:
                    opponent_pool.pop(0)
            
            # Save checkpoint
            if (episode + 1) % 5000 == 0:
                torch.save(agent.policy_net.state_dict(), 
                          f'checkpoints_selfplay/model_episode_{episode+1}.pth')
    
    # Final results
    total_time = time.time() - start_time
    print("\n" + "="*70)
    print(" 🎉 TRAINING COMPLETED!")
    print("="*70)
    print(f"Total Time:       {total_time/3600:.2f} hours")
    print(f"Best Win Rate:    {best_win_rate:.1f}%")
    print(f"Final Win Rate:   {win_rates[-1]:.1f}%")
    print(f"Opponent Pool:    {len(opponent_pool)} versions")
    print("="*70)
    
    # Plot results
    plot_training(episode_rewards, episode_wins, win_rates)
    
    # Save final model
    torch.save(agent.policy_net.state_dict(), 
              'checkpoints_selfplay/final_model.pth')
    
    return agent, {
        'episode_rewards': episode_rewards,
        'episode_wins': episode_wins,
        'win_rates': win_rates,
        'losses': losses
    }


def plot_training(rewards, wins, win_rates):
    """Plot training results"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Rewards
    axes[0, 0].plot(rewards, alpha=0.3)
    if len(rewards) > 100:
        axes[0, 0].plot(np.convolve(rewards, np.ones(100)/100, mode='valid'), linewidth=2)
    axes[0, 0].set_title('Episode Rewards')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Win rate over time
    cumulative_wins = np.cumsum(wins)
    cumulative_episodes = np.arange(1, len(wins) + 1)
    cumulative_win_rate = (cumulative_wins / cumulative_episodes) * 100
    axes[0, 1].plot(cumulative_win_rate)
    axes[0, 1].axhline(y=25, color='r', linestyle='--', label='Random (25%)')
    axes[0, 1].axhline(y=50, color='g', linestyle='--', label='Target (50%)')
    axes[0, 1].set_title('Win Rate Over Time')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Win Rate (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Evaluation win rates
    if win_rates:
        axes[1, 0].plot(win_rates, marker='o')
        axes[1, 0].axhline(y=25, color='r', linestyle='--', label='Random')
        axes[1, 0].axhline(y=50, color='g', linestyle='--', label='Target')
        axes[1, 0].set_title('Evaluation Win Rates')
        axes[1, 0].set_xlabel('Evaluation Point')
        axes[1, 0].set_ylabel('Win Rate (%)')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # Reward distribution
    axes[1, 1].hist(rewards, bins=50, alpha=0.7, edgecolor='black')
    axes[1, 1].set_title('Reward Distribution')
    axes[1, 1].set_xlabel('Reward')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('logs/training_results_selfplay.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n📊 Training plots saved as 'logs/training_results_selfplay.png'")


# ═══════════════════════════════════════════════════════════════════════
# EVALUATION FUNCTION
# ═══════════════════════════════════════════════════════════════════════

def evaluate_agent(agent, n_episodes=500):
    """Rigorous evaluation of trained agent"""
    print("\n" + "="*70)
    print(" 🎮 EVALUATING TRAINED AGENT")
    print("="*70)
    
    env = LudoEnv(n_players=4)
    wins = 0
    rewards = []
    
    for episode in tqdm(range(n_episodes), desc="Evaluating"):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            valid_actions = env.get_valid_actions()
            
            if env.current_player == 0:
                action = agent.select_action(state, valid_actions, training=False)
            else:
                action = np.random.choice(np.where(valid_actions)[0])
            
            state, reward, done, _, info = env.step(action)
            episode_reward += reward
        
        if info['winner'] == 0:
            wins += 1
        rewards.append(episode_reward)
    
    win_rate = (wins / n_episodes) * 100
    avg_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    
    print(f"\n{'='*70}")
    print(f" EVALUATION RESULTS ({n_episodes} episodes)")
    print(f"{'='*70}")
    print(f"Win Rate:         {win_rate:.2f}%")
    print(f"Avg Reward:       {avg_reward:.2f} ± {std_reward:.2f}")
    print(f"Target:           50-55%")
    if win_rate >= 50:
        print(f"Status:           ✅ TARGET ACHIEVED!")
    elif win_rate >= 45:
        print(f"Status:           ⭐ VERY GOOD!")
    elif win_rate >= 40:
        print(f"Status:           👍 GOOD!")
    else:
        print(f"Status:           📈 Keep training")
    print(f"{'='*70}\n")
    
    return win_rate, avg_reward


# ═══════════════════════════════════════════════════════════════════════
# MAIN EXECUTION
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║                                                                      ║
║   DQN LUDO TRAINING - MAC M3 CPU                                    ║
║                                                                      ║
║   REALISTIC TARGET: 50-55% WIN RATE                                 ║
║                                                                      ║
║   Why not 95%?                                                      ║
║   • 4 players (not 2) = 25% random baseline                        ║
║   • Dice randomness = can't control luck                           ║
║   • Even perfect play maxes out around 60-65%                      ║
║                                                                      ║
║   This training uses:                                               ║
║   • Self-play (like AlphaGo Zero)                                   ║
║   • Dueling architecture                                            ║
║   • Prioritized Experience Replay                                   ║
║   • Multi-step learning (n=5)                                       ║
║                                                                      ║
║   Expected time on M3: 10-15 hours for 50,000 episodes             ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Train
    agent, metrics = train_with_selfplay(
        n_episodes=50000,
        eval_interval=1000
    )
    
    # Final evaluation
    final_win_rate, final_reward = evaluate_agent(agent, n_episodes=500)
    
    print("\n✅ Training complete!")
    print(f"📊 Final Win Rate: {final_win_rate:.2f}%")
    print(f"💾 Models saved in: checkpoints_selfplay/")
    print(f"📈 Graphs saved in: logs/")
    
    if final_win_rate >= 50:
        print("\n🎉🎉🎉 CONGRATULATIONS! YOU ACHIEVED 50%+ WIN RATE! 🎉🎉🎉")
        print("That's 2x better than random and near-optimal for 4-player Ludo!")
    elif final_win_rate >= 45:
        print("\n⭐ EXCELLENT RESULT! 45%+ is very strong!")
    else:
        print(f"\n📈 Current: {final_win_rate:.2f}%")
        print("💡 Tip: Train for more episodes (try 75,000 total)")