# Deep Q-Network (DQN) for Ludo Game

A complete implementation of Deep Q-Network (DQN) with multiple improvements for learning to play Ludo from scratch.

## Mathematical Foundation

### 1. Q-Learning

Q-learning is a model-free reinforcement learning algorithm that learns the value of an action in a particular state.

**Q-Value Definition:**
```
Q(s,a) = Expected cumulative reward starting from state s, taking action a, and following optimal policy thereafter
```

**Bellman Optimality Equation:**
```
Q*(s,a) = E[r + γ max_a' Q*(s',a') | s,a]
```

Where:
- `s`: current state
- `a`: action taken
- `r`: immediate reward
- `s'`: next state
- `γ`: discount factor (0 < γ < 1)

### 2. Deep Q-Network (DQN)

DQN uses a neural network to approximate Q(s,a).

**Loss Function (Temporal Difference Error):**
```
L(θ) = E[(y - Q(s,a;θ))²]

where y = r + γ max_a' Q(s',a';θ⁻)
```

- `θ`: current network parameters
- `θ⁻`: target network parameters (updated slowly)

**Gradient:**
```
∇_θ L(θ) = E[(Q(s,a;θ) - y) ∇_θ Q(s,a;θ)]
```

### 3. Key Improvements Implemented

#### A. Fixed Q-Targets
- Use separate target network θ⁻ to compute target values
- Update target network every C steps: θ⁻ ← θ
- **Why?** Reduces moving target problem and stabilizes training

#### B. Double DQN
- Select action with online network: `a* = argmax_a Q(s',a;θ)`
- Evaluate action with target network: `y = r + γ Q(s',a*;θ⁻)`
- **Why?** Reduces overestimation bias in Q-values

**Mathematical Proof of Overestimation:**
```
E[max_a Q(s,a)] ≥ max_a E[Q(s,a)]
```
Due to Jensen's inequality (max is a convex function)

#### C. Dueling Architecture
```
Q(s,a) = V(s) + (A(s,a) - mean_a(A(s,a)))
```

Where:
- `V(s)`: State value function
- `A(s,a)`: Advantage function

**Why?** Separates state value from action advantages, leading to better learning

#### D. Experience Replay
- Store transitions in buffer: `D = {(s,a,r,s',done)}`
- Sample random mini-batches for training

**Benefits:**
1. Breaks correlation between consecutive samples
2. Reuses experiences multiple times
3. Stabilizes training by satisfying i.i.d. assumption

#### E. Prioritized Experience Replay
```
P(i) = (p_i)^α / Σ_k (p_k)^α

where p_i = |δ_i| + ε (TD error)
```

**Importance Sampling Weight:**
```
w_i = (N * P(i))^(-β)
```

- Samples important transitions more frequently
- Corrects bias with importance sampling

### 4. Training Algorithm

```
1. Initialize Q-network with random weights θ
2. Initialize target network θ⁻ = θ
3. Initialize replay buffer D
4. For episode = 1 to M:
   a. Initialize state s
   b. For t = 1 to T:
      - Select action: a = argmax_a Q(s,a;θ) with prob 1-ε, else random
      - Execute action a, observe reward r and next state s'
      - Store transition (s,a,r,s',done) in D
      - Sample random mini-batch from D
      - Compute target: y = r + γ max_a' Q(s',a';θ⁻)
      - Update Q-network: θ ← θ - α∇_θ[(y - Q(s,a;θ))²]
      - Every C steps: θ⁻ ← θ
      - s ← s'
```

### 5. Convergence Theory

**Theorem (Tabular Q-Learning Convergence):**
Under conditions:
1. All state-action pairs visited infinitely often
2. Learning rate satisfies: Σα_t = ∞ and Σα_t² < ∞
3. Bounded rewards

Then Q(s,a) converges to Q*(s,a) with probability 1.

**Function Approximation:**
With neural networks, convergence is not guaranteed but works well in practice with:
- Experience replay
- Target networks
- Gradient clipping
- Proper initialization

## Project Structure

```
.
├── ludo_env.py           # Ludo game environment
├── dqn_network.py        # Neural network architectures
├── replay_buffer.py      # Experience replay implementations
├── dqn_agent.py          # DQN agent with training logic
├── train.py              # Training script
├── test.py               # Testing and evaluation script
├── utils.py              # Utility functions
└── README.md             # This file
```

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install torch numpy matplotlib gymnasium tqdm seaborn
```

## Usage

### Training

```python
python train.py
```

This will:
1. Train DQN agent for 2000 episodes
2. Save checkpoints every 100 episodes
3. Save best model based on average reward
4. Generate training plots
5. Save metrics to JSON

### Custom Configuration

```python
config = {
    'learning_rate': 1e-4,        # Adam learning rate
    'gamma': 0.99,                # Discount factor
    'epsilon_start': 1.0,         # Initial exploration rate
    'epsilon_end': 0.01,          # Final exploration rate
    'epsilon_decay': 0.995,       # Epsilon decay rate
    'target_update_freq': 1000,   # Steps between target updates
    'buffer_size': 50000,         # Replay buffer size
    'batch_size': 64,             # Mini-batch size
    'use_double_dqn': True,       # Use Double DQN
    'use_dueling': True,          # Use Dueling architecture
    'use_prioritized_replay': False,  # Use PER
    'gradient_clip': 10.0,        # Gradient clipping threshold
}
```

### Testing

```python
python test.py --model checkpoints/best_model.pth --episodes 100
```

### Evaluation

```python
from ludo_env import LudoEnv
from dqn_agent import DQNAgent

# Load trained agent
env = LudoEnv(n_players=4)
agent = DQNAgent(state_size=66, action_size=4, device='cpu')
agent.load('checkpoints/best_model.pth')

# Evaluate
state, _ = env.reset()
done = False

while not done:
    valid_actions = env.get_valid_action_mask()
    action = agent.select_action(state, valid_actions, training=False)
    state, reward, done, _, info = env.step(action)
    env.render()
```

## Architecture Details

### Network Architecture

```
Standard DQN:
Input(66) → FC(256) → ReLU → FC(256) → ReLU → FC(128) → ReLU → Output(4)

Dueling DQN:
Input(66) → FC(256) → ReLU → FC(256) → ReLU
                                            ├→ Value Stream → V(s)
                                            └→ Advantage Stream → A(s,a)
Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
```

### State Representation (66 dimensions)

```
- Player positions: 4 players × 4 tokens = 16 values
  - -1: In home
  - 0-51: On main board
  - 52-56: In home stretch
  - 57: Finished
- Current player: 1 value (0-3)
- Dice value: 1 value (1-6)
```

### Action Space

4 discrete actions (one for each token)

### Reward Structure

```
- Move token: +1
- Bring token out of home: +10
- Capture opponent token: +20
- Token reaches finish: +50
- Win game: +100
- Invalid move: -10
```

## Hyperparameter Tuning

### Learning Rate (α)
- Too high: unstable training, oscillations
- Too low: slow convergence
- Recommended: 1e-4 to 1e-3
- Use learning rate scheduling for better results

### Discount Factor (γ)
- γ = 0: Only immediate rewards matter
- γ = 1: All future rewards equally important
- Recommended: 0.95 - 0.99 for Ludo (long-term planning needed)

### Exploration Rate (ε)
- Start high (1.0) for exploration
- Decay to low value (0.01) for exploitation
- Decay schedule important for performance

### Buffer Size
- Larger: More diverse experiences, slower sampling
- Smaller: Less diverse, faster sampling
- Recommended: 10,000 - 100,000 for Ludo

### Batch Size
- Larger: More stable gradients, slower training
- Smaller: Noisier gradients, faster training
- Recommended: 32 - 128

## Performance Metrics

### Training Metrics
- Episode reward
- Episode length
- Win rate
- Average Q-value
- Loss value
- Epsilon value

### Evaluation Metrics
- Average reward ± std
- Win rate against random/rule-based opponents
- Average game length
- Action distribution

## Expected Results

After 2000 episodes of training:
- Win rate: 35-45% (vs 25% random baseline)
- Average episode reward: 150-250
- Convergence: Around episode 1000-1500

## Troubleshooting

### Low Win Rate
1. Increase training episodes
2. Adjust reward structure
3. Try different network architectures
4. Tune hyperparameters

### Unstable Training
1. Reduce learning rate
2. Increase batch size
3. Use gradient clipping
4. Increase target update frequency

### Slow Convergence
1. Increase learning rate (carefully)
2. Use prioritized replay
3. Try multi-step returns
4. Adjust epsilon decay

## Advanced Features

### Multi-Step Returns
```
R_t^n = Σ_{k=0}^{n-1} γ^k r_{t+k} + γ^n max_a Q(s_{t+n},a)
```

### Noisy Networks
Replace ε-greedy with learned parametric noise:
```
y = (μ_w + σ_w ⊙ ε_w)x + μ_b + σ_b ⊙ ε_b
```

## References

1. Mnih et al. (2015) - "Human-level control through deep reinforcement learning"
2. van Hasselt et al. (2016) - "Deep Reinforcement Learning with Double Q-learning"
3. Wang et al. (2016) - "Dueling Network Architectures for Deep Reinforcement Learning"
4. Schaul et al. (2016) - "Prioritized Experience Replay"
5. Sutton & Barto (2018) - "Reinforcement Learning: An Introduction"

## License

MIT License

## Contributing

Contributions welcome! Please feel free to submit a Pull Request.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{dqn_ludo,
  title={Deep Q-Network Implementation for Ludo},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/dqn-ludo}
}
```

## Contact

For questions or issues, please open an issue on GitHub.
