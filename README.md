# CartPole DQN

A compact, dependency-light implementation of **Deep Q-Learning (DQN)** in PyTorch that learns to balance a pole on a cart in Gymnasium's `CartPole-v1` environment.

The whole agent lives in a single file, `cartpole_dqn.py`, and is meant to be easy to read, tweak and learn from.

## About this project

This repository is a **study project** created to understand how **Deep Q-Networks (DQN)** and **reinforcement learning** work in practice. It is not a production-ready library or a benchmark: the goal is to implement the core ideas (a Q-network, exploration, experience replay, target networks and the Bellman update) from scratch, keep the code small and heavily commented, and see how each piece affects learning on a simple problem.

## Features

- Fully connected Q-network (2 hidden layers)
- Experience replay buffer
- Epsilon-greedy exploration with per-episode decay
- Target network with **soft (Polyak) updates**
- Huber loss and gradient clipping for stable training
- Periodic greedy evaluation (no exploration)
- Automatic saving of the best model
- Early stopping once the environment is considered solved
- `--watch` mode to see the trained agent play

## Requirements

- Python 3.9+
- [PyTorch](https://pytorch.org/)
- [Gymnasium](https://gymnasium.farama.org/)
- NumPy

```bash
pip install torch numpy gymnasium
```

A GPU is used automatically if available, but CartPole trains fine on CPU.

## Usage

Train the agent:

```bash
python cartpole_dqn.py
```

Watch the best saved model play 5 episodes in a window:

```bash
python cartpole_dqn.py --watch
```

Example training output:

```
Episodio   10 | entrenamiento   18.4 | evaluacion   9.5 | eps 0.904
Episodio   20 | entrenamiento   21.2 | evaluacion  42.3 | eps 0.818
...
Resuelto en 230 episodios
Mejor evaluacion: 500.0 | modelo guardado en cartpole_dqn.pt
```

*(Numbers are illustrative; results vary between runs. Log messages are in Spanish.)*

## The environment

`CartPole-v1` is a classic control problem:

| | |
|---|---|
| **Observation** | 4 continuous values: cart position, cart velocity, pole angle, pole angular velocity |
| **Actions** | 2 discrete: push the cart left (0) or right (1) |
| **Reward** | +1 for every step the pole stays upright |
| **Episode ends** | Pole falls past ~12°, cart leaves the track (*terminated*), or 500 steps are reached (*truncated*) |

The maximum score is therefore **500**.

## How it works

### 1. The neural network

The Q-network maps a state to one Q-value per action:

```
Input (4)  ->  Linear(256) + ReLU  ->  Linear(256) + ReLU  ->  Output (2)
```

The action with the highest Q-value is the one the agent considers best. Two copies of this network are created:

- **Policy network**: the one being trained and used to act.
- **Target network**: a slowly-moving copy used to compute stable learning targets.

### 2. Epsilon-greedy exploration

At every step the agent either:

- takes a **random action** with probability `epsilon`, or
- takes the **greedy action** `argmax Q(s, a)` from the policy network.

`epsilon` starts at `1.0` (fully random) and is multiplied by `0.99` after every episode until it reaches `0.01`.

### 3. Experience replay

Each transition `(state, action, reward, next_state, terminated)` is stored in a buffer of up to 100,000 entries. Once the buffer holds at least one batch, every environment step samples a random mini-batch of 128 transitions to learn from. Random sampling breaks the correlation between consecutive steps and lets the agent reuse past experience.

### 4. The learning step

For each sampled batch the agent computes:

- The current estimate: `Q(s, a)` from the policy network.
- The Bellman target:

  ```
  target = r + gamma * max_a' Q_target(s', a') * (1 - terminated)
  ```

The loss is the **Huber (smooth L1) loss** between the two, minimised with **Adam**. Gradients are clipped to a norm of 10 to avoid destabilising updates.

> **Note on `terminated` vs `truncated`:** only a real termination (pole fell, cart out of bounds) cuts off the future reward in the Bellman target. Hitting the 500-step time limit is *truncation*, so the agent still bootstraps from the next state. This is the correct treatment and avoids teaching the agent that reaching the time limit is "bad".

### 5. Soft target network updates

After every step, the target network moves a small fraction towards the policy network:

```
target_params <- (1 - TAU) * target_params + TAU * policy_params
```

with `TAU = 0.005`. This is smoother than copying the weights every N steps and keeps training stable.

### 6. Evaluation and model saving

Training scores are noisy because of exploration, so every 10 episodes the policy is evaluated for 10 episodes in a separate environment **with no exploration** (pure greedy). Then:

- If the evaluation score is the best so far, the weights are saved to `cartpole_dqn.pt`.
- If the evaluation score is at least `490`, the task is considered solved and training stops.

## Hyperparameters

All hyperparameters are constants at the top of `cartpole_dqn.py`.

| Name | Default | Description |
|---|---|---|
| `EPISODES` | 1000 | Maximum number of training episodes |
| `GAMMA` | 0.99 | Discount factor |
| `LR` | 3e-4 | Adam learning rate |
| `BATCH_SIZE` | 128 | Transitions per gradient update |
| `BUFFER_SIZE` | 100,000 | Replay buffer capacity |
| `HIDDEN` | 256 | Neurons per hidden layer |
| `EPS_START` | 1.0 | Initial exploration rate |
| `EPS_END` | 0.01 | Minimum exploration rate |
| `EPS_DECAY` | 0.99 | Epsilon multiplier applied each episode |
| `TAU` | 0.005 | Soft-update rate of the target network |
| `SOLVED_SCORE` | 490 | Mean evaluation score at which training stops |
| `EVAL_EVERY` | 10 | Episodes between evaluations |
| `EVAL_EPISODES` | 10 | Episodes per evaluation |
| `LOG_WINDOW` | 50 | Window for the printed training average |
| `MODEL_PATH` | `cartpole_dqn.pt` | Where the best model is saved |

## Code structure

| Function | Purpose |
|---|---|
| `make_network` | Builds the MLP Q-network |
| `to_tensor` | Converts data to a tensor on the right device |
| `evaluate` | Runs greedy episodes and returns the mean score |
| `train` | Main DQN training loop |
| `watch` | Loads the saved model and renders 5 episodes |
