# Inverted Pendulum Reinforced Learning

This project implements a Reinforcement Learning (RL) agent trained to solve the classic Inverted Pendulum (CartPole) problem. The agent learns to balance a pole on a motorized cart by applying discrete force impulses, derived entirely from raw experience rather than pre-defined physics rules.

## Key Components

### 1. The Environment
**Custom physics engine using Python and Pygame.**

- **State Space**: A 4-dimensional vector representing [x,x˙,θ,θ˙] (Cart position/velocity and Pole angle/angular velocity).

- **Physics**: Implemented using Euler integration to simulate gravity, mass, and friction.

- **Reward System**: The agent receives a +1 reward for every frame the pole remains upright (<45∘)

### 2. The Brain (The DQN)

**Deep Q-Network (DQN) built in PyTorch.**

- **Architecture**: A Multi-Layer Perceptron (MLP) with ReLU activations.

- **Function**: Instead of predicting the next state, the network predicts the Q-Value (expected future reward) for each possible action (Left or Right).

### 3. The Learning Mechanism (The "Cognition")

**Three core RL concepts:**

- **Experience Replay**: A buffer that stores past experiences, allowing the agent to "study" random batches of data to break temporal correlations and ensure stable training.

- **Epsilon-Greedy Strategy**: A decay mechanism that manages the Exploration-Exploitation tradeoff. The agent starts by exploring randomly and gradually transitions into an expert that relies on its neural network.

- **Bellman Equation**: The agent updates its weights by comparing its current predictions against a "Target" derived from immediate rewards plus the discounted value of the next state.

## Issues along the way 

### The Forgetting Problem:

![The Forgetting Problem](images/forgetting.png)

## Usage

### Installation 

Setup venv with python version 3.12:

```bash
python3.12 -m venv .venv
```

Install dependencies: 

```bash
source .venv/bin/activate && pip install -r requirements.txt
```

### Visualize the Agents Training 


```bash
python train.py
```
