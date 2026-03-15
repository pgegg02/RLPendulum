import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import random 
from cartpole_sim import ReplayBuffer


class DQNBrain(nn.Module):
    def __init__(self, state_dim=4, action_dim=2):
        super(DQNBrain, self).__init__()
        # A simple Multi-Layer Perceptron (MLP)
        self.fc1 = nn.Linear(state_dim, 64) # Input Layer: [x, x_dot, theta, theta_dot]
        self.fc2 = nn.Linear(64, 64) # Hidden Layer: 
        self.fc3 = nn.Linear(64, action_dim) # Output Layer: Values for each action (left, right)
        
    def forward(self, x):
        # x is the state [x, x_dot, theta, theta_dot]
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        # No activation on the last layer! We want raw Q-values.
        return self.fc3(x)
    

class DQNAgent:
    def __init__(self, state_dim=4, action_dim=2):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_net = DQNBrain(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=1e-3)
        self.memory = ReplayBuffer(10000)
        
        # Hyperparameters
        self.batch_size = 64
        self.gamma = 0.99  
        self.epsilon = 1.0 
        self.epsilon_decay = 0.995 # Reduce epsilon to encourage more exploitation over time
        self.epsilon_min = 0.01 # Epsilon should never go to zero to maintain some exploration

    def select_action(self, state):
        # Epsilon-greedy action selection ("weither or not to guess next move or use brain")
        if random.random() < self.epsilon:
            return random.randrange(2) # Return 0 or 1 randomly
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor)
            return q_values.argmax().item() # Return the index of the highest value
        
    def train(self):
        if len(self.memory) < self.batch_size:
            return # Not enough data to train yet 
        
        # 1. Sample a random batch from buffer
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        # 2. Convert to Tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        # 3. Calculate current predictions 
        current_q = self.policy_net(states).gather(1, actions)

        # 4. Calculate target values (reality)
        with torch.no_grad():
            max_next_q = self.policy_net(next_states).max(1)[0]
            target_q = rewards + (1 - dones) * self.gamma * max_next_q

        # 5. Compute Loss and Optimize
        loss = F.mse_loss(current_q.squeeze(), target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # 6. Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay