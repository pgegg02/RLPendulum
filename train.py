import matplotlib.pyplot as plt
import sys
import pygame
from cartpole_sim import CartPoleEnv, CartPoleVisualizer
from model import DQNAgent  

def main():
    # Create environment, replay buffer and visualizer
    env = CartPoleEnv()
    viz = CartPoleVisualizer()
    agent = DQNAgent(state_dim=4, action_dim=2)
    
    # Live Plot
    plt.ion() # Turn on interactive mode
    fig, ax = plt.subplots()
    scores = []
    ax.set_title("Training Progress")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    line, = ax.plot(scores)
    
    episodes = 600
    
    try: 
        for e in range(episodes):
            state = env.reset()
            episode_reward = 0
            done = False
    
            while not done:
                    
                for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            pygame.quit(); sys.exit()
                        
                # Agent makes decision based on current state
                action = agent.select_action(state)
                next_state, reward, done, _ = env.step(10.0 if action == 1 else -10.0) # Translate action to force
                agent.memory.push(state, action, reward, next_state, done)
                agent.train()
                
                state = next_state
                episode_reward += reward
                
                viz.draw(state)
                viz.clock.tick(60)
                
            # Update live plot 
            scores.append(episode_reward)
            line.set_xdata(range(len(scores)))
            line.set_ydata(scores)
            ax.relim()
            ax.autoscale_view()
            plt.draw()
            plt.pause(0.001)
                
            print(f"Episode: {e}/{episodes}, Score: {episode_reward:.1f}, Epsilon: {agent.epsilon:.2f}")
            
    finally:
        plt.ioff() 
        plt.show() 
        viz.close()
            
            
if __name__ == "__main__":
    main()
