import pygame
import numpy as np
import sys
import random 
from collections import deque


class ReplayBuffer:
    def __init__(self, capacity=10000):
        #'forgetting' old memories
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        # state and next_state are stored as numpy arrays
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        # random.sample ensures the data is shuffled and not in the order it was collected
        batch = random.sample(self.buffer, batch_size)
        
        state, action, reward, next_state, done = zip(*batch)
        
        return (np.array(state), 
                np.array(action), 
                np.array(reward, dtype=np.float32), 
                np.array(next_state), 
                np.array(done, dtype=np.uint8))

    def __len__(self):
        return len(self.buffer)


class CartPoleEnv:
    """
    Inverted Pendulum (CartPole) physics simulator.
    State: [x, x_dot, theta, theta_dot]
    """
    
    def __init__(self):
        # Physical constants
        self.gravity = 9.81
        self.mass_cart = 1.0
        self.mass_pole = 0.1
        self.total_mass = self.mass_cart + self.mass_pole
        self.pole_length = 1.0  # Half-length of the pole
        self.pole_mass_length = self.mass_pole * self.pole_length
        
        # Damping coefficients (friction/air resistance)
        self.cart_damping = 0.1  # Cart friction
        self.pole_damping = 0.1  # Pole/joint friction
        
        # Simulation parameters
        self.dt = 0.02  # Time step for Euler integration
        
        # State boundaries
        self.terminal_angle = np.radians(45) # 45 degrees from vertical 
        self.terminal_x = 2.4
        
        # Initialize state
        self.state = None
        self.reset()
    
    def reset(self):
        """Reset to upright position with small random tilt."""
        self.state = np.array([
            0.0,  # x
            0.0,  # x_dot
            np.random.uniform(-0.05, 0.05),  # theta (small random tilt)
            0.0   # theta_dot
        ])
        return self.state.copy()
    
    def step(self, force):
        """
        Apply force to cart and update state using Euler integration.
        """
        x, x_dot, theta, theta_dot = self.state
        
        # Cart-pole equations of motion
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        
        # Calculate angular acceleration
        temp = (force + self.pole_mass_length * theta_dot**2 * sin_theta) / self.total_mass
        theta_acc = (self.gravity * sin_theta - cos_theta * temp) / \
                    (self.pole_length * (4.0/3.0 - self.mass_pole * cos_theta**2 / self.total_mass))
        
        # Calculate cart acceleration
        x_acc = temp - self.pole_mass_length * theta_acc * cos_theta / self.total_mass
        
        # Apply damping (friction/air resistance)
        x_acc -= self.cart_damping * x_dot / self.total_mass
        theta_acc -= self.pole_damping * theta_dot / (self.mass_pole * self.pole_length**2)
        
        # Euler integration
        x = x + self.dt * x_dot
        x_dot = x_dot + self.dt * x_acc
        theta = theta + self.dt * theta_dot
        theta_dot = theta_dot + self.dt * theta_acc
        
        self.state = np.array([x, x_dot, theta, theta_dot])
        
        # Check termination conditions
        done = bool(abs(theta) > self.terminal_angle or abs(x) > self.terminal_x)

        if not done: 
            reward = 1.0 - (abs(theta) / self.terminal_angle) # 0 to 1 reward based on pole angle
        else:
            reward = -10 # penalty for failure (pole falling or cart going off screen)
        
        return self.state.copy(), reward, done, {}


class CartPoleVisualizer:
    """Pygame visualization for CartPole."""
    
    def __init__(self, width=800, height=400):
        pygame.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Inverted Pendulum Simulation")
        self.clock = pygame.time.Clock()
        
        # Visual parameters
        self.cart_width = 50
        self.cart_height = 30
        self.pole_length_pixels = 100  # Visual length of pole
        
        # Colors
        self.bg_color = (255, 255, 255)
        self.cart_color = (50, 50, 200)
        self.pole_color = (200, 50, 50)
        self.track_color = (100, 100, 100)
        
        # Font for text (optional - may fail on some systems)
        self.font = None
        try:
            self.font = pygame.font.SysFont('arial', 24)
        except:
            pass  # Font not available, will skip text rendering
    
    def world_to_screen(self, x):
        """Convert world x-coordinate to screen pixels."""
        # Scale and center
        scale = 150  # pixels per world unit
        screen_x = self.width / 2 + x * scale
        return screen_x
    
    def draw(self, state):
        """Draw the cart and pole."""
        self.screen.fill(self.bg_color)
        
        x, x_dot, theta, theta_dot = state
        
        # Draw track
        track_y = self.height * 2 / 3
        pygame.draw.line(self.screen, self.track_color, 
                (50, track_y), (self.width - 50, track_y), 2)
        
        # Cart position on screen
        cart_x = self.world_to_screen(x)
        cart_y = track_y
        
        # Draw cart
        cart_rect = pygame.Rect(
            cart_x - self.cart_width / 2,
            cart_y - self.cart_height / 2,
            self.cart_width,
            self.cart_height
        )
        pygame.draw.rect(self.screen, self.cart_color, cart_rect)
        
        # Draw pole
        pole_end_x = cart_x + self.pole_length_pixels * np.sin(theta)
        pole_end_y = cart_y - self.pole_length_pixels * np.cos(theta)
        pygame.draw.line(self.screen, self.pole_color,
                        (cart_x, cart_y),
                        (pole_end_x, pole_end_y), 4)
        
        # Draw pole pivot point
        pygame.draw.circle(self.screen, (0, 0, 0), (int(cart_x), int(cart_y)), 5)
        
        # Display instructions (if font available)
        if self.font:
            text = self.font.render("← → to control | ESC to quit", True, (0, 0, 0))
            self.screen.blit(text, (10, 10))
        
        pygame.display.flip()
    
    def draw_reset_message(self):
        """Draw reset message."""
        if self.font:
            text = self.font.render("RESET!", True, (255, 0, 0))
            text_rect = text.get_rect(center=(self.width / 2, self.height / 2))
            self.screen.blit(text, text_rect)
        pygame.display.flip()
    
    def close(self):
        """Close the pygame window."""
        pygame.quit()


def main():
    # Create environment, replay buffer and visualizer
    env = CartPoleEnv()
    viz = CartPoleVisualizer()
    memory = ReplayBuffer(capacity=10000)
    
    # Simulation parameters
    force_magnitude = 10.0
    running = True
    
    print("Controls:")
    print("  Left Arrow  - Apply force to the left")
    print("  Right Arrow - Apply force to the right")
    print("  R - Reset to upright position")
    print("  ESC - Quit")
    print("\nGoal: Keep the pole upright!")
    
    try:
        while running:
            # Handle events
            force = 0.0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        env.reset()
                        viz.draw_reset_message()
                        pygame.time.wait(200)  # Brief pause to show reset message
            
            # Check continuous key presses
            keys = pygame.key.get_pressed()
            if keys[pygame.K_LEFT]:
                force = -force_magnitude
            elif keys[pygame.K_RIGHT]:
                force = force_magnitude

            # Current state before taking action
            state = env.state.copy()

            # Map force to a discrete action for replay memory
            # 0 = left/no-force, 1 = right
            action = 1 if force > 0 else 0
            
            # Step sim
            next_state, reward, done, _ = env.step(force)

            # Store experience in replay buffer
            memory.push(state, action, reward, next_state, done)

            # Sample once enough experience is collected
            if len(memory) > 64:
                # TODO: AI Samples batch 
                pass
            
            # Draw current state
            viz.draw(next_state)
            
            # Auto-reset only if cart goes off screen
            if done:
                env.reset()
            
            # Control frame rate
            viz.clock.tick(50)  # 50 FPS
    
    finally:
        viz.close()
        sys.exit()


if __name__ == "__main__":
    main()
