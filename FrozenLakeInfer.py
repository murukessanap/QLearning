import gymnasium as gym
import pickle 
import numpy as np

with open("frozenpath.pkl","rb") as f:
    Q = pickle.load(f)

# Initialise the environment
env = gym.make("FrozenLake-v1", render_mode="human", is_slippery=False)

# Reset the environment to generate the first observation
state, info = env.reset(seed=42)
for _ in range(10):
    done = False
    while not done:
        # this is where you would insert your policy
        action = np.argmax(Q[state])

        # step (transition) through the environment with the action
        # receiving the next observation, reward and if the episode has terminated or truncated
        state, reward, terminated, truncated, info = env.step(action)

        # If the episode has ended then we can reset to start a new episode
        done = terminated or truncated
        if done:
            state, info = env.reset()

env.close()