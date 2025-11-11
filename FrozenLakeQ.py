import gymnasium as gym
import random
import numpy as np
import pickle

def is_invalid_action(state, action, ncol=4, nrow=4):
    row, col = divmod(state, ncol)
    
    # 0=Left, 1=Down, 2=Right, 3=Up
    if action == 0 and col == 0:         # Left edge
        return True
    elif action == 1 and row == nrow-1:  # Bottom edge
        return True
    elif action == 2 and col == ncol-1:  # Right edge
        return True
    elif action == 3 and row == 0:       # Top edge
        return True
    return False

env = gym.make("FrozenLake-v1",is_slippery=False)

epsilon=1
e_decay = 0.0001
flag=False
Q=np.zeros((16,4))
state, info = env.reset(seed=42)
for n in range(15000):
    done=False
    
    while not done:
        if epsilon > random.random():
           action = env.action_space.sample()
        else:
           action = np.argmax(Q[state,:])

        nextstate, reward, terminated, truncated, info = env.step(action)
        
        Q[state,action] += 0.9*(reward + 0.9*np.max(Q[nextstate,:]) - Q[state,action])
              
        state = nextstate
        
        done = terminated or truncated
        if done:
            state, info = env.reset()
    
    print(f"Episode {n}: total reward: {reward}")
    epsilon = max(0.1, epsilon-e_decay)
    
    with open("frozenpath.pkl","wb") as f:
        pickle.dump(Q,f)

env.close()