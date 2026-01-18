"""
DQN Testing Script - Use Pre-trained Model
This script LOADS a saved DQN model and tests it (no training)
"""
import argparse
import os
import sys

if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    sys.exit("Please declare the environment variable 'SUMO_HOME'")

import gymnasium as gym
from stable_baselines3 import DQN
import sumo_rl


if __name__ == "__main__":
    prs = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Test Pre-trained DQN Model"
    )
    prs.add_argument("-model", type=str, required=True, help="Path to trained model (without .zip)")
    prs.add_argument("-gui", action="store_true", default=True, help="Run with SUMO GUI")
    prs.add_argument("-seconds", type=int, default=10000, help="Simulation seconds")
    args = prs.parse_args()
    
    # Create environment
    env = gym.make(
        "sumo-rl-v0",
        net_file="sumo_rl/nets/2way-single-intersection/single-intersection.net.xml",
        route_file="sumo_rl/nets/2way-single-intersection/single-intersection-vhvh.rou.xml",
        use_gui=args.gui,
        num_seconds=args.seconds,
        min_green=10,
        max_green=50,
        sumo_warnings=False,
    )
    
    # Load the trained model
    print(f"Loading model from: {args.model}.zip")
    model = DQN.load(args.model)
    
    print(f"\n{'='*60}")
    print(f"Testing Trained DQN Model")
    print(f"{'='*60}\n")
    
    # Run the model
    obs, info = env.reset()
    done = False
    total_reward = 0
    steps = 0
    
    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        steps += 1
        
        if steps % 100 == 0:
            print(f"Step {steps}, Reward: {reward:.2f}, Total: {total_reward:.2f}")
    
    print(f"\n{'='*60}")
    print(f"✅ Testing Complete!")
    print(f"Total Steps: {steps}")
    print(f"Total Reward: {total_reward:.2f}")
    print(f"{'='*60}\n")
    
    env.close()
