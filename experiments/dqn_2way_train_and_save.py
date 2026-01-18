"""
DQN Training Script for 2-Way Single Intersection
This script trains a DQN agent and SAVES the model for future use.
Includes Checkpointing to save progress periodically.
"""
import argparse
import os
import sys
from datetime import datetime

if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    sys.exit("Please declare the environment variable 'SUMO_HOME'")

import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
import sumo_rl


class TrainingProgressCallback(BaseCallback):
    """Callback to print training progress"""
    def __init__(self, verbose=1):
        super().__init__(verbose)
        
    def _on_step(self) -> bool:
        return True
    
    def _on_rollout_end(self) -> None:
        if self.verbose > 0:
            print(f"Timesteps: {self.num_timesteps}")


if __name__ == "__main__":
    prs = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="DQN Agent for 2-Way Single Intersection with Model Saving"
    )
    prs.add_argument("-timesteps", type=int, default=100000, help="Total training timesteps")
    prs.add_argument("-model_name", type=str, default="dqn_2way", help="Name prefix for saved model")
    prs.add_argument("-gui", action="store_true", default=False, help="Run with SUMO GUI")
    prs.add_argument("-load", type=str, default=None, help="Path to pre-trained model to continue training")
    prs.add_argument("-save_freq", type=int, default=10000, help="Save checkpoint every N steps")
    args = prs.parse_args()
    
    # Create environment
    env = gym.make(
        "sumo-rl-v0",
        net_file="sumo_rl/nets/2way-single-intersection/single-intersection.net.xml",
        route_file="sumo_rl/nets/2way-single-intersection/single-intersection-vhvh.rou.xml",
        use_gui=args.gui,
        num_seconds=100000,
        min_green=10,
        max_green=50,
        sumo_warnings=False,
    )
    
    # Create models directory if it doesn't exist
    os.makedirs("trained_models", exist_ok=True)
    
    # Create or load model
    if args.load:
        print(f"Loading pre-trained model from: {args.load}")
        model = DQN.load(args.load, env=env)
        print("Continuing training from loaded model...")
    else:
        print("Creating new DQN model...")
        model = DQN(
            env=env,
            policy="MlpPolicy",
            learning_rate=1e-3,
            learning_starts=0,
            train_freq=1,
            target_update_interval=500,
            exploration_initial_eps=0.05,
            exploration_final_eps=0.01,
            verbose=1,
        )
    
    # Setup Callbacks
    progress_callback = TrainingProgressCallback(verbose=1)
    
    checkpoint_callback = CheckpointCallback(
        save_freq=args.save_freq,
        save_path='./trained_models/',
        name_prefix=args.model_name
    )
    
    # Train the model
    print(f"\n{'='*60}")
    print(f"Starting DQN Training for {args.timesteps} timesteps")
    print(f"Auto-saving every {args.save_freq} steps to ./trained_models/")
    print(f"{'='*60}\n")
    
    model.learn(total_timesteps=args.timesteps, callback=[progress_callback, checkpoint_callback])
    
    # Save the FINAL trained model
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = f"trained_models/{args.model_name}_FINAL_{timestamp}"
    model.save(model_path)
    
    print(f"\n{'='*60}")
    print(f"✅ FINAL Model saved successfully to: {model_path}.zip")
    print(f"{'='*60}\n")
    
    # Save model info
    info_path = f"{model_path}_info.txt"
    with open(info_path, 'w') as f:
        f.write(f"Model: {args.model_name}\n")
        f.write(f"Training Timesteps: {args.timesteps}\n")
        f.write(f"Trained on: {timestamp}\n")
        f.write(f"Network: 2-way-single-intersection\n")
        f.write(f"Algorithm: DQN\n")
    
    print(f"Model info saved to: {info_path}")
    print(f"\nTo use this model later, run:")
    print(f"python experiments/dqn_2way_test.py -model {model_path}")
    
    env.close()
