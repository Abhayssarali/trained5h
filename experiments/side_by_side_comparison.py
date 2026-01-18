"""
Side-by-Side Comparison Script for SUMO-RL
Runs Fixed Time and Trained DQN Model simultaneously in two GUI windows.
"""
import os
import sys
import argparse
import gymnasium as gym
from stable_baselines3 import DQN
import sumo_rl

# Fix for Windows OMP Error
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    sys.exit("Please declare the environment variable 'SUMO_HOME'")

def run_simultaneous_comparison(model_path, steps=5000):
    """Runs a Fixed Time and a DQN simulation side-by-side"""
    
    net_file = "sumo_rl/nets/2way-single-intersection/single-intersection.net.xml"
    route_file = "sumo_rl/nets/2way-single-intersection/single-intersection-vhvh.rou.xml"
    
    import time
    seed = 42
    
    # Instance 1: Fixed Time
    print("Launching Fixed Time Environment...")
    env_fixed = gym.make(
        "sumo-rl-v0",
        net_file=net_file,
        route_file=route_file,
        use_gui=True,
        num_seconds=steps * 5,
        fixed_ts=True,
        sumo_seed=seed
    )
    
    time.sleep(2) # Brief delay to allow first GUI to initialize
    
    # Instance 2: DQN Agent
    print("Launching DQN Agent Environment...")
    env_dqn = gym.make(
        "sumo-rl-v0",
        net_file=net_file,
        route_file=route_file,
        use_gui=True,
        num_seconds=steps * 5,
        fixed_ts=False,
        sumo_seed=seed
    )
    
    # Load the trained model
    model = DQN.load(model_path, env=env_dqn)
    
    print("\nStarting Side-by-Side Comparison...")
    print("Window 1: Fixed Time (Label: fixed_instance)")
    print("Window 2: Trained DQN Agent (Label: dqn_instance)")
    
    obs_fixed, info_fixed = env_fixed.reset()
    obs_dqn, info_dqn = env_dqn.reset()
    
    done_fixed = False
    done_dqn = False
    step_count = 0
    
    while step_count < steps and not (done_fixed or done_dqn):
        # Step Fixed
        # SumoRL's fixed_ts=True handles internal logic, but we still call step
        # Note: If single-agent=True, a dummy action is required
        _, _, term_f, trunc_f, info_f = env_fixed.step(0) 
        done_fixed = term_f or trunc_f
        
        # Step DQN
        action, _ = model.predict(obs_dqn, deterministic=True)
        obs_dqn, r_d, term_d, trunc_d, info_d = env_dqn.step(action)
        done_dqn = term_d or trunc_d
        
        step_count += 1
        
        if step_count % 100 == 0:
            wf = info_f.get('system_total_waiting_time', 0)
            wd = info_d.get('system_total_waiting_time', 0)
            print(f"Step {step_count}/{steps} | Fixed Wait: {wf:.1f} | DQN Wait: {wd:.1f}")
            
    print("\nComparison finished.")
    env_fixed.close()
    env_dqn.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Side-by-side visual comparison")
    parser.add_argument("-model", type=str, required=True, help="Path to the trained model zip file")
    parser.add_argument("-steps", type=int, default=1000, help="Number of simulation steps")
    args = parser.parse_args()
    
    if not os.path.exists(args.model + (".zip" if not args.model.endswith(".zip") else "")):
        # Check if user provided path without .zip (DQN.load usually handles it, but we check for existence here)
        alt_path = args.model + ".zip"
        if not os.path.exists(alt_path):
            print(f"Error: Model file {args.model} not found.")
            sys.exit(1)
            
    run_simultaneous_comparison(args.model, steps=args.steps)
