"""
Script to Compare Fixed-Time vs Trained DQN Agent
Runs two simulations and plots the cumulative waiting time comparison.
"""
import os
import sys

# Fix for Windows OMP Error
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import gymnasium as gym
from stable_baselines3 import DQN
import sumo_rl

if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    sys.exit("Please declare the environment variable 'SUMO_HOME'")

def run_simulation(env, model=None, steps=1000):
    """Runs a simulation and returns waiting times per step"""
    obs, info = env.reset()
    done = False
    waiting_times = []
    step = 0
    
    print(f"Running simulation ({'DQN' if model else 'Fixed'})...")
    
    while step < steps:
        if model:
            action, _ = model.predict(obs, deterministic=True)
        else:
            action = 0 # Dummy action for fixed time (env handles it if configured or we just step)
            # Actually, standard SumoEnv expects actions. 
            # If fixed, we should probably set 'fixed_ts' in env or just let it run.
            # But SumoEnv expect actions.
            # For fixed time comparison, usually we rely on validity of 'delta_time' 
            # OR we simply don't provide actions if the env is configured as fixed?
            # Let's use the standard "action=0" which might settle to a pattern, 
            # BUT: The best way to simulate "Fixed" in SumoRL is often just stepping without changing phase 
            # OR using a dedicated fixed-time script.
            # Let's assume we pass Empty dictionary actions if we want it to run default logic?
            # No, 'action' is required.
            pass
            
        # Re-thinking: SumoRL env expects actions to change phases.
        # If we want a pure Fixed Time baseline, we usually use the '-fixed' flag in ql_ script
        # which runs:  _, _, done, _ = env.step({})
        
        if model:
            s, r, terminated, truncated, info = env.step(action)
        else:
            # Fixed time simulation
            s, r, terminated, truncated, info = env.step({})
            
        done = terminated or truncated
        
        # Collect metric: System Total Waiting Time
        # info dict contains 'system_total_waiting_time'
        waiting_times.append(info['system_total_waiting_time'])
        step += 1
        
    return waiting_times

if __name__ == "__main__":
    prs = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Compare Fixed vs DQN"
    )
    prs.add_argument("-model", type=str, required=True, help="Path to trained DQN model")
    prs.add_argument("-steps", type=int, default=2000, help="Simulation steps")
    prs.add_argument("-gui", action="store_true", default=False, help="Show GUI")
    args = prs.parse_args()
    
    # 1. Run Fixed Time Simulation
    print("\n--- Starting Fixed Time Simulation ---")
    env_fixed = gym.make(
        "sumo-rl-v0",
        net_file="sumo_rl/nets/2way-single-intersection/single-intersection.net.xml",
        route_file="sumo_rl/nets/2way-single-intersection/single-intersection-vhvh.rou.xml",
        use_gui=args.gui,
        num_seconds=args.steps * 5, # Approx
        min_green=10,
        max_green=50,
        fixed_ts=True  # Important: This flag tells SumoRL to act as fixed time
    )
    fixed_wait_times = run_simulation(env_fixed, model=None, steps=args.steps)
    env_fixed.close()
    
    # 2. Run DQN Simulation
    print("\n--- Starting DQN Agent Simulation ---")
    env_dqn = gym.make(
        "sumo-rl-v0",
        net_file="sumo_rl/nets/2way-single-intersection/single-intersection.net.xml",
        route_file="sumo_rl/nets/2way-single-intersection/single-intersection-vhvh.rou.xml",
        use_gui=args.gui,
        num_seconds=args.steps * 5,
        min_green=10,
        max_green=50,
        fixed_ts=False
    )
    # Load model
    model = DQN.load(args.model, env=env_dqn)
    dqn_wait_times = run_simulation(env_dqn, model=model, steps=args.steps)
    env_dqn.close()
    
    # 3. Plotting
    print("\nGenerating Comparison Plot...")
    
    df_fixed = pd.DataFrame({'step': range(len(fixed_wait_times)), 'wait_time': fixed_wait_times, 'Type': 'Fixed Time'})
    df_dqn = pd.DataFrame({'step': range(len(dqn_wait_times)), 'wait_time': dqn_wait_times, 'Type': 'DQN Agent'})
    
    df_all = pd.concat([df_fixed, df_dqn])
    
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df_all, x='step', y='wait_time', hue='Type')
    
    plt.title('Total Waiting Time: Fixed vs DQN')
    plt.xlabel('Simulation Step')
    plt.ylabel('Total Waiting Time (s)')
    plt.grid(True)
    
    output_file = 'comparison_result.png'
    plt.savefig(output_file)
    print(f"✅ Comparison plot saved as: {output_file}")
    
    # Calculate improvement
    avg_fixed = sum(fixed_wait_times) / len(fixed_wait_times)
    avg_dqn = sum(dqn_wait_times) / len(dqn_wait_times)
    improvement = ((avg_fixed - avg_dqn) / avg_fixed) * 100
    
    print(f"\nResults:")
    print(f"Average Fixed Wait Time: {avg_fixed:.2f}s")
    print(f"Average DQN Wait Time:   {avg_dqn:.2f}s")
    print(f"Improvement:             {improvement:.2f}%")
    
    if args.gui:
        plt.show() # Only show if GUI enabled (implies local run)
