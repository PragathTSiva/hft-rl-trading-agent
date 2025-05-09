import os
import numpy as np
import pandas as pd
import gymnasium as gym
from sb3_contrib.ppo_recurrent import RecurrentPPO

from environment.lob_env import LOBEnv
from environment.state_builder import StateBuilder
from reward.reward import RewardFunction
from agent.train import train_agent

def create_sample_features_csv(path="./data/sample_features.csv"):
    """Create a simple sample features CSV for testing."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    # Generate 100 rows of sample market data
    n_rows = 100
    data = {
        'timestamp': pd.date_range(start='2023-01-01', periods=n_rows, freq='1min'),
        'mid_price': np.random.normal(100, 1, n_rows),
        'spread': np.abs(np.random.normal(0.1, 0.02, n_rows)),
        'bid_price': np.zeros(n_rows),
        'ask_price': np.zeros(n_rows),
        'bid_size': np.random.randint(1, 100, n_rows),
        'ask_size': np.random.randint(1, 100, n_rows),
        'volume': np.random.randint(100, 1000, n_rows),
        'price_change': np.random.normal(0, 0.05, n_rows),
    }
    
    # Calculate bid and ask prices from mid and spread
    data['bid_price'] = data['mid_price'] - data['spread'] / 2
    data['ask_price'] = data['mid_price'] + data['spread'] / 2
    
    # Create and save the DataFrame
    df = pd.DataFrame(data)
    df.to_csv(path, index=False)
    return path

def run_random_episode(env, max_steps=None):
    """Run a single episode with random actions, respecting action masks."""
    obs = env.reset()
    done = False
    total_reward = 0
    steps = 0
    
    while not done:
        # Get action mask from info
        info = env.step(0)[3]  # Take a dummy step to get info
        env.reset()  # Reset after dummy step
        action_mask = info['action_mask']
        
        # Sample valid action using the mask
        valid_actions = np.where(action_mask)[0]
        action = np.random.choice(valid_actions)
        
        # Take the step
        obs, reward, done, info = env.step(action)
        total_reward += reward
        steps += 1
        
        if max_steps and steps >= max_steps:
            break
    
    return {
        'steps': steps,
        'total_reward': total_reward,
        'final_inventory': info['inventory'],
        'final_pnl': info['realized_pnl']
    }

def test_agent_gym_compatibility():
    """Test the compatibility between the agent and the LOBEnv environment."""
    print("Starting agent-gym compatibility test...")
    
    # Create sample data
    features_path = create_sample_features_csv()
    print(f"Created sample features at {features_path}")
    
    # Create environment
    env = LOBEnv(
        features_csv=features_path,
        max_steps=50,
        inventory_limit=5,
        hold_cost_coeff=0.01,
        trade_size=1
    )
    
    print("Environment created successfully")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    
    # Test random episode
    print("\nRunning random episode test...")
    results = run_random_episode(env)
    print(f"Episode completed: {results}")
    
    # Test agent training (minimal)
    print("\nTesting minimal agent training...")
    config = {
        "total_timesteps": 1000,
        "n_envs": 1,
        "n_steps": 50,
        "batch_size": 32,
        "use_custom_policy": True
    }
    
    try:
        model = train_agent(
            env=env,
            config=config,
            log_dir="./logs/compatibility_test",
            save_path="./models/compatibility_test",
            verbose=1
        )
        print("Agent training completed successfully!")
        
        # Test model prediction
        obs = env.reset()
        lstm_states = None
        action, lstm_states = model.predict(obs, state=lstm_states, deterministic=True)
        print(f"Model predicted action: {action}")
        
        return True
    except Exception as e:
        print(f"Agent training failed: {e}")
        return False

if __name__ == "__main__":
    success = test_agent_gym_compatibility()
    if success:
        print("\nAgent-Gym compatibility test PASSED!")
    else:
        print("\nAgent-Gym compatibility test FAILED!") 