import os
import sys
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from typing import Dict, List, Tuple
import traci

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class TrafficSignalEnv(gym.Env):
    """Custom Gym environment for traffic signal control"""
    
    def __init__(self, sumo_config: str, use_gui: bool = False):
        super(TrafficSignalEnv, self).__init__()
        
        self.sumo_config = sumo_config
        self.use_gui = use_gui
        self.sumo_binary = "sumo-gui" if use_gui else "sumo"
        
        # State space: [density_N, density_E, density_S, density_W,
        #               waiting_N, waiting_E, waiting_S, waiting_W]
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(8,), dtype=np.float32
        )
        
        # Action space: 4 signal phases for 4-way intersection
        self.action_space = spaces.Discrete(4)
        
        self.current_phase = 0
        self.yellow_time = 3
        self.min_green_time = 10
        self.current_green_time = 0
        
        self.step_count = 0
        self.episode_reward = 0
        
    def reset(self, seed=None, options=None):
        """Reset environment"""
        super().reset(seed=seed)
        
        # Close previous simulation
        try:
            traci.close()
        except:
            pass
        
        # Start new simulation
        sumo_cmd = [
            self.sumo_binary,
            "-c", self.sumo_config,
            "--start",
            "--quit-on-end"
        ]
        
        traci.start(sumo_cmd)
        
        self.step_count = 0
        self.episode_reward = 0
        self.current_phase = 0
        self.current_green_time = 0
        
        # Get initial state
        state = self._get_state()
        
        return state, {}
    
    def step(self, action):
        """Execute action and return next state"""
        # Apply action
        if action != self.current_phase:
            self._change_phase(action)
        else:
            self.current_green_time += 1
        
        # Run simulation step
        traci.simulationStep()
        self.step_count += 1
        
        # Get new state
        next_state = self._get_state()
        
        # Calculate reward
        reward = self._calculate_reward()
        self.episode_reward += reward
        
        # Check if done
        done = self.step_count >= 3600  # 1 hour
        truncated = False
        
        return next_state, reward, done, truncated, {}
    
    def _get_state(self) -> np.ndarray:
        """Get current traffic state"""
        edges = {
            'north': 'north_in',
            'east': 'east_in',
            'south': 'south_in',
            'west': 'west_in'
        }
        
        densities = []
        waiting_times = []
        
        for direction, edge_id in edges.items():
            try:
                vehicle_ids = traci.edge.getLastStepVehicleIDs(edge_id)
                num_vehicles = len(vehicle_ids)
                
                density = min(num_vehicles / 20, 1.0)
                densities.append(density)
                
                if vehicle_ids:
                    avg_waiting = np.mean([
                        traci.vehicle.getWaitingTime(v) for v in vehicle_ids
                    ])
                    waiting_norm = min(avg_waiting / 60, 1.0)
                else:
                    waiting_norm = 0.0
                
                waiting_times.append(waiting_norm)
            
            except traci.exceptions.TraCIException:
                densities.append(0.0)
                waiting_times.append(0.0)
        
        state = np.array(densities + waiting_times, dtype=np.float32)
        return state
    
    def _calculate_reward(self) -> float:
        """Calculate reward"""
        edges = ['north_in', 'east_in', 'south_in', 'west_in']
        
        total_waiting_time = 0
        total_queue_length = 0
        
        for edge_id in edges:
            try:
                vehicle_ids = traci.edge.getLastStepVehicleIDs(edge_id)
                
                for veh_id in vehicle_ids:
                    total_waiting_time += traci.vehicle.getWaitingTime(veh_id)
                    if traci.vehicle.getSpeed(veh_id) < 0.1:
                        total_queue_length += 1
            
            except traci.exceptions.TraCIException:
                pass
        
        # Negative reward for waiting (minimize)
        reward = -(total_waiting_time / 100 + total_queue_length)
        
        return reward
    
    def _change_phase(self, new_phase: int):
        """Change traffic light phase"""
        try:
            tls_id = traci.trafficlight.getIDList()[0]
            
            # Yellow phase first
            traci.trafficlight.setPhase(tls_id, new_phase)
            
            self.current_phase = new_phase
            self.current_green_time = 0
        
        except (traci.exceptions.TraCIException, IndexError):
            pass
    
    def close(self):
        """Close environment"""
        try:
            traci.close()
        except:
            pass


class TrainingCallback(BaseCallback):
    """Callback for DQN training"""
    
    def __init__(self, verbose=0):
        super(TrainingCallback, self).__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        
    def _on_step(self) -> bool:
        return True
    
    def _on_rollout_end(self) -> None:
        if len(self.model.ep_info_buffer) > 0:
            mean_reward = np.mean([ep_info["r"] for ep_info in self.model.ep_info_buffer])
            mean_length = np.mean([ep_info["l"] for ep_info in self.model.ep_info_buffer])
            
            print(f"Mean reward: {mean_reward:.2f}, Mean length: {mean_length:.0f}")


def train_dqn_agent(sumo_config: str, total_timesteps: int = 50000, 
                   save_path: str = "data/models/dqn_4way.zip"):
    """Train DQN agent
    
    Args:
        sumo_config: Path to SUMO config file
        total_timesteps: Training timesteps
        save_path: Path to save model
    """
    print("\n" + "="*60)
    print("TRAINING DQN AGENT")
    print("="*60)
    print(f"SUMO Config: {sumo_config}")
    print(f"Total timesteps: {total_timesteps}")
    print(f"Save path: {save_path}\n")
    
    # Create environment
    env = TrafficSignalEnv(sumo_config, use_gui=False)
    
    # Create DQN model
    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=1e-3,
        buffer_size=50000,
        learning_starts=1000,
        batch_size=32,
        tau=1.0,
        gamma=0.99,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=1000,
        exploration_fraction=0.1,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,
        verbose=1
    )
    
    # Train
    callback = TrainingCallback()
    
    print("Starting training...")
    model.learn(total_timesteps=total_timesteps, callback=callback)
    
    # Save model
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    
    print(f"\nTraining complete!")
    print(f"Model saved to: {save_path}")
    
    env.close()
    
    return model


def main():
    """Train DQN agent for traffic control"""
    sumo_config = "sumo/configs/4way.sumocfg"
    
    if not os.path.exists(sumo_config):
        print(f"Error: SUMO config not found: {sumo_config}")
        print("Please run s1_2_sumo_environment.py first")
        return
    
    # Train agent
    model = train_dqn_agent(
        sumo_config=sumo_config,
        total_timesteps=50000,
        save_path="data/models/dqn_4way.zip"
    )
    
    print("\nDQN agent trained successfully")


if __name__ == "__main__":
    main()