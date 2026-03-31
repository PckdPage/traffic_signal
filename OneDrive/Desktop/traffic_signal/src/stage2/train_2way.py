"""
Train DQN Model for 2-Way (T-Junction) Intersection
Run this to train the 2-way traffic signal controller
"""

import os
import sys
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import traci

# Add parent directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from stable_baselines3 import DQN

class TrafficSignalEnv(gym.Env):
    """2-Way Intersection Environment"""
    
    def __init__(self, sumo_config: str, use_gui: bool = False):
        super().__init__()
        
        self.sumo_config = sumo_config
        self.use_gui = use_gui
        
        # State: Only 2 directions (North and East for T-junction)
        # [north_density, north_waiting, east_density, east_waiting]
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(4,), dtype=np.float32
        )
        
        # Actions: 2 phases for 2-way intersection
        # 0: North green, 1: East green
        self.action_space = spaces.Discrete(2)
        
        self.current_phase = 0
        self.steps = 0
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        try:
            traci.close()
        except:
            pass
        
        sumo_binary = "sumo-gui" if self.use_gui else "sumo"
        sumo_cmd = [sumo_binary, "-c", self.sumo_config, "--start", "--quit-on-end"]
        traci.start(sumo_cmd)
        
        self.current_phase = 0
        self.steps = 0
        
        state = self._get_state()
        return state, {}
    
    def _get_state(self) -> np.ndarray:
        """Get traffic state for 2 directions"""
        state = []
        
        # Only north and east edges for 2-way
        edges = ['north_in', 'east_in']
        
        for edge_id in edges:
            try:
                vehicles = traci.edge.getLastStepVehicleIDs(edge_id)
                num_vehicles = len(vehicles)
                
                # Density (normalized)
                density = min(num_vehicles / 20, 1.0)
                state.append(density)
                
                # Waiting time (normalized)
                if vehicles:
                    avg_wait = np.mean([traci.vehicle.getWaitingTime(v) for v in vehicles])
                    wait_norm = min(avg_wait / 60, 1.0)
                else:
                    wait_norm = 0.0
                state.append(wait_norm)
            
            except:
                state.append(0.0)
                state.append(0.0)
        
        return np.array(state, dtype=np.float32)
    
    def step(self, action):
        """Execute action"""
        # Change phase if different from current
        if action != self.current_phase:
            self._change_phase(action)
            self.current_phase = action
        
        # Step simulation
        traci.simulationStep()
        self.steps += 1
        
        # Get new state
        next_state = self._get_state()
        
        # Calculate reward
        reward = self._calculate_reward()
        
        # Check if done (1 hour simulation)
        done = self.steps >= 3600
        
        return next_state, reward, done, False, {}
    
    def _change_phase(self, new_phase):
        """Change traffic light phase"""
        try:
            tls_id = traci.trafficlight.getIDList()[0]
            
            # Get actual number of phases
            program = traci.trafficlight.getAllProgramLogics(tls_id)[0]
            num_phases = len(program.phases)
            
            # Map action to available phase
            actual_phase = new_phase % max(1, num_phases)
            
            traci.trafficlight.setPhase(tls_id, actual_phase)
        except:
            pass
    
    def _calculate_reward(self) -> float:
        """Calculate reward (negative of total waiting time + queue)"""
        total_waiting = 0
        total_queue = 0
        
        edges = ['north_in', 'east_in']
        
        for edge_id in edges:
            try:
                vehicles = traci.edge.getLastStepVehicleIDs(edge_id)
                
                for veh_id in vehicles:
                    total_waiting += traci.vehicle.getWaitingTime(veh_id)
                    if traci.vehicle.getSpeed(veh_id) < 0.1:
                        total_queue += 1
            except:
                pass
        
        # Normalized reward
        reward = -(total_waiting / 100 + total_queue)
        return reward
    
    def close(self):
        try:
            traci.close()
        except:
            pass


def train_2way_model():
    """Train DQN for 2-way intersection"""
    

    print("TRAINING 2-WAY (T-JUNCTION) MODEL")

    print()
    
    # Check if SUMO config exists
    sumo_config = "sumo/configs/2way.sumocfg"
    
    if not os.path.exists(sumo_config):
        print(f"Error: {sumo_config} not found!")
        print()
        print("Run this first:")
        print("  1. Edit src/stage1/s1_2_sumo_environment.py")
        print("     Change: setup.setup_complete_environment('4way', 'normal')")
        print("     To:     setup.setup_complete_environment('2way', 'normal')")
        print()
        print("  2. Run: python src/stage1/s1_2_sumo_environment.py")
        print()
        return
    
    print(f"SUMO config found: {sumo_config}")
    print()
    
    # Create environment
    env = TrafficSignalEnv(sumo_config, use_gui=False)
    
    print("Creating DQN model for 2-way intersection...")
    print(f"   State size: 4 (2 directions × 2 metrics)")
    print(f"   Actions: 2 (North green, East green)")
    print()
    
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
        exploration_fraction=0.1,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,
        verbose=1
    )
    
    print("Starting training...")
    print("   Total timesteps: 50,000")
    print("   Expected time: 30-60 minutes")
    print()
    
    # Train
    model.learn(total_timesteps=100000)
    
    # Save model
    os.makedirs("data/models", exist_ok=True)
    model_path = "data/models/dqn_2way.zip"
    model.save(model_path)
    

    print("2-WAY MODEL TRAINING COMPLETE!")

    print(f"\nModel saved to: {model_path}")
    print()

    
    env.close()


if __name__ == "__main__":
    train_2way_model()