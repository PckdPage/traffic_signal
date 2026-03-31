import json
import os
from typing import Dict, Any

class ConfigLoader:
    """Load and manage configuration files"""
    
    def __init__(self, config_dir: str = "config"):
        self.config_dir = config_dir
        
    def load_intersection_config(self, intersection_type: str) -> Dict[str, Any]:
        """Load intersection configuration
        
        Args:
            intersection_type: '2way', '3way', or '4way'
        """
        config_path = os.path.join(self.config_dir, f"intersection_{intersection_type}.json")
        
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
            
        with open(config_path, 'r') as f:
            config = json.load(f)
            
        print(f" Loaded {intersection_type} intersection configuration")
        return config
    
    def load_traffic_config(self) -> Dict[str, Any]:
        """Load traffic configuration"""
        config_path = os.path.join(self.config_dir, "traffic_config.json")
        
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
            
        with open(config_path, 'r') as f:
            config = json.load(f)
            
        print(f" Loaded traffic configuration")
        return config
    
    def get_traffic_mode_params(self, mode: str = "heavy") -> Dict[str, Any]:
        """Get parameters for specific traffic mode
        
        Args:
            mode: 'normal', 'medium', or 'heavy'
        """
        config = self.load_traffic_config()
        
        if mode not in config["traffic_modes"]:
            raise ValueError(f"Invalid traffic mode: {mode}. Choose from {list(config['traffic_modes'].keys())}")
            
        return config["traffic_modes"][mode]

if __name__ == "__main__":
    loader = ConfigLoader()
    
    # Test loading configurations
    config_4way = loader.load_intersection_config("4way")
    traffic_config = loader.load_traffic_config()
    heavy_traffic = loader.get_traffic_mode_params("heavy")
    
    print("\n4-Way Intersection Config:")
    print(f"  Type: {config_4way['intersection_type']}")
    print(f"  Signal Phases: {len(config_4way['signal_phases'])}")
    
    print("\nHeavy Traffic Config:")
    print(f"  Vehicles/hour: {heavy_traffic['vehicle_per_hour']}")
    print(f"  Flow probability: {heavy_traffic['flow_probability']}")