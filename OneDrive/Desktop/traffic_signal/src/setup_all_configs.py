"""
Generate All SUMO Configurations (2-way, 3-way, 4-way)
Run this ONCE before training models
"""

import os
import sys

# Add parent directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from stage1.s1_2_sumo_environment import SUMOEnvironmentSetup

def generate_all_configs():
    """Generate SUMO configs for all intersection types"""
    
    print("GENERATING ALL SUMO CONFIGURATIONS")

    print()
    
    setup = SUMOEnvironmentSetup()
    
    # Generate 2-way
    print("Generating 2-way (T-junction) configuration...")
    setup.setup_complete_environment("2way", "normal")
    print("2-way config created: sumo/configs/2way.sumocfg")
    print()
    
    # Generate 3-way  
    print("Generating 3-way (Y-junction) configuration...")
    setup.setup_complete_environment("3way", "normal")
    print("3-way config created: sumo/configs/3way.sumocfg")
    print()
    
    # Generate 4-way
    print("Generating 4-way (standard) configuration...")
    setup.setup_complete_environment("4way", "normal")
    print("4-way config created: sumo/configs/4way.sumocfg")
    print()
    

    print("ALL CONFIGURATIONS GENERATED!")
    print()
    print("Created files:")
    print("   sumo/configs/2way.sumocfg")
    print("   sumo/configs/3way.sumocfg")
    print("   sumo/configs/4way.sumocfg")


if __name__ == "__main__":
    generate_all_configs()