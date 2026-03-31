import os
import json
import sys
from typing import Dict, List

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config_loader import ConfigLoader

class IntersectionConfigurator:
    """Manages intersection configurations for SUMO and Raspberry Pi"""
    
    def __init__(self, config_dir: str = "config"):
        self.loader = ConfigLoader(config_dir)
        self.current_config = None
        
    def setup_intersection(self, intersection_type: str) -> Dict:
        """Setup intersection configuration
        
        Args:
            intersection_type: '2way', '3way', or '4way'
            
        Returns:
            Complete intersection configuration
        """
        # Load configuration
        self.current_config = self.loader.load_intersection_config(intersection_type)
        
        print(f"\n{'='*60}")
        print(f"INTERSECTION SETUP: {intersection_type.upper()}")
        print(f"{'='*60}")
        
        # Display configuration
        print(f"\nDescription: {self.current_config['description']}")
        print(f"\nLanes Configuration:")
        for direction, lanes in self.current_config['lanes'].items():
            if lanes['incoming']:  # Only show directions with incoming lanes
                print(f"  {direction.upper()}:")
                print(f"    Incoming: {lanes['incoming']}")
                print(f"    Outgoing: {lanes['outgoing']}")
        
        print(f"\nSignal Phases:")
        for phase in self.current_config['signal_phases']:
            print(f"  Phase {phase['id']}: {phase['name']}")
            print(f"    Duration: {phase['duration']}s")
            print(f"    State: {phase['state']}")
        
        print(f"\nTiming:")
        print(f"  Yellow time: {self.current_config['yellow_time']}s")
        print(f"  All-red time: {self.current_config['all_red_time']}s")
        
        return self.current_config
    
    def get_pin_mapping(self) -> Dict[str, Dict[str, int]]:
        """Generate Raspberry Pi GPIO pin mapping (for future prototype)
        
        Returns:
            Dictionary mapping directions to LED pin numbers
        """
        if not self.current_config:
            raise ValueError("No configuration loaded. Call setup_intersection() first.")
        
        # GPIO pin mapping for Raspberry Pi LEDs
        pin_mapping = {
            "north": {"red": 17, "yellow": 27, "green": 22},
            "east": {"red": 23, "yellow": 24, "green": 25},
            "south": {"red": 5, "yellow": 6, "green": 13},
            "west": {"red": 19, "yellow": 26, "green": 21}
        }
        
        print(f"\n{'='*60}")
        print("RASPBERRY PI PIN MAPPING (For Future Prototype)")
        print(f"{'='*60}")
        for direction, pins in pin_mapping.items():
            if self.current_config['lanes'][direction]['incoming']:
                print(f"{direction.upper()}: Red={pins['red']}, Yellow={pins['yellow']}, Green={pins['green']}")
        
        return pin_mapping
    
    def export_for_sumo(self, output_dir: str = "sumo/configs") -> str:
        """Export configuration for SUMO network generation
        
        Args:
            output_dir: Directory to save SUMO config
            
        Returns:
            Path to exported file
        """
        if not self.current_config:
            raise ValueError("No configuration loaded. Call setup_intersection() first.")
        
        os.makedirs(output_dir, exist_ok=True)
        
        intersection_type = self.current_config['intersection_type']
        output_path = os.path.join(output_dir, f"{intersection_type}_export.json")
        
        with open(output_path, 'w') as f:
            json.dump(self.current_config, f, indent=2)
        
        print(f"\n Configuration exported to: {output_path}")
        return output_path


def main():
    """Test the intersection configurator"""
    configurator = IntersectionConfigurator()
    
    # Test all intersection types
    for int_type in ["2way", "3way", "4way"]:
        config = configurator.setup_intersection(int_type)
        pins = configurator.get_pin_mapping()
        export_path = configurator.export_for_sumo()
        print("\n" + "="*60 + "\n")
    
    print("\n ALL INTERSECTION CONFIGURATIONS COMPLETE!")
    print("\nNext step: Run s1_2_sumo_environment.py to create SUMO networks")


if __name__ == "__main__":
    main()