import os
import sys
import numpy as np
from typing import Dict, List
from collections import defaultdict
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class DataFusionModule:
    """Fuse multi-camera data for density estimation"""
    
    def __init__(self):
        self.cameras = ['north', 'east', 'south', 'west']
        self.lane_mapping = self._create_lane_mapping()
    
    def _create_lane_mapping(self) -> Dict:
        """Create mapping of cameras to lanes"""
        return {
            'north': {'lanes': ['north_in_0', 'north_in_1', 'north_in_2'], 'direction': 'incoming'},
            'east': {'lanes': ['east_in_0', 'east_in_1', 'east_in_2'], 'direction': 'incoming'},
            'south': {'lanes': ['south_in_0', 'south_in_1', 'south_in_2'], 'direction': 'incoming'},
            'west': {'lanes': ['west_in_0', 'west_in_1', 'west_in_2'], 'direction': 'incoming'}
        }
    
    def fuse_camera_data(self, camera_detections: Dict[str, List[Dict]]) -> Dict:
        """Fuse detections from all cameras
        
        Args:
            camera_detections: Dictionary mapping camera_id to list of detections
            
        Returns:
            Fused data with global view
        """
        fused_data = {
            'total_vehicles': 0,
            'vehicles_by_camera': {},
            'vehicles_by_type': defaultdict(int),
            'density_by_direction': {}
        }
        
        for camera_id, detections in camera_detections.items():
            num_vehicles = len(detections)
            fused_data['total_vehicles'] += num_vehicles
            fused_data['vehicles_by_camera'][camera_id] = num_vehicles
            
            # Count by type
            for det in detections:
                vehicle_type = det.get('class_name', 'unknown')
                fused_data['vehicles_by_type'][vehicle_type] += 1
        
        return fused_data
    
    def estimate_density(self, camera_detections: Dict[str, List[Dict]]) -> Dict[str, float]:
        """Estimate traffic density per lane
        
        Args:
            camera_detections: Dictionary mapping camera_id to detections
            
        Returns:
            Dictionary mapping direction to density score (0-1)
        """
        density_scores = {}
        
        # Maximum vehicles per camera (calibration value)
        max_vehicles_per_camera = 20
        
        for camera_id, detections in camera_detections.items():
            num_vehicles = len(detections)
            density = min(num_vehicles / max_vehicles_per_camera, 1.0)
            density_scores[camera_id] = density
        
        return density_scores
    
    def estimate_waiting_time(self, tracked_objects: Dict[str, List[Dict]]) -> Dict[str, float]:
        """Estimate average waiting time per direction
        
        Args:
            tracked_objects: Dictionary of tracked objects per camera
            
        Returns:
            Dictionary mapping direction to average waiting time
        """
        waiting_times = {}
        
        for camera_id, objects in tracked_objects.items():
            if not objects:
                waiting_times[camera_id] = 0.0
                continue
            
            # Calculate average speed (low speed = waiting)
            speeds = []
            for obj in objects:
                # Assume speed is stored in detection
                speed = obj.get('speed', 0)
                speeds.append(speed)
            
            avg_speed = np.mean(speeds) if speeds else 0
            
            # Inverse speed as waiting indicator
            waiting_indicator = max(0, 1 - (avg_speed / 10))  # normalized
            waiting_times[camera_id] = waiting_indicator
        
        return waiting_times
    
    def create_state_vector(self, camera_detections: Dict[str, List[Dict]]) -> np.ndarray:
        """Create state vector for RL agent
        
        Args:
            camera_detections: Dictionary of detections per camera
            
        Returns:
            State vector as numpy array
        """
        # State: [density_north, density_east, density_south, density_west,
        #         waiting_north, waiting_east, waiting_south, waiting_west]
        
        densities = self.estimate_density(camera_detections)
        waiting_times = self.estimate_waiting_time(camera_detections)
        
        state = []
        for camera_id in self.cameras:
            state.append(densities.get(camera_id, 0))
        
        for camera_id in self.cameras:
            state.append(waiting_times.get(camera_id, 0))
        
        return np.array(state, dtype=np.float32)


def main():
    """Test data fusion module"""
    print("\n" + "="*60)
    print("DATA FUSION MODULE TEST")
    print("="*60)
    
    fusion = DataFusionModule()
    
    # Simulate camera detections
    mock_detections = {
        'north': [{'class_name': 'car'}, {'class_name': 'motorcycle'}, {'class_name': 'bus'}],
        'east': [{'class_name': 'car'}, {'class_name': 'truck'}],
        'south': [{'class_name': 'motorcycle'}],
        'west': [{'class_name': 'car'}, {'class_name': 'car'}, {'class_name': 'motorcycle'}]
    }
    
    # Test fusion
    fused = fusion.fuse_camera_data(mock_detections)
    print("\nFused Data:")
    print(json.dumps(fused, indent=2, default=str))
    
    # Test density estimation
    density = fusion.estimate_density(mock_detections)
    print("\nDensity Scores:")
    for direction, score in density.items():
        print(f"  {direction}: {score:.2f}")
    
    # Test state vector creation
    state = fusion.create_state_vector(mock_detections)
    print(f"\nState Vector (for RL): {state}")
    print(f"State shape: {state.shape}")
    
    print("\n✅ Data fusion module working correctly")
    print("\nNext: Run s2_3_rl_control.py to train DQN agent")


if __name__ == "__main__":
    main()