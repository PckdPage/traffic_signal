import os
import sys
import traci
import time
import numpy as np
from typing import Dict, List

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class MultiCameraSimulation:
    """Simulate multi-camera system using SUMO and TraCI"""
    
    def __init__(self, sumo_config: str, use_gui: bool = True):
        self.sumo_config = sumo_config
        self.use_gui = use_gui
        self.cameras = ['north', 'east', 'south', 'west']
        self.camera_data = {cam: [] for cam in self.cameras}
        
    def start_sumo(self):
        """Start SUMO simulation with TraCI"""
        sumo_binary = "sumo-gui" if self.use_gui else "sumo"
        
        sumo_cmd = [
            sumo_binary,
            "-c", self.sumo_config,
            "--start",
            "--quit-on-end"
        ]
        
        traci.start(sumo_cmd)
        print(f"✅ SUMO started with TraCI connection")
    
    def get_camera_view_vehicles(self, camera_id: str) -> List[str]:
        """Get vehicles visible from camera perspective
        
        Args:
            camera_id: 'north', 'east', 'south', or 'west'
            
        Returns:
            List of vehicle IDs in camera view
        """
        # Define edge mapping for each camera view
        camera_edges = {
            'north': ['north_in', 'north_out'],
            'east': ['east_in', 'east_out'],
            'south': ['south_in', 'south_out'],
            'west': ['west_in', 'west_out']
        }
        
        vehicles_in_view = []
        
        for edge_id in camera_edges.get(camera_id, []):
            try:
                # Get vehicles on this edge
                vehicles = traci.edge.getLastStepVehicleIDs(edge_id)
                vehicles_in_view.extend(vehicles)
            except traci.exceptions.TraCIException:
                # Edge might not exist in this network type
                pass
        
        return vehicles_in_view
    
    def get_camera_data(self, camera_id: str) -> Dict:
        """Get current camera data
        
        Args:
            camera_id: Camera identifier
            
        Returns:
            Dictionary with camera data
        """
        vehicles = self.get_camera_view_vehicles(camera_id)
        
        vehicle_data = []
        for veh_id in vehicles:
            try:
                veh_data = {
                    'id': veh_id,
                    'type': traci.vehicle.getTypeID(veh_id),
                    'speed': traci.vehicle.getSpeed(veh_id),
                    'position': traci.vehicle.getPosition(veh_id),
                    'lane': traci.vehicle.getLaneID(veh_id),
                    'waiting_time': traci.vehicle.getWaitingTime(veh_id)
                }
                vehicle_data.append(veh_data)
            except traci.exceptions.TraCIException:
                continue
        
        return {
            'camera_id': camera_id,
            'timestamp': traci.simulation.getTime(),
            'vehicle_count': len(vehicle_data),
            'vehicles': vehicle_data
        }
    
    def capture_multi_camera_frame(self) -> Dict[str, Dict]:
        """Capture data from all cameras simultaneously
        
        Returns:
            Dictionary mapping camera_id to camera data
        """
        frame_data = {}
        
        for camera_id in self.cameras:
            frame_data[camera_id] = self.get_camera_data(camera_id)
        
        return frame_data
    
    def run_simulation(self, duration: int = 120, capture_interval: int = 1):
        """Run simulation with multi-camera data capture
        
        Args:
            duration: Simulation duration in seconds
            capture_interval: Interval between captures (seconds)
        """
        print(f"\n{'='*60}")
        print(f"MULTI-CAMERA SIMULATION")
        print(f"Duration: {duration}s")
        print(f"Capture interval: {capture_interval}s")
        print(f"{'='*60}\n")
        
        self.start_sumo()
        
        step = 0
        last_capture_time = 0
        
        try:
            while step < duration:
                traci.simulationStep()
                step += 1
                
                # Capture multi-camera data at intervals
                if step - last_capture_time >= capture_interval:
                    frame_data = self.capture_multi_camera_frame()
                    
                    # Store data
                    for camera_id, data in frame_data.items():
                        self.camera_data[camera_id].append(data)
                    
                    # Display summary
                    if step % 10 == 0:
                        total_vehicles = sum(data['vehicle_count'] for data in frame_data.values())
                        print(f"Step {step}: Total vehicles detected: {total_vehicles}")
                        for cam_id, data in frame_data.items():
                            print(f"  {cam_id}: {data['vehicle_count']} vehicles")
                    
                    last_capture_time = step
        
        except KeyboardInterrupt:
            print("\nSimulation interrupted by user")
        
        finally:
            traci.close()
            print(f"\n✅ Simulation complete")
            print(f"Total frames captured per camera: {len(self.camera_data['north'])}")
    
    def get_statistics(self) -> Dict:
        """Get simulation statistics
        
        Returns:
            Dictionary with statistics
        """
        stats = {}
        
        for camera_id in self.cameras:
            camera_frames = self.camera_data[camera_id]
            
            if not camera_frames:
                continue
            
            vehicle_counts = [frame['vehicle_count'] for frame in camera_frames]
            
            stats[camera_id] = {
                'total_frames': len(camera_frames),
                'avg_vehicles': np.mean(vehicle_counts),
                'max_vehicles': np.max(vehicle_counts),
                'min_vehicles': np.min(vehicle_counts),
                'total_detections': sum(vehicle_counts)
            }
        
        return stats
    
    def print_statistics(self):
        """Print simulation statistics"""
        stats = self.get_statistics()
        
        print(f"\n{'='*60}")
        print("MULTI-CAMERA STATISTICS")
        print(f"{'='*60}\n")
        
        for camera_id, camera_stats in stats.items():
            print(f"{camera_id.upper()} Camera:")
            print(f"  Total frames: {camera_stats['total_frames']}")
            print(f"  Avg vehicles: {camera_stats['avg_vehicles']:.2f}")
            print(f"  Max vehicles: {camera_stats['max_vehicles']}")
            print(f"  Min vehicles: {camera_stats['min_vehicles']}")
            print(f"  Total detections: {camera_stats['total_detections']}")
            print()


def main():
    """Run multi-camera simulation"""
    if len(sys.argv) < 2:
        print("Usage: python s1_3_multi_camera.py <sumo_config_file>")
        print("Example: python src/stage1/s1_3_multi_camera.py sumo/configs/4way.sumocfg")
        sys.exit(1)
    
    config_file = sys.argv[1]
    
    # Run simulation
    sim = MultiCameraSimulation(config_file, use_gui=True)
    sim.run_simulation(duration=120, capture_interval=1)
    sim.print_statistics()
    
    print("\n✅ Stage 1.3 Complete! Multi-camera simulation working.")
    print("\nNext: Stage 2 - AI & ML Integration")


if __name__ == "__main__":
    main()