import os
import sys
import numpy as np
import traci
from stable_baselines3 import DQN
from typing import Dict, List
import json
import argparse
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.visualization import TrafficVisualizer

class TrafficControlTester:
    """Test and compare traffic control strategies with real-time SUMO visualization"""
    
    def __init__(self, sumo_config: str):
        self.sumo_config = sumo_config
        self.viz = TrafficVisualizer()
        
        # Traffic light phase names for display (generic)
        self.phase_names = {
            0: "Phase 0 (Primary Direction)",
            1: "Phase 1 (Secondary Direction)",
            2: "Phase 2 (Alternative Flow)",
            3: "Phase 3 (Final Phase)"
        }
        
        # Will be updated dynamically based on actual TLS
        self.actual_phases = None
        
        # Colors for terminal output
        self.COLORS = {
            'GREEN': '\033[92m',
            'YELLOW': '\033[93m',
            'RED': '\033[91m',
            'BLUE': '\033[94m',
            'CYAN': '\033[96m',
            'WHITE': '\033[97m',
            'BOLD': '\033[1m',
            'END': '\033[0m'
        }
    
    def print_colored(self, text, color='WHITE', bold=False):
        """Print colored text to terminal"""
        color_code = self.COLORS.get(color, self.COLORS['WHITE'])
        bold_code = self.COLORS['BOLD'] if bold else ''
        end_code = self.COLORS['END']
        print(f"{bold_code}{color_code}{text}{end_code}")
    
    def print_traffic_status(self, step, phase, metrics, control_type="BASELINE"):
        """Print real-time traffic status to terminal"""
        # Clear some space
        print("\n" + "─"*80)
        
        # Header
        self.print_colored(f"⏱️  STEP {step} | 🚦 {control_type} CONTROL", 'CYAN', bold=True)
        
        # Current phase
        if self.actual_phases and phase in self.actual_phases:
            phase_name = self.actual_phases[phase]
        else:
            phase_name = self.phase_names.get(phase, f"Phase {phase}")
        
        self.print_colored(f"🟢 Current Signal: {phase_name}", 'GREEN', bold=True)
        
        # Traffic metrics
        print()
        self.print_colored(f"📊 TRAFFIC METRICS:", 'BLUE', bold=True)
        self.print_colored(f"   • Total Vehicles in Network: {metrics['total_vehicles']}", 'WHITE')
        self.print_colored(f"   • Average Waiting Time: {metrics['avg_waiting']:.2f}s", 'YELLOW')
        self.print_colored(f"   • Current Queue Length: {metrics['queue_length']}", 'RED')
        self.print_colored(f"   • Vehicles Passed: {metrics['throughput']}", 'GREEN')
        
        # Per-direction status
        print()
        self.print_colored(f"🧭 PER-DIRECTION STATUS:", 'BLUE', bold=True)
        for direction, count in metrics['per_direction'].items():
            color = 'GREEN' if count < 5 else 'YELLOW' if count < 10 else 'RED'
            self.print_colored(f"   • {direction.upper()}: {count} vehicles", color)
        
        print("─"*80)
    
    def get_current_metrics(self, edges):
        """Get current traffic metrics"""
        total_vehicles = len(traci.vehicle.getIDList())
        total_waiting = 0
        queue_length = 0
        throughput = traci.simulation.getArrivedNumber()
        
        per_direction = {
            'north': 0,
            'east': 0,
            'south': 0,
            'west': 0
        }
        
        edge_to_direction = {
            'north_in': 'north',
            'east_in': 'east',
            'south_in': 'south',
            'west_in': 'west'
        }
        
        for edge in edges:
            try:
                vehicles = traci.edge.getLastStepVehicleIDs(edge)
                direction = edge_to_direction.get(edge, 'unknown')
                per_direction[direction] = len(vehicles)
                
                for veh in vehicles:
                    total_waiting += traci.vehicle.getWaitingTime(veh)
                    if traci.vehicle.getSpeed(veh) < 0.1:
                        queue_length += 1
            except:
                pass
        
        avg_waiting = total_waiting / max(1, total_vehicles)
        
        return {
            'total_vehicles': total_vehicles,
            'avg_waiting': avg_waiting,
            'queue_length': queue_length,
            'throughput': throughput,
            'per_direction': per_direction
        }
    
    def set_traffic_light_color(self, phase):
        """Set traffic light colors in SUMO GUI"""
        try:
            tls_id = traci.trafficlight.getIDList()[0]
            
            # Get current program definition to understand the structure
            # We'll use the default phases and just switch between them
            # Instead of setting custom states, we'll use the phase index
            
            traci.trafficlight.setPhase(tls_id, phase)
            
        except (traci.exceptions.TraCIException, IndexError) as e:
            # If setting phase fails, just continue
            pass
    
    def get_tls_info(self):
        """Get traffic light system information"""
        try:
            tls_id = traci.trafficlight.getIDList()[0]
            program = traci.trafficlight.getAllProgramLogics(tls_id)[0]
            
            # Update phase names with actual states
            self.actual_phases = {}
            for i, phase in enumerate(program.phases):
                state = phase.state
                # Determine main direction from state
                if 'G' in state[:len(state)//2]:
                    direction = "North-South Flow"
                else:
                    direction = "East-West Flow"
                self.actual_phases[i] = f"Phase {i}: {direction}"
                
            return len(program.phases)
        except:
            return 4  # Default to 4 phases
        
    def run_baseline(self, duration: int = 3600, use_gui: bool = True) -> Dict:
        """Run baseline fixed-timer control with real-time visualization
        
        Args:
            duration: Simulation duration in seconds
            use_gui: Use SUMO GUI for visualization
            
        Returns:
            Performance metrics
        """
        print("\n" + "="*60)
        print("RUNNING BASELINE (Fixed Timer)")
        print("="*60)
        print("⚠️  SUMO GUI will open - Watch the traffic lights change!")
        print("⚠️  Green = GO, Red = STOP")
        print()
        
        sumo_binary = "sumo-gui" if use_gui else "sumo"
        sumo_cmd = [sumo_binary, "-c", self.sumo_config, "--start"]
        traci.start(sumo_cmd)
        
        # Get traffic light system info
        num_phases = self.get_tls_info()
        print(f"✅ Traffic light system initialized with {num_phases} phases")
        
        metrics = {
            'waiting_times': [],
            'queue_lengths': [],
            'throughput': 0
        }
        
        edges = ['north_in', 'east_in', 'south_in', 'west_in']
        
        # Fixed timer parameters
        phase_duration = 30  # 30 seconds per phase
        current_phase = 0
        phase_timer = 0
        
        # Limit phases to what actually exists
        max_phase = num_phases - 1
        
        try:
            for step in range(duration):
                # Fixed timer logic
                phase_timer += 1
                if phase_timer >= phase_duration:
                    # Change phase (cycle through available phases)
                    current_phase = (current_phase + 1) % (max_phase + 1)
                    phase_timer = 0
                    self.set_traffic_light_color(current_phase)
                
                traci.simulationStep()
                
                # Display real-time status every 10 steps
                if step % 10 == 0:
                    current_metrics = self.get_current_metrics(edges)
                    
                    # Print to terminal
                    self.print_traffic_status(step, current_phase, current_metrics, "BASELINE")
                    
                    # Store metrics
                    total_waiting = 0
                    total_queue = 0
                    
                    for edge in edges:
                        try:
                            vehicles = traci.edge.getLastStepVehicleIDs(edge)
                            for veh in vehicles:
                                total_waiting += traci.vehicle.getWaitingTime(veh)
                                if traci.vehicle.getSpeed(veh) < 0.1:
                                    total_queue += 1
                        except:
                            pass
                    
                    avg_waiting = total_waiting / max(1, len(traci.vehicle.getIDList()))
                    metrics['waiting_times'].append(avg_waiting)
                    metrics['queue_lengths'].append(total_queue)
            
            # Final throughput
            metrics['throughput'] = traci.simulation.getArrivedNumber()
        
        finally:
            traci.close()
        
        print(f"\n✅ Baseline complete")
        print(f"   Avg waiting time: {np.mean(metrics['waiting_times']):.2f}s")
        print(f"   Throughput: {metrics['throughput']} vehicles")
        
        return metrics
    
    def run_ai_control(self, model_path: str, duration: int = 3600, use_gui: bool = True) -> Dict:
        """Run AI-controlled traffic signals with real-time visualization
        
        Args:
            model_path: Path to trained DQN model
            duration: Simulation duration
            use_gui: Use SUMO GUI for visualization
            
        Returns:
            Performance metrics
        """
        print("\n" + "="*60)
        print("RUNNING AI CONTROL (DQN)")
        print("="*60)
        print("🤖 AI is now controlling the traffic signals!")
        print("⚠️  Watch how AI adapts to traffic conditions in real-time")
        print()
        
        # Load trained model
        model = DQN.load(model_path)
        self.print_colored(f"✅ Loaded AI model from {model_path}", 'GREEN')
        
        sumo_binary = "sumo-gui" if use_gui else "sumo"
        sumo_cmd = [sumo_binary, "-c", self.sumo_config, "--start"]
        traci.start(sumo_cmd)
        
        # Get traffic light system info  
        num_phases = self.get_tls_info()
        print(f"✅ Traffic light system initialized with {num_phases} phases")
        
        metrics = {
            'waiting_times': [],
            'queue_lengths': [],
            'throughput': 0,
            'ai_decisions': []
        }
        
        edges = ['north_in', 'east_in', 'south_in', 'west_in']
        current_phase = 0
        phase_hold_time = 0
        min_phase_duration = 10  # Minimum time to hold a phase
        max_phase = num_phases - 1
        
        try:
            for step in range(duration):
                # Get state
                state = self._get_state(edges)
                
                # Get action from AI (but only change if min duration passed)
                action, _ = model.predict(state, deterministic=True)
                action = int(action)
                
                # Constrain action to available phases
                action = min(action, max_phase)
                
                phase_hold_time += 1
                
                # AI decides to change phase
                if action != current_phase and phase_hold_time >= min_phase_duration:
                    phase_desc = self.actual_phases.get(action, f'Phase {action}') if self.actual_phases else f'Phase {action}'
                    current_phase_desc = self.actual_phases.get(current_phase, f'Phase {current_phase}') if self.actual_phases else f'Phase {current_phase}'
                    
                    self.print_colored(f"\n🤖 AI DECISION: Changing from {current_phase_desc} to {phase_desc}", 'CYAN', bold=True)
                    
                    current_phase = action
                    phase_hold_time = 0
                    self.set_traffic_light_color(current_phase)
                    
                    metrics['ai_decisions'].append({
                        'step': step,
                        'phase': current_phase,
                        'state': state.tolist()
                    })
                
                traci.simulationStep()
                
                # Display real-time status
                if step % 10 == 0:
                    current_metrics = self.get_current_metrics(edges)
                    
                    # Print to terminal with AI indicator
                    self.print_traffic_status(step, current_phase, current_metrics, "AI (DQN)")
                    
                    # Show AI state awareness
                    print()
                    self.print_colored("🧠 AI STATE AWARENESS:", 'CYAN', bold=True)
                    self.print_colored(f"   North Density: {state[0]:.2f} | Waiting: {state[4]:.2f}", 'WHITE')
                    self.print_colored(f"   East Density:  {state[1]:.2f} | Waiting: {state[5]:.2f}", 'WHITE')
                    self.print_colored(f"   South Density: {state[2]:.2f} | Waiting: {state[6]:.2f}", 'WHITE')
                    self.print_colored(f"   West Density:  {state[3]:.2f} | Waiting: {state[7]:.2f}", 'WHITE')
                    print("─"*80)
                    
                    # Store metrics
                    total_waiting = 0
                    total_queue = 0
                    
                    for edge in edges:
                        try:
                            vehicles = traci.edge.getLastStepVehicleIDs(edge)
                            for veh in vehicles:
                                total_waiting += traci.vehicle.getWaitingTime(veh)
                                if traci.vehicle.getSpeed(veh) < 0.1:
                                    total_queue += 1
                        except:
                            pass
                    
                    avg_waiting = total_waiting / max(1, len(traci.vehicle.getIDList()))
                    metrics['waiting_times'].append(avg_waiting)
                    metrics['queue_lengths'].append(total_queue)
            
            metrics['throughput'] = traci.simulation.getArrivedNumber()
        
        finally:
            traci.close()
        
        print(f"\n✅ AI control complete")
        print(f"   Avg waiting time: {np.mean(metrics['waiting_times']):.2f}s")
        print(f"   Throughput: {metrics['throughput']} vehicles")
        print(f"   AI made {len(metrics['ai_decisions'])} phase changes")
        
        return metrics
    
    def _get_state(self, edges: List[str]) -> np.ndarray:
        """Get current state"""
        densities = []
        waiting_times = []
        
        for edge in edges:
            try:
                vehicles = traci.edge.getLastStepVehicleIDs(edge)
                density = min(len(vehicles) / 20, 1.0)
                densities.append(density)
                
                if vehicles:
                    avg_wait = np.mean([traci.vehicle.getWaitingTime(v) for v in vehicles])
                    wait_norm = min(avg_wait / 60, 1.0)
                else:
                    wait_norm = 0.0
                waiting_times.append(wait_norm)
            except:
                densities.append(0.0)
                waiting_times.append(0.0)
        
        return np.array(densities + waiting_times, dtype=np.float32)
    
    def compare_results(self, baseline_metrics: Dict, ai_metrics: Dict):
        """Compare and visualize results"""
        print("\n" + "="*60)
        print("PERFORMANCE COMPARISON")
        print("="*60)
        
        # Calculate statistics
        baseline_avg_wait = np.mean(baseline_metrics['waiting_times'])
        ai_avg_wait = np.mean(ai_metrics['waiting_times'])
        
        baseline_max_queue = np.max(baseline_metrics['queue_lengths'])
        ai_max_queue = np.max(ai_metrics['queue_lengths'])
        
        baseline_throughput = baseline_metrics['throughput']
        ai_throughput = ai_metrics['throughput']
        
        # Print comparison
        print(f"\nAverage Waiting Time:")
        print(f"  Baseline: {baseline_avg_wait:.2f}s")
        print(f"  AI (DQN): {ai_avg_wait:.2f}s")
        improvement = ((baseline_avg_wait - ai_avg_wait) / baseline_avg_wait * 100)
        print(f"  Improvement: {improvement:.1f}%")
        
        print(f"\nMax Queue Length:")
        print(f"  Baseline: {baseline_max_queue}")
        print(f"  AI (DQN): {ai_max_queue}")
        
        print(f"\nThroughput:")
        print(f"  Baseline: {baseline_throughput} vehicles")
        print(f"  AI (DQN): {ai_throughput} vehicles")
        
        if baseline_throughput > 0:
            throughput_imp = ((ai_throughput - baseline_throughput) / baseline_throughput * 100)
            print(f"  Improvement: {throughput_imp:.1f}%")
        else:
            print(f"  Improvement: N/A (baseline had 0 throughput)")
            if ai_throughput > 0:
                print(f"  ✓ AI got {ai_throughput} vehicles through vs 0 for baseline!")
            throughput_imp = 0  # Set to 0 for calculations
        
        # Create visualizations
        self.viz.plot_waiting_times(
            baseline_metrics['waiting_times'],
            ai_metrics['waiting_times']
        )
        
        # Only plot throughput if we have meaningful data
        if baseline_throughput > 0 or ai_throughput > 0:
            self.viz.plot_throughput(baseline_throughput, ai_throughput)
        else:
            print("\n⚠️  Skipping throughput plot (no vehicles completed journey)")
        
        metrics_summary = {
            'baseline': {
                'avg_waiting_time': baseline_avg_wait,
                'max_queue': baseline_max_queue,
                'throughput': baseline_throughput
            },
            'ai': {
                'avg_waiting_time': ai_avg_wait,
                'max_queue': ai_max_queue,
                'throughput': ai_throughput
            }
        }
        
        # Only plot summary if we have data
        if baseline_throughput > 0 or ai_throughput > 0:
            self.viz.plot_summary_comparison(metrics_summary)
        else:
            print("⚠️  Skipping summary plot (simulation too short for throughput data)")
            # Still create partial visualizations
            print("✓ Created waiting time comparison plot")
        
        # Save results
        results_dir = "results/metrics"
        os.makedirs(results_dir, exist_ok=True)
        
        results = {
            'baseline': {
                'avg_waiting_time': float(baseline_avg_wait),
                'max_queue': int(baseline_max_queue),
                'throughput': int(baseline_throughput)
            },
            'ai': {
                'avg_waiting_time': float(ai_avg_wait),
                'max_queue': int(ai_max_queue),
                'throughput': int(ai_throughput)
            },
            'improvements': {
                'waiting_time_reduction': float(improvement),
                'throughput_increase': float(throughput_imp)
            }
        }
        
        results_file = os.path.join(results_dir, 'comparison_results.json')
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✅ Results saved to {results_file}")
        print(f"✅ Plots saved to results/plots/")
        
        # Save report
        self._save_report(results)
    
    def _save_report(self, results: Dict):
        """Save detailed report"""
        report_dir = "results/reports"
        os.makedirs(report_dir, exist_ok=True)
        
        report_path = os.path.join(report_dir, 'final_report.txt')
        
        # Use UTF-8 encoding to handle emojis and special characters
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*60 + "\n")
            f.write("AI TRAFFIC SIGNAL CONTROL SYSTEM - FINAL REPORT\n")
            f.write("="*60 + "\n\n")
            
            f.write("PROJECT: FYP - AI-Based Traffic Signal Control\n")
            f.write("CONTEXT: Nepal Traffic (Left-lane driving)\n")
            f.write("TRAFFIC MODE: Heavy (Rush hour simulation)\n\n")
            
            f.write("="*60 + "\n")
            f.write("PERFORMANCE METRICS\n")
            f.write("="*60 + "\n\n")
            
            f.write("1. AVERAGE WAITING TIME\n")
            f.write(f"   Baseline (Fixed Timer): {results['baseline']['avg_waiting_time']:.2f}s\n")
            f.write(f"   AI Controller (DQN):    {results['ai']['avg_waiting_time']:.2f}s\n")
            f.write(f"   Improvement:            {results['improvements']['waiting_time_reduction']:.1f}%\n\n")
            
            f.write("2. THROUGHPUT\n")
            f.write(f"   Baseline (Fixed Timer): {results['baseline']['throughput']} vehicles\n")
            f.write(f"   AI Controller (DQN):    {results['ai']['throughput']} vehicles\n")
            f.write(f"   Improvement:            {results['improvements']['throughput_increase']:.1f}%\n\n")
            
            f.write("3. MAX QUEUE LENGTH\n")
            f.write(f"   Baseline (Fixed Timer): {results['baseline']['max_queue']} vehicles\n")
            f.write(f"   AI Controller (DQN):    {results['ai']['max_queue']} vehicles\n\n")
            
            f.write("="*60 + "\n")
            f.write("CONCLUSION\n")
            f.write("="*60 + "\n\n")
            
            if results['improvements']['waiting_time_reduction'] > 0:
                f.write("✅ The AI-based DQN controller successfully outperformed\n")
                f.write("   the fixed-timer baseline system.\n\n")
            
            f.write("The system is ready for hardware implementation on\n")
            f.write("Raspberry Pi for real-world testing.\n\n")
            
            f.write("="*60 + "\n")
            f.write("NEXT STEPS\n")
            f.write("="*60 + "\n\n")
            f.write("1. Stage 3: Raspberry Pi hardware integration\n")
            f.write("2. Stage 4: Miniature intersection testing\n")
            f.write("3. Stage 5: Real-world deployment\n")
        
        print(f"✅ Report saved to {report_path}")


def main():
    """Run complete system integration with real-time visualization"""
    parser = argparse.ArgumentParser(description='AI Traffic Signal Control System')
    parser.add_argument('--intersection', type=str, default='4way',
                       choices=['2way', '3way', '4way'],
                       help='Intersection type')
    parser.add_argument('--traffic', type=str, default='heavy',
                       choices=['normal', 'medium', 'heavy'],
                       help='Traffic mode')
    parser.add_argument('--duration', type=int, default=1800,
                       help='Simulation duration in seconds')
    parser.add_argument('--no-gui', action='store_true',
                       help='Run without GUI (faster but no visualization)')
    
    args = parser.parse_args()
    
    use_gui = not args.no_gui
    
    sumo_config = f"sumo/configs/{args.intersection}.sumocfg"
    model_path = "data/models/dqn_traffic_control.zip"
    
    # Check files exist
    if not os.path.exists(sumo_config):
        print(f"Error: SUMO config not found: {sumo_config}")
        print("Please run s1_2_sumo_environment.py first")
        return
    
    if not os.path.exists(model_path):
        print(f"Error: Trained model not found: {model_path}")
        print("Please run s2_3_rl_control.py first to train the model")
        return
    
    print("\n" + "#"*60)
    print("# AI TRAFFIC SIGNAL CONTROL SYSTEM - COMPLETE INTEGRATION")
    print(f"# Intersection: {args.intersection.upper()}")
    print(f"# Traffic Mode: {args.traffic.upper()}")
    print(f"# Duration: {args.duration}s")
    print(f"# GUI: {'ENABLED ✓' if use_gui else 'DISABLED'}")
    print("#"*60)
    
    if use_gui:
        print("\n📺 SUMO GUI will open for real-time visualization")
        print("   Watch the traffic lights change in real-time!")
        print("   Green lights = GO, Red lights = STOP")
        print("   Terminal shows detailed metrics")
        print()
        input("Press ENTER to start...")
    
    # Run tests
    tester = TrafficControlTester(sumo_config)
    
    # Run baseline
    print("\n" + "🔴"*30)
    print("PART 1: BASELINE FIXED-TIMER CONTROL")
    print("🔴"*30)
    baseline_metrics = tester.run_baseline(duration=args.duration, use_gui=use_gui)
    
    if use_gui:
        print("\n✅ Baseline test complete!")
        print("Now let's see how AI performs...")
        input("Press ENTER to start AI control test...")
    
    # Run AI control
    print("\n" + "🟢"*30)
    print("PART 2: AI-POWERED DQN CONTROL")
    print("🟢"*30)
    ai_metrics = tester.run_ai_control(model_path, duration=args.duration, use_gui=use_gui)
    
    # Compare results
    tester.compare_results(baseline_metrics, ai_metrics)
    
    print("\n" + "="*60)
    print("✅ COMPLETE SYSTEM TEST FINISHED!")
    print("="*60)
    print("\nCheck results in:")
    print("  - results/plots/")
    print("  - results/metrics/")
    print("  - results/reports/")
    print("\n🎉 Congratulations! Stage 1 & 2 Complete!")


if __name__ == "__main__":
    main()