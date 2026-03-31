import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List
import os

class TrafficVisualizer:
    """Visualization tools for traffic simulation results"""
    
    def __init__(self, output_dir: str = "results/plots"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        sns.set_style("whitegrid")
    
    def plot_waiting_times(self, baseline_data: List[float], ai_data: List[float], 
                          save_path: str = None):
        """Plot waiting time comparison"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        steps = range(len(baseline_data))
        
        ax.plot(steps, baseline_data, label='Fixed Timer Baseline', 
                color='red', alpha=0.7, linewidth=2)
        ax.plot(steps, ai_data, label='AI Controller (DQN)', 
                color='green', alpha=0.7, linewidth=2)
        
        ax.set_xlabel('Simulation Step', fontsize=12)
        ax.set_ylabel('Average Waiting Time (s)', fontsize=12)
        ax.set_title('Traffic Signal Control: Waiting Time Comparison', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, 'waiting_time_comparison.png')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Waiting time plot saved to {save_path}")
    
    def plot_throughput(self, baseline_throughput: int, ai_throughput: int,
                       save_path: str = None):
        """Plot throughput comparison"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        methods = ['Fixed Timer\nBaseline', 'AI Controller\n(DQN)']
        throughputs = [baseline_throughput, ai_throughput]
        colors = ['#ff6b6b', '#51cf66']
        
        bars = ax.bar(methods, throughputs, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)} vehicles',
                   ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        ax.set_ylabel('Total Vehicles Passed', fontsize=12)
        ax.set_title('Throughput Comparison', fontsize=14, fontweight='bold')
        ax.grid(True, axis='y', alpha=0.3)
        
        # Calculate improvement
        improvement = ((ai_throughput - baseline_throughput) / baseline_throughput) * 100
        ax.text(0.5, 0.95, f'Improvement: {improvement:.1f}%', 
                transform=ax.transAxes, ha='center', va='top',
                fontsize=13, bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, 'throughput_comparison.png')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Throughput plot saved to {save_path}")
    
    def plot_training_rewards(self, rewards: List[float], save_path: str = None):
        """Plot DQN training rewards"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        episodes = range(len(rewards))
        
        # Plot raw rewards
        ax.plot(episodes, rewards, alpha=0.3, color='blue', label='Episode Rewards')
        
        # Plot moving average
        window_size = min(50, len(rewards) // 10)
        if len(rewards) >= window_size:
            moving_avg = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
            ax.plot(range(window_size-1, len(rewards)), moving_avg, 
                   color='red', linewidth=2, label=f'Moving Average ({window_size} episodes)')
        
        ax.set_xlabel('Episode', fontsize=12)
        ax.set_ylabel('Total Reward', fontsize=12)
        ax.set_title('DQN Training Progress', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, 'training_rewards.png')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Training rewards plot saved to {save_path}")
    
    def plot_summary_comparison(self, metrics: Dict, save_path: str = None):
        """Plot comprehensive comparison of all metrics"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Metric 1: Average Waiting Time
        ax = axes[0, 0]
        methods = ['Baseline', 'AI (DQN)']
        waiting_times = [metrics['baseline']['avg_waiting_time'], 
                        metrics['ai']['avg_waiting_time']]
        bars = ax.bar(methods, waiting_times, color=['#ff6b6b', '#51cf66'], alpha=0.8)
        ax.set_ylabel('Average Waiting Time (s)')
        ax.set_title('Average Waiting Time')
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}s', ha='center', va='bottom', fontweight='bold')
        
        # Metric 2: Throughput
        ax = axes[0, 1]
        throughputs = [metrics['baseline']['throughput'], 
                      metrics['ai']['throughput']]
        bars = ax.bar(methods, throughputs, color=['#ff6b6b', '#51cf66'], alpha=0.8)
        ax.set_ylabel('Vehicles Passed')
        ax.set_title('Total Throughput')
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}', ha='center', va='bottom', fontweight='bold')
        
        # Metric 3: Max Queue Length
        ax = axes[1, 0]
        queue_lengths = [metrics['baseline']['max_queue'], 
                        metrics['ai']['max_queue']]
        bars = ax.bar(methods, queue_lengths, color=['#ff6b6b', '#51cf66'], alpha=0.8)
        ax.set_ylabel('Max Queue Length')
        ax.set_title('Maximum Queue Length')
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}', ha='center', va='bottom', fontweight='bold')
        
        # Metric 4: Improvement percentages
        ax = axes[1, 1]
        improvements = {
            'Waiting Time': -((metrics['ai']['avg_waiting_time'] - metrics['baseline']['avg_waiting_time']) 
                            / metrics['baseline']['avg_waiting_time'] * 100),
            'Throughput': ((metrics['ai']['throughput'] - metrics['baseline']['throughput']) 
                          / metrics['baseline']['throughput'] * 100),
            'Queue Length': -((metrics['ai']['max_queue'] - metrics['baseline']['max_queue']) 
                            / metrics['baseline']['max_queue'] * 100)
        }
        
        categories = list(improvements.keys())
        values = list(improvements.values())
        colors_imp = ['#51cf66' if v > 0 else '#ff6b6b' for v in values]
        
        bars = ax.barh(categories, values, color=colors_imp, alpha=0.8)
        ax.set_xlabel('Improvement (%)')
        ax.set_title('AI vs Baseline Improvement')
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        for i, (bar, val) in enumerate(zip(bars, values)):
            ax.text(val, i, f'{val:.1f}%', va='center', 
                   ha='right' if val < 0 else 'left', fontweight='bold')
        
        plt.suptitle('Traffic Control System Performance Comparison', 
                    fontsize=16, fontweight='bold', y=0.995)
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, 'summary_comparison.png')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f" Summary comparison plot saved to {save_path}")

if __name__ == "__main__":
    # Test visualization
    viz = TrafficVisualizer()
    
    # Sample data
    baseline_waiting = np.random.uniform(20, 40, 100)
    ai_waiting = np.random.uniform(10, 25, 100)
    
    viz.plot_waiting_times(baseline_waiting, ai_waiting)
    viz.plot_throughput(500, 650)
    
    print("\n Visualization module tested successfully")