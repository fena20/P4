"""
Safety-Aware Physics-Informed Deep Reinforcement Learning (PI-DRL) 
for Residential HVAC Control

Applied Energy Q1 Standard Implementation
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import interpolate
from gymnasium import Env, spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv
import warnings
warnings.filterwarnings('ignore')

# Set style for Applied Energy publication
try:
    plt.style.use('seaborn-v0_8-paper')
except:
    try:
        plt.style.use('seaborn-paper')
    except:
        plt.style.use('seaborn-whitegrid')
sns.set_palette("husl")
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['font.size'] = 10
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10

# Create output directory
os.makedirs('output', exist_ok=True)


class AMPds2DataLoader:
    """Data loader for AMPds2 dataset schema"""
    
    def __init__(self, data_path='data', n_days=365):
        """
        Initialize data loader
        
        Args:
            data_path: Path to data directory (simulated)
            n_days: Number of days to generate
        """
        self.data_path = data_path
        self.n_days = n_days
        self.n_minutes = n_days * 24 * 60
        
    def load_data(self):
        """
        Simulate loading AMPds2 CSV files and create realistic dataset
        Returns DataFrame with columns: timestamp, HPE, WHE, Outdoor_Temp
        """
        # Generate timestamps (1-minute resolution)
        timestamps = pd.date_range(
            start='2020-01-01 00:00:00',
            periods=self.n_minutes,
            freq='1min'
        )
        
        # Simulate realistic outdoor temperature (daily and seasonal patterns)
        hours = np.array([t.hour for t in timestamps])
        days_of_year = np.array([t.timetuple().tm_yday for t in timestamps])
        
        # Base temperature with seasonal variation
        base_temp = 15 + 10 * np.sin(2 * np.pi * (days_of_year - 80) / 365)
        # Daily variation
        daily_variation = 5 * np.sin(2 * np.pi * (hours - 6) / 24)
        # Random noise
        noise = np.random.normal(0, 2, len(timestamps))
        outdoor_temp = base_temp + daily_variation + noise
        
        # Simulate solar radiation (Q_solar) - higher during day, zero at night
        solar_radiation = np.maximum(0, 800 * np.sin(np.pi * (hours - 6) / 12))
        solar_radiation[hours < 6] = 0
        solar_radiation[hours > 18] = 0
        
        # Simulate electricity prices (time-of-use pricing)
        # Peak hours: 17:00-21:00 (higher price)
        price = np.ones(len(timestamps)) * 0.10  # Base price $0.10/kWh
        peak_mask = (hours >= 17) & (hours < 21)
        price[peak_mask] = 0.20  # Peak price $0.20/kWh
        
        # Simulate HPE (Heat Pump Energy) - depends on outdoor temp and usage
        # More energy needed when outdoor temp is lower
        hpe_base = np.maximum(0, 2.0 - 0.05 * (outdoor_temp - 20))
        hpe_noise = np.random.normal(0, 0.3, len(timestamps))
        hpe = np.maximum(0, hpe_base + hpe_noise)
        
        # Simulate WHE (Whole Home Energy) - includes HPE plus base load
        base_load = 0.5 + 0.2 * np.sin(2 * np.pi * hours / 24)
        whe = hpe + base_load + np.random.normal(0, 0.2, len(timestamps))
        
        # Create DataFrame
        df = pd.DataFrame({
            'timestamp': timestamps,
            'HPE': hpe,
            'WHE': whe,
            'Outdoor_Temp': outdoor_temp,
            'Q_solar': solar_radiation,
            'Price': price,
            'Hour': hours
        })
        
        return df


class SafeHomeEnv(Env):
    """
    Safety-Aware Physics-Informed HVAC Control Environment
    
    State: [T_in, T_out, Q_solar, Price, Last_Action, Lockout_Timer]
    Action: Binary (0: OFF, 1: ON)
    """
    
    def __init__(self, data_df, noise_std=0.2, target_temp=20.0, deadband=2.0):
        """
        Initialize environment
        
        Args:
            data_df: DataFrame with columns: Outdoor_Temp, Q_solar, Price
            noise_std: Standard deviation of Gaussian noise for robustness
            target_temp: Target indoor temperature (°C)
            deadband: Comfort deadband (°C)
        """
        super(SafeHomeEnv, self).__init__()
        
        self.data_df = data_df.reset_index(drop=True)
        self.noise_std = noise_std
        self.target_temp = target_temp
        self.deadband = deadband
        
        # Physics parameters (1st-order RC thermal model)
        self.R = 0.5  # Thermal resistance (°C/kW)
        self.C = 0.1  # Thermal capacitance (kWh/°C)
        self.COP = 3.0  # Coefficient of Performance
        self.Q_max = 5.0  # Maximum heating capacity (kW)
        
        # Safety parameters
        self.min_lockout_time = 15  # Minimum minutes between switches
        
        # Action and observation spaces
        self.action_space = spaces.Discrete(2)  # 0: OFF, 1: ON
        self.observation_space = spaces.Box(
            low=np.array([10.0, -10.0, 0.0, 0.0, 0.0, 0.0]),
            high=np.array([30.0, 40.0, 1000.0, 1.0, 1.0, 30.0]),
            dtype=np.float32
        )
        
        # State variables
        self.current_step = 0
        self.t_in = target_temp  # Indoor temperature
        self.last_action = 0
        self.time_since_last_switch = 0
        self.lockout_timer = 0
        
        # Tracking for analysis
        self.blocked_actions = []
        self.action_history = []
        self.temp_history = []
        self.reward_history = []
        self.cost_history = []
        
    def reset(self, seed=None, options=None):
        """Reset environment"""
        super().reset(seed=seed)
        
        self.current_step = 0
        self.t_in = self.target_temp
        self.last_action = 0
        self.time_since_last_switch = 0
        self.lockout_timer = 0
        
        self.blocked_actions = []
        self.action_history = []
        self.temp_history = []
        self.reward_history = []
        self.cost_history = []
        
        observation = self._get_obs()
        info = {}
        
        return observation, info
    
    def _get_obs(self):
        """Get current observation with robustness injection"""
        if self.current_step >= len(self.data_df):
            # End of episode
            return np.zeros(6, dtype=np.float32)
        
        row = self.data_df.iloc[self.current_step]
        t_out = row['Outdoor_Temp']
        q_solar = row['Q_solar']
        price = row['Price']
        
        # Add Gaussian noise to temperature readings (robustness)
        t_in_noisy = self.t_in + np.random.normal(0, self.noise_std)
        t_out_noisy = t_out + np.random.normal(0, self.noise_std)
        
        observation = np.array([
            t_in_noisy,
            t_out_noisy,
            q_solar,
            price,
            float(self.last_action),
            float(self.lockout_timer)
        ], dtype=np.float32)
        
        return observation
    
    def step(self, action):
        """Execute one step in the environment"""
        if self.current_step >= len(self.data_df):
            # End of episode
            return self._get_obs(), 0.0, True, True, {}
        
        # Safety Shield: Prevent short-cycling
        proposed_action = action
        
        # Check if enough time has passed since last switch
        if self.time_since_last_switch < self.min_lockout_time:
            # Override action to maintain previous state
            action = self.last_action
            if proposed_action != action:
                # Record blocked action
                self.blocked_actions.append({
                    'step': self.current_step,
                    'proposed': proposed_action,
                    'enforced': action,
                    'time_since_switch': self.time_since_last_switch,
                    'lockout_remaining': self.lockout_timer
                })
        else:
            # Action is allowed
            action = proposed_action
        
        # Update lockout timer
        if action != self.last_action:
            # State changed
            self.time_since_last_switch = 0
            self.lockout_timer = self.min_lockout_time
        else:
            # State maintained
            self.time_since_last_switch += 1
            self.lockout_timer = max(0, self.lockout_timer - 1)
        
        # Get environmental conditions
        row = self.data_df.iloc[self.current_step]
        t_out = row['Outdoor_Temp']
        q_solar = row['Q_solar']
        price = row['Price']
        
        # Physics: 1st-order RC thermal model
        dt = 1.0 / 60.0  # 1 minute in hours
        
        # Heat input from HVAC
        if action == 1:  # ON
            Q_hvac = self.Q_max
            energy_consumed = Q_hvac / self.COP  # Electrical energy
        else:  # OFF
            Q_hvac = 0.0
            energy_consumed = 0.0
        
        # Heat loss/gain from outdoor
        Q_outdoor = (t_out - self.t_in) / self.R
        
        # Solar gain
        Q_solar_effective = q_solar * 0.001  # Convert W to kW (simplified)
        
        # Update indoor temperature
        dT_dt = (Q_hvac + Q_outdoor + Q_solar_effective) / self.C
        self.t_in = self.t_in + dT_dt * dt
        
        # Calculate reward
        # Comfort component (penalty for deviation from target)
        temp_error = abs(self.t_in - self.target_temp)
        if temp_error <= self.deadband:
            comfort_penalty = 0.0
        else:
            comfort_penalty = -10.0 * (temp_error - self.deadband) ** 2
        
        # Cost component (energy cost)
        cost_penalty = -energy_consumed * price
        
        # Safety override penalty (small, to teach agent)
        safety_penalty = -0.1 if proposed_action != action else 0.0
        
        reward = comfort_penalty + cost_penalty + safety_penalty
        
        # Track history
        self.action_history.append(action)
        self.temp_history.append(self.t_in)
        self.reward_history.append(reward)
        self.cost_history.append(energy_consumed * price)
        
        self.last_action = action
        self.current_step += 1
        
        # Check termination
        terminated = self.current_step >= len(self.data_df)
        truncated = False
        
        observation = self._get_obs()
        info = {
            'temp': self.t_in,
            'cost': energy_consumed * price,
            'energy': energy_consumed,
            'blocked': proposed_action != action
        }
        
        return observation, reward, terminated, truncated, info


class BaselineController:
    """Standard thermostat controller (20°C ± 2°C deadband)"""
    
    def __init__(self, target_temp=20.0, deadband=2.0):
        self.target_temp = target_temp
        self.deadband = deadband
        self.current_action = 0
        self.time_since_last_switch = 0
        self.min_lockout_time = 15
        
    def get_action(self, t_in):
        """Get action based on current temperature"""
        proposed_action = self.current_action
        
        # Standard deadband logic
        if t_in < self.target_temp - self.deadband:
            proposed_action = 1  # Turn ON
        elif t_in > self.target_temp + self.deadband:
            proposed_action = 0  # Turn OFF
        
        # Apply safety lockout
        if self.time_since_last_switch < self.min_lockout_time:
            proposed_action = self.current_action
        
        # Update state
        if proposed_action != self.current_action:
            self.time_since_last_switch = 0
        else:
            self.time_since_last_switch += 1
        
        self.current_action = proposed_action
        return self.current_action


class ResultVisualizer:
    """Visualization class for Applied Energy publication"""
    
    def __init__(self, output_dir='output'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def fig1_micro_dynamics(self, env_results, baseline_results, start_hour=100, duration_hours=3):
        """Fig 1: Micro-Dynamics & Safety Verification"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        
        # Convert to minutes
        start_min = start_hour * 60
        end_min = start_min + duration_hours * 60
        
        # Extract data
        times = np.arange(start_min, min(end_min, len(env_results['temp'])))
        temp_pi = [env_results['temp'][i] for i in times]
        temp_base = [baseline_results['temp'][i] for i in times]
        action_pi = [env_results['action'][i] for i in times]
        action_base = [baseline_results['action'][i] for i in times]
        
        # Get blocked actions in this window
        blocked_steps = [b['step'] for b in env_results['blocked'] 
                        if start_min <= b['step'] < end_min]
        
        # Plot temperature
        ax1.plot(times, temp_pi, label='PI-DRL', linewidth=2, color='#2E86AB')
        ax1.plot(times, temp_base, label='Baseline', linewidth=2, color='#A23B72', linestyle='--')
        ax1.axhline(y=18, color='r', linestyle=':', alpha=0.5, label='Comfort Bounds')
        ax1.axhline(y=22, color='r', linestyle=':', alpha=0.5)
        ax1.set_ylabel('Indoor Temperature (°C)', fontsize=12, fontweight='bold')
        ax1.legend(loc='upper right', fontsize=10)
        ax1.grid(True, alpha=0.3)
        ax1.set_title('Micro-Dynamics & Safety Verification (3-Hour Window)', 
                     fontsize=14, fontweight='bold')
        
        # Plot HVAC status
        ax2.fill_between(times, 0, action_pi, alpha=0.6, label='PI-DRL', color='#2E86AB')
        ax2.fill_between(times, 0, action_base, alpha=0.3, label='Baseline', color='#A23B72')
        
        # Highlight blocked actions
        if blocked_steps:
            blocked_times = [s for s in blocked_steps if start_min <= s < end_min]
            blocked_actions = [action_pi[times.index(s)] if s in times else 0 
                             for s in blocked_times]
            ax2.scatter(blocked_times, blocked_actions, marker='x', 
                       s=200, color='red', label='Safety Shield Blocked', zorder=5)
        
        ax2.set_ylabel('HVAC Status (ON/OFF)', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Time (minutes)', fontsize=12, fontweight='bold')
        ax2.set_ylim(-0.1, 1.2)
        ax2.set_yticks([0, 1])
        ax2.set_yticklabels(['OFF', 'ON'])
        ax2.legend(loc='upper right', fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'Fig1_MicroDynamics_Safety.png'))
        plt.close()
        
    def fig2_policy_heatmap(self, agent, env, data_df):
        """Fig 2: Policy Heatmap (Explainability)"""
        # Sample policy for different conditions
        hours = np.arange(24)
        outdoor_temps = np.linspace(-5, 35, 20)
        
        prob_matrix = np.zeros((len(outdoor_temps), len(hours)))
        
        print("    Generating policy heatmap (this may take a moment)...")
        for i, t_out in enumerate(outdoor_temps):
            for j, hour in enumerate(hours):
                # Create representative observation
                q_solar = max(0, 800 * np.sin(np.pi * (hour - 6) / 12)) if 6 <= hour <= 18 else 0
                price = 0.20 if 17 <= hour < 21 else 0.10
                
                # Sample multiple times for probability
                obs_samples = []
                for _ in range(5):  # Reduced from 10 for speed
                    t_in = 20.0 + np.random.normal(0, 0.2)
                    obs = np.array([t_in, t_out, q_solar, price, 0.0, 0.0], dtype=np.float32)
                    action, _ = agent.predict(obs, deterministic=False)
                    obs_samples.append(action)
                
                prob_matrix[i, j] = np.mean(obs_samples)
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(12, 8))
        im = ax.imshow(prob_matrix, aspect='auto', cmap='RdYlBu_r', 
                      extent=[0, 23, outdoor_temps[0], outdoor_temps[-1]])
        
        ax.set_xlabel('Hour of Day', fontsize=12, fontweight='bold')
        ax.set_ylabel('Outdoor Temperature (°C)', fontsize=12, fontweight='bold')
        ax.set_title('Policy Heatmap: Probability of HVAC ON', 
                    fontsize=14, fontweight='bold')
        
        # Set ticks
        ax.set_xticks(np.arange(0, 24, 2))
        ax.set_xticklabels(np.arange(0, 24, 2))
        
        # Colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Probability of ON', fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'Fig2_PolicyHeatmap.png'))
        plt.close()
        
    def fig3_radar_chart(self, pi_metrics, baseline_metrics):
        """Fig 3: Multi-Objective Radar Chart"""
        categories = ['Total Cost', 'Discomfort\n(Deg-Hrs)', 'Compressor\nCycles', 
                     'Peak Grid\nLoad', 'Carbon\nFootprint']
        
        # Normalize: Baseline = 100%, PI-DRL shows reduction
        pi_normalized = []
        baseline_normalized = []
        
        for key in ['cost', 'discomfort', 'cycles', 'peak_load', 'carbon']:
            if key in pi_metrics and key in baseline_metrics:
                baseline_val = baseline_metrics[key]
                pi_val = pi_metrics[key]
                
                if baseline_val > 0:
                    pi_normalized.append((pi_val / baseline_val) * 100)
                else:
                    pi_normalized.append(100)
                baseline_normalized.append(100)
        
        # Angles for radar chart
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        pi_normalized += pi_normalized[:1]
        baseline_normalized += baseline_normalized[:1]
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        ax.plot(angles, baseline_normalized, 'o-', linewidth=2, label='Baseline', 
               color='#A23B72', markersize=8)
        ax.fill(angles, baseline_normalized, alpha=0.25, color='#A23B72')
        
        ax.plot(angles, pi_normalized, 'o-', linewidth=2, label='PI-DRL', 
               color='#2E86AB', markersize=8)
        ax.fill(angles, pi_normalized, alpha=0.4, color='#2E86AB')
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=11)
        ax.set_ylim(0, 120)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_yticklabels(['0%', '25%', '50%', '75%', '100%'], fontsize=9)
        ax.grid(True)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
        ax.set_title('Multi-Objective Performance Comparison\n(Normalized to Baseline)', 
                    fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'Fig3_RadarChart.png'))
        plt.close()
        
    def fig4_robustness_analysis(self, results_dict):
        """Fig 4: Robustness Analysis (Bar Chart)"""
        noise_levels = list(results_dict.keys())
        costs = [results_dict[n]['cost'] for n in noise_levels]
        stds = [results_dict[n].get('std', 0) for n in noise_levels]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars = ax.bar(noise_levels, costs, yerr=stds, capsize=5, 
                     color=['#2E86AB', '#A23B72', '#F18F01'], alpha=0.7, 
                     edgecolor='black', linewidth=1.5)
        
        ax.set_xlabel('Noise Standard Deviation (σ)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Total Cost ($)', fontsize=12, fontweight='bold')
        ax.set_title('Robustness Analysis: Performance Under Sensor Noise', 
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for i, (bar, cost) in enumerate(zip(bars, costs)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + stds[i] + 5,
                   f'${cost:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'Fig4_RobustnessAnalysis.png'))
        plt.close()
        
    def fig5_cumulative_cost(self, pi_results, baseline_results):
        """Fig 5: Cumulative Cost Curve"""
        # Convert to daily cumulative
        pi_costs = np.array(pi_results['cost'])
        baseline_costs = np.array(baseline_results['cost'])
        
        # Reshape to days (assuming 1440 minutes per day)
        minutes_per_day = 1440
        n_days = len(pi_costs) // minutes_per_day
        
        pi_daily = pi_costs[:n_days * minutes_per_day].reshape(n_days, minutes_per_day).sum(axis=1)
        baseline_daily = baseline_costs[:n_days * minutes_per_day].reshape(n_days, minutes_per_day).sum(axis=1)
        
        pi_cumulative = np.cumsum(pi_daily)
        baseline_cumulative = np.cumsum(baseline_daily)
        
        days = np.arange(1, len(pi_cumulative) + 1)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.plot(days, baseline_cumulative, label='Baseline', linewidth=2.5, 
               color='#A23B72', linestyle='--')
        ax.plot(days, pi_cumulative, label='PI-DRL', linewidth=2.5, 
               color='#2E86AB')
        
        ax.set_xlabel('Time (Days)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Cumulative Cost ($)', fontsize=12, fontweight='bold')
        ax.set_title('Cumulative Cost Comparison', fontsize=14, fontweight='bold')
        ax.legend(loc='upper left', fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'Fig5_CumulativeCost.png'))
        plt.close()
        
    def fig6_comfort_distribution(self, pi_results, baseline_results):
        """Fig 6: Comfort Distribution (Box Plot)"""
        pi_temps = pi_results['temp']
        baseline_temps = baseline_results['temp']
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        data = [baseline_temps, pi_temps]
        bp = ax.boxplot(data, labels=['Baseline', 'PI-DRL'], patch_artist=True,
                       widths=0.6, showmeans=True, meanline=True)
        
        # Color the boxes
        colors = ['#A23B72', '#2E86AB']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        # Add target temperature line
        ax.axhline(y=20, color='r', linestyle='--', linewidth=2, 
                  label='Target (20°C)', alpha=0.7)
        ax.axhline(y=18, color='orange', linestyle=':', linewidth=1.5, 
                  label='Comfort Bounds', alpha=0.5)
        ax.axhline(y=22, color='orange', linestyle=':', linewidth=1.5, alpha=0.5)
        
        ax.set_ylabel('Indoor Temperature (°C)', fontsize=12, fontweight='bold')
        ax.set_title('Comfort Distribution Comparison', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'Fig6_ComfortDistribution.png'))
        plt.close()


def calculate_metrics(results, data_df, target_temp=20.0, deadband=2.0):
    """Calculate comprehensive metrics"""
    temps = np.array(results['temp'])
    actions = np.array(results['action'])
    costs = np.array(results['cost'])
    
    # Total cost
    total_cost = np.sum(costs)
    
    # Discomfort (degree-hours outside deadband)
    violations = np.abs(temps - target_temp) - deadband
    violations = np.maximum(0, violations)
    discomfort_deg_hrs = np.sum(violations) / 60.0  # Convert minutes to hours
    
    # Compressor cycles (switches)
    switches = np.diff(actions)
    n_cycles = np.sum(np.abs(switches))
    
    # Peak grid load (17:00-21:00)
    peak_hours = data_df['Hour'].between(17, 20).values[:len(actions)]
    peak_actions = actions[peak_hours]
    peak_load = np.mean(peak_actions) if np.any(peak_hours) else 0.0
    
    # Carbon footprint (simplified: energy * emission factor)
    # Assuming 0.5 kg CO2/kWh
    total_energy = np.sum(actions) * 5.0 / 3.0 / 60.0  # kWh (simplified)
    carbon_footprint = total_energy * 0.5  # kg CO2
    
    return {
        'cost': total_cost,
        'discomfort': discomfort_deg_hrs,
        'cycles': n_cycles,
        'peak_load': peak_load,
        'carbon': carbon_footprint
    }


def save_table(filename, title, data_dict):
    """Save table to text file"""
    filepath = os.path.join('output', filename)
    with open(filepath, 'w') as f:
        f.write(f"{title}\n")
        f.write("=" * 60 + "\n\n")
        for key, value in data_dict.items():
            if isinstance(value, float):
                f.write(f"{key:30s}: {value:15.4f}\n")
            else:
                f.write(f"{key:30s}: {value:15}\n")
        f.write("\n")


def main():
    """Main execution function"""
    print("=" * 60)
    print("Safety-Aware PI-DRL for HVAC Control")
    print("Applied Energy Q1 Standard Implementation")
    print("=" * 60)
    
    # Step 1: Load data
    print("\n[1/8] Loading AMPds2 dataset...")
    data_loader = AMPds2DataLoader(n_days=365)
    full_data = data_loader.load_data()
    
    # Split data: last month for testing
    train_data = full_data.iloc[:-30*24*60].copy()
    test_data = full_data.iloc[-30*24*60:].copy()
    
    print(f"Training data: {len(train_data)} minutes ({len(train_data)/(24*60):.1f} days)")
    print(f"Test data: {len(test_data)} minutes ({len(test_data)/(24*60):.1f} days)")
    
    # Step 2: Create training environment
    print("\n[2/8] Creating training environment...")
    train_env = SafeHomeEnv(train_data, noise_std=0.2)
    
    # Step 3: Train PPO agent
    print("\n[3/8] Training PPO agent...")
    print("This may take several minutes...")
    
    model = PPO(
        'MlpPolicy',
        train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        tensorboard_log="./ppo_tensorboard/"
    )
    
    # Train for a reasonable number of steps
    model.learn(total_timesteps=50000)
    print("Training completed!")
    
    # Step 4: Evaluate on test set
    print("\n[4/8] Evaluating PI-DRL agent on test set...")
    test_env = SafeHomeEnv(test_data, noise_std=0.2)
    obs, _ = test_env.reset()
    
    pi_results = {
        'temp': [],
        'action': [],
        'cost': [],
        'blocked': []
    }
    
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = test_env.step(action)
        done = terminated or truncated
        
        pi_results['temp'].append(info['temp'])
        pi_results['action'].append(action)
        pi_results['cost'].append(info['cost'])
    
    pi_results['blocked'] = test_env.blocked_actions
    pi_metrics = calculate_metrics(pi_results, test_data)
    
    print(f"PI-DRL Total Cost: ${pi_metrics['cost']:.2f}")
    print(f"PI-DRL Discomfort: {pi_metrics['discomfort']:.2f} deg-hrs")
    print(f"PI-DRL Cycles: {pi_metrics['cycles']}")
    print(f"Safety Shield Blocked Actions: {len(pi_results['blocked'])}")
    
    # Step 5: Evaluate baseline
    print("\n[5/8] Evaluating baseline controller...")
    baseline = BaselineController()
    baseline_env = SafeHomeEnv(test_data, noise_std=0.0)  # No noise for baseline
    obs, _ = baseline_env.reset()
    
    baseline_results = {
        'temp': [],
        'action': [],
        'cost': []
    }
    
    done = False
    while not done:
        # Use actual temperature from environment state (not noisy observation)
        t_in_actual = baseline_env.t_in
        action = baseline.get_action(t_in_actual)
        obs, reward, terminated, truncated, info = baseline_env.step(action)
        done = terminated or truncated
        
        baseline_results['temp'].append(info['temp'])
        baseline_results['action'].append(action)
        baseline_results['cost'].append(info['cost'])
    
    baseline_metrics = calculate_metrics(baseline_results, test_data)
    
    print(f"Baseline Total Cost: ${baseline_metrics['cost']:.2f}")
    print(f"Baseline Discomfort: {baseline_metrics['discomfort']:.2f} deg-hrs")
    print(f"Baseline Cycles: {baseline_metrics['cycles']}")
    
    # Step 6: Robustness analysis
    print("\n[6/8] Running robustness analysis...")
    robustness_results = {}
    
    # Run multiple trials for each noise level to get statistics
    n_trials = 3
    noise_levels = [0.0, 0.2, 0.5]
    
    for noise_std in noise_levels:
        costs_trials = []
        for trial in range(n_trials):
            test_env_noise = SafeHomeEnv(test_data, noise_std=noise_std)
            obs, _ = test_env_noise.reset()
            
            temp_results = {'cost': [], 'action': [], 'temp': []}
            done = False
            
            for _ in range(len(test_data)):
                if done:
                    break
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = test_env_noise.step(action)
                done = terminated or truncated
                
                temp_results['cost'].append(info['cost'])
                temp_results['action'].append(action)
                temp_results['temp'].append(info['temp'])
            
            temp_metrics = calculate_metrics(temp_results, test_data)
            costs_trials.append(temp_metrics['cost'])
        
        robustness_results[f'σ={noise_std}'] = {
            'cost': np.mean(costs_trials),
            'std': np.std(costs_trials) if len(costs_trials) > 1 else costs_trials[0] * 0.05
        }
    
    # Step 7: Generate visualizations
    print("\n[7/8] Generating visualizations...")
    visualizer = ResultVisualizer()
    
    # Fig 1: Micro-Dynamics
    visualizer.fig1_micro_dynamics(pi_results, baseline_results, start_hour=100, duration_hours=3)
    print("  ✓ Fig 1: Micro-Dynamics & Safety Verification")
    
    # Fig 2: Policy Heatmap
    visualizer.fig2_policy_heatmap(model, test_env, test_data)
    print("  ✓ Fig 2: Policy Heatmap")
    
    # Fig 3: Radar Chart
    visualizer.fig3_radar_chart(pi_metrics, baseline_metrics)
    print("  ✓ Fig 3: Multi-Objective Radar Chart")
    
    # Fig 4: Robustness Analysis
    visualizer.fig4_robustness_analysis(robustness_results)
    print("  ✓ Fig 4: Robustness Analysis")
    
    # Fig 5: Cumulative Cost
    visualizer.fig5_cumulative_cost(pi_results, baseline_results)
    print("  ✓ Fig 5: Cumulative Cost Curve")
    
    # Fig 6: Comfort Distribution
    visualizer.fig6_comfort_distribution(pi_results, baseline_results)
    print("  ✓ Fig 6: Comfort Distribution")
    
    # Step 8: Generate tables
    print("\n[8/8] Generating tables...")
    
    # Table 1: System Hyperparameters
    hyperparams = {
        'Thermal Resistance (R)': 0.5,
        'Thermal Capacitance (C)': 0.1,
        'Coefficient of Performance (COP)': 3.0,
        'Learning Rate': 3e-4,
        'Reward Weight (Comfort)': 10.0,
        'Reward Weight (Cost)': 1.0,
        'Reward Weight (Safety)': 0.1,
        'Min Lockout Time (min)': 15
    }
    save_table('Table1_Hyperparameters.txt', 'Table 1: System Hyperparameters', hyperparams)
    print("  ✓ Table 1: System Hyperparameters")
    
    # Table 2: Overall Performance
    performance = {
        'PI-DRL Total Cost ($)': pi_metrics['cost'],
        'Baseline Total Cost ($)': baseline_metrics['cost'],
        'PI-DRL Discomfort (deg-hrs)': pi_metrics['discomfort'],
        'Baseline Discomfort (deg-hrs)': baseline_metrics['discomfort'],
        'PI-DRL Switching Count': pi_metrics['cycles'],
        'Baseline Switching Count': baseline_metrics['cycles'],
        'PI-DRL Energy (kWh)': pi_metrics['carbon'] / 0.5,
        'Baseline Energy (kWh)': baseline_metrics['carbon'] / 0.5
    }
    save_table('Table2_OverallPerformance.txt', 'Table 2: Overall Performance', performance)
    print("  ✓ Table 2: Overall Performance")
    
    # Table 3: Safety Analysis
    safety_analysis = {
        'Total Blocked Actions': len(pi_results['blocked']),
        'Blocked Actions (%)': len(pi_results['blocked']) / len(pi_results['action']) * 100 if pi_results['action'] else 0,
        'Average Time Since Switch (min)': np.mean([b['time_since_switch'] 
                                                    for b in pi_results['blocked']]) if pi_results['blocked'] else 0,
        'Min Lockout Time (min)': 15
    }
    save_table('Table3_SafetyAnalysis.txt', 'Table 3: Safety Analysis', safety_analysis)
    print("  ✓ Table 3: Safety Analysis")
    
    # Table 4: Grid Impact
    peak_hours_mask = test_data['Hour'].between(17, 20).values[:len(pi_results['action'])]
    off_peak_mask = ~peak_hours_mask
    
    pi_peak_avg = np.mean([pi_results['action'][i] for i in range(len(pi_results['action'])) 
                          if peak_hours_mask[i]]) if np.any(peak_hours_mask) else 0
    pi_offpeak_avg = np.mean([pi_results['action'][i] for i in range(len(pi_results['action'])) 
                             if off_peak_mask[i]]) if np.any(off_peak_mask) else 0
    
    baseline_peak_avg = np.mean([baseline_results['action'][i] for i in range(len(baseline_results['action'])) 
                                if peak_hours_mask[i]]) if np.any(peak_hours_mask) else 0
    baseline_offpeak_avg = np.mean([baseline_results['action'][i] for i in range(len(baseline_results['action'])) 
                                   if off_peak_mask[i]]) if np.any(off_peak_mask) else 0
    
    grid_impact = {
        'PI-DRL Peak Hours (17-21) Avg Power': pi_peak_avg,
        'PI-DRL Off-Peak Avg Power': pi_offpeak_avg,
        'Baseline Peak Hours (17-21) Avg Power': baseline_peak_avg,
        'Baseline Off-Peak Avg Power': baseline_offpeak_avg,
        'Peak Load Reduction (%)': (baseline_peak_avg - pi_peak_avg) / baseline_peak_avg * 100 if baseline_peak_avg > 0 else 0
    }
    save_table('Table4_GridImpact.txt', 'Table 4: Grid Impact', grid_impact)
    print("  ✓ Table 4: Grid Impact")
    
    print("\n" + "=" * 60)
    print("COMPLETE! All outputs saved to 'output/' directory")
    print("=" * 60)
    print("\nGenerated Files:")
    print("  Figures:")
    print("    - Fig1_MicroDynamics_Safety.png")
    print("    - Fig2_PolicyHeatmap.png")
    print("    - Fig3_RadarChart.png")
    print("    - Fig4_RobustnessAnalysis.png")
    print("    - Fig5_CumulativeCost.png")
    print("    - Fig6_ComfortDistribution.png")
    print("  Tables:")
    print("    - Table1_Hyperparameters.txt")
    print("    - Table2_OverallPerformance.txt")
    print("    - Table3_SafetyAnalysis.txt")
    print("    - Table4_GridImpact.txt")


if __name__ == "__main__":
    main()
