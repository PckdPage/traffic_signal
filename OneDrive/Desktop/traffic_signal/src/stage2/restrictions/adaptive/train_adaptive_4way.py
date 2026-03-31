"""
Adaptive 4-Way Intersection Training Script
============================================

Trains a SINGLE DQN model that handles ANY turn-restriction combination
for a 4-way cross-junction.  Each episode uses a freshly drawn random
restriction set, so the model learns to generalise across all 4096 possible
restriction combinations.

The trained model is saved to:
    data/models/adaptive/dqn_4way_adaptive.zip

After training, a validation run tests the model on 10 random restriction
combinations and compares its performance against a fixed-time baseline.

Usage
-----
    # Train with defaults (100k steps):
    python train_adaptive_4way.py

    # Custom timesteps:
    python train_adaptive_4way.py --timesteps 200000

    # Show SUMO GUI during training (slow, for debugging):
    python train_adaptive_4way.py --gui

    # Skip training — validate a pre-trained model:
    python train_adaptive_4way.py --validate-only

    # More validation scenarios:
    python train_adaptive_4way.py --validate-only --n-tests 20
"""

import os
import sys
import argparse
from datetime import datetime
from typing import Dict, List

import numpy as np

# ── Project root ──────────────────────────────────────────────────────────────
project_root: str = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
)
sys.path.append(project_root)

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
from stable_baselines3.common.callbacks import BaseCallback

from src.stage2.restrictions.adaptive.adaptive_environment import (
    AdaptiveRestrictionEnv,
    generate_random_restrictions,
    encode_restriction_flags,
    write_adaptive_route_file,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
MODEL_DIR  = os.path.join(project_root, "data", "models", "adaptive")
MODEL_PATH = os.path.join(MODEL_DIR, "dqn_4way_adaptive")
LOG_DIR    = os.path.join(project_root, "logs", "adaptive", "4way")

INTERSECTION_TYPE = "4way"
EDGES             = ["north_in", "east_in", "south_in", "west_in"]
PHASE_DURATION    = 30    # seconds per phase for the fixed-time baseline


# ── Training callback ─────────────────────────────────────────────────────────

class EpisodeLogCallback(BaseCallback):
    """Prints per-episode reward + ASCII sparkline trend every N episodes."""

    def __init__(self, log_interval: int = 5, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.log_interval = log_interval
        self._ep_rewards: List[float] = []
        self._ep_count    = 0

    @staticmethod
    def _sparkline(values: List[float], width: int = 30) -> str:
        """ASCII bar showing reward trend across recent episodes.
        Higher bar = better (less negative) reward.
        Uses only plain ASCII so it works on any Windows terminal.
        """
        sample = values[-width:]
        if len(sample) < 2:
            return "." * len(sample)
        mn, mx = min(sample), max(sample)
        rng = mx - mn or 1
        levels = " .-=+*#@"   # 8 levels, fully ASCII
        return "".join(levels[min(7, int((v - mn) / rng * 7))] for v in sample)

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            ep = info.get("episode")
            if ep is None:
                continue

            self._ep_count += 1
            r    = float(ep["r"])
            self._ep_rewards.append(r)
            best = max(self._ep_rewards)

            # ── Per-episode single line ───────────────────────────────────
            print(
                f"  Ep {self._ep_count:>4d} | "
                f"step {self.num_timesteps:>7,d} | "
                f"reward {r:>10.1f} | "
                f"best {best:>10.1f}"
            )

            # ── Summary block every N episodes ────────────────────────────
            if self._ep_count % self.log_interval == 0:
                recent  = float(np.mean(self._ep_rewards[-self.log_interval:]))
                overall = float(np.mean(self._ep_rewards))
                spark   = self._sparkline(self._ep_rewards)

                trend_label = ""
                if len(self._ep_rewards) >= 2 * self.log_interval:
                    prev  = float(np.mean(
                        self._ep_rewards[-2 * self.log_interval: -self.log_interval]
                    ))
                    delta = recent - prev
                    arrow = "IMPROVING" if delta > 0 else "DECLINING"
                    trend_label = f"  {arrow} ({delta:+.0f})"

                print(f"  {'-'*62}")
                print(
                    f"  Last-{self.log_interval} mean: {recent:>10.1f}  |  "
                    f"Overall mean: {overall:>10.1f}{trend_label}"
                )
                print(f"  Reward trend (each bar = 1 ep, taller = better):")
                print(f"  [{spark}]")
                print(f"  {'-'*62}")
        return True


# ── Baseline helper ───────────────────────────────────────────────────────────

def _run_baseline_episode(
    restrictions: Dict[str, bool],
    slot: int,
    duration: int = 600,
) -> Dict[str, float]:
    """Run a fixed-time-control episode with the given restrictions.

    Args:
        restrictions: Turn-restriction flags for this episode.
        slot:         File-slot index for the route file.
        duration:     Number of simulation steps to run.

    Returns:
        dict with keys ``avg_wait``, ``max_queue``, ``throughput``.
    """
    import traci as _traci

    route_file   = write_adaptive_route_file(INTERSECTION_TYPE, restrictions, slot=slot)
    network_file = os.path.join(project_root, "sumo", "networks",
                                f"{INTERSECTION_TYPE}.net.xml")

    try:
        if _traci.isLoaded():
            _traci.close()
    except Exception:
        pass

    _traci.start([
        "sumo",
        "-n", network_file,
        "-r", route_file,
        "--no-step-log", "--no-warnings",
        "--waiting-time-memory", "100",
        "--time-to-teleport", "-1",
        "--start",
    ])

    # Discover green phases
    try:
        tls_id       = _traci.trafficlight.getIDList()[0]
        logic        = _traci.trafficlight.getAllProgramLogics(tls_id)[0]
        green_phases = [i for i, p in enumerate(logic.phases)
                        if "G" in p.state or "g" in p.state]
    except Exception:
        green_phases = [0]
    if not green_phases:
        green_phases = [0]

    total_wait  = 0.0
    max_queue   = 0
    phase_idx   = 0
    phase_timer = 0

    for _ in range(duration):
        phase_timer += 1
        if phase_timer >= PHASE_DURATION:
            phase_idx   = (phase_idx + 1) % len(green_phases)
            phase_timer = 0
            try:
                _traci.trafficlight.setPhase(tls_id, green_phases[phase_idx])
            except Exception:
                pass

        _traci.simulationStep()

        step_wait  = 0.0
        step_queue = 0
        for edge in EDGES:
            try:
                vehs       = _traci.edge.getLastStepVehicleIDs(edge)
                step_wait += sum(_traci.vehicle.getWaitingTime(v) for v in vehs)
                step_queue += _traci.edge.getLastStepHaltingNumber(edge)
            except Exception:
                pass
        total_wait += step_wait
        max_queue   = max(max_queue, step_queue)

    try:
        throughput = _traci.simulation.getArrivedNumber()
    except Exception:
        throughput = 0

    _traci.close()

    return {
        "avg_wait":   total_wait / max(duration, 1),
        "max_queue":  max_queue,
        "throughput": throughput,
    }


# ── Training ──────────────────────────────────────────────────────────────────

def train(
    total_timesteps: int = 1_000_000,
    gui: bool = False,
    traffic_mode: str = "normal",
) -> str:
    """Train the adaptive 4-way DQN model.

    Args:
        total_timesteps: Total environment steps to train for.
        gui:             Show SUMO GUI during training (slow).
        traffic_mode:    Traffic intensity: ``'normal'``, ``'medium'``, ``'heavy'``.

    Returns:
        Path to the saved model (without ``.zip`` extension).
    """
    print(f"\n{'='*65}")
    print("  ADAPTIVE 4-WAY MODEL — TRAINING")
    print(f"{'='*65}")
    print(f"  Timesteps   : {total_timesteps:,}")
    print(f"  Traffic mode: {traffic_mode}")
    print(f"  GUI         : {gui}")
    print(f"  Start time  : {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"  Save path   : {MODEL_PATH}.zip")
    print(f"{'='*65}\n")

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    def make_env():
        return Monitor(AdaptiveRestrictionEnv(
            intersection_type=INTERSECTION_TYPE,
            traffic_mode=traffic_mode,
            gui=gui,
        ))

    env = DummyVecEnv([make_env])
    env = VecMonitor(env)   # enables rollout/ep_rew_mean in SB3 table + callback

    model = DQN(
        "MlpPolicy",
        env,
        learning_rate           = 0.0001,
        buffer_size             = 200_000,
        learning_starts         = 3_000,
        batch_size              = 128,
        tau                     = 1.0,
        gamma                   = 0.99,
        train_freq              = 4,
        gradient_steps          = 1,
        target_update_interval  = 2_000,
        exploration_fraction    = 0.3,       # explore for 300k steps (~500 eps)
        exploration_initial_eps = 1.0,
        exploration_final_eps   = 0.05,
        policy_kwargs           = dict(net_arch=[128, 128]),   # bigger network
        verbose                 = 1,
    )

    callback = EpisodeLogCallback(log_interval=5)
    model.learn(total_timesteps=total_timesteps, callback=callback)

    model.save(MODEL_PATH)
    env.close()

    print(f"\n  Training complete!")
    print(f"  Model saved: {MODEL_PATH}.zip")
    print(f"  End time   : {datetime.now():%Y-%m-%d %H:%M:%S}\n")
    return MODEL_PATH


# ── Validation ────────────────────────────────────────────────────────────────

def validate_model(
    model_path: str,
    n_tests: int = 10,
    gui: bool = False,
) -> None:
    """Test the trained model on n_tests random restriction combinations.

    For each combination the model is run for 600 steps (10 simulated
    minutes) and compared against a fixed-time-control baseline with
    identical restrictions.

    Args:
        model_path: Path to saved DQN model (without ``.zip``).
        n_tests:    Number of random restriction scenarios to test.
        gui:        Show SUMO GUI during validation (very slow).
    """
    print(f"\n{'='*65}")
    print(f"  VALIDATION  —  {n_tests} random restriction scenarios  (4-way)")
    print(f"{'='*65}")

    model = DQN.load(model_path)
    STEPS = 600   # 10 simulated minutes per test

    ai_waits:       List[float] = []
    baseline_waits: List[float] = []

    for i in range(1, n_tests + 1):
        restrictions = generate_random_restrictions(INTERSECTION_TYPE)
        flags        = encode_restriction_flags(restrictions, INTERSECTION_TYPE)
        active       = [k for k, v in restrictions.items() if v]
        blocked      = [k for k, v in restrictions.items() if not v]

        print(f"\n  Test {i:>2}/{n_tests}")
        print(f"    Active : {', '.join(active)}")
        print(f"    Blocked: {', '.join(blocked) if blocked else 'none'}")

        # ── AI run ────────────────────────────────────────────────────────
        env = AdaptiveRestrictionEnv(INTERSECTION_TYPE, gui=gui)
        # Force the specific restrictions
        env.restrictions      = restrictions
        env.restriction_flags = flags
        route_file = write_adaptive_route_file(INTERSECTION_TYPE, restrictions, slot=i)
        env._start_sumo(route_file)
        env.step_count = env.time_since_change = 0
        env.current_phase = env.green_phases[0] if env.green_phases else 0
        try:
            import traci
            traci.trafficlight.setPhase(env.tls_id, env.current_phase)
            for _ in range(10):
                traci.simulationStep()
        except Exception:
            pass

        obs = np.concatenate([env._traffic_metrics(), flags])
        ai_total_wait = 0.0
        ai_max_queue  = 0

        for _ in range(STEPS):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, _, _ = env.step(int(action))
            try:
                for edge in EDGES:
                    vehs           = traci.edge.getLastStepVehicleIDs(edge)
                    ai_total_wait += sum(traci.vehicle.getWaitingTime(v) for v in vehs)
                    q              = traci.edge.getLastStepHaltingNumber(edge)
                    ai_max_queue   = max(ai_max_queue, q)
            except Exception:
                pass
            if done:
                break
        env.close()

        ai_avg = ai_total_wait / max(STEPS, 1)
        ai_waits.append(ai_avg)

        # ── Baseline run ─────────────────────────────────────────────────
        bl = _run_baseline_episode(restrictions, slot=i + 50, duration=STEPS)
        baseline_waits.append(bl["avg_wait"])

        improvement = 0.0
        if bl["avg_wait"] > 0:
            improvement = (bl["avg_wait"] - ai_avg) / bl["avg_wait"] * 100

        print(f"    AI avg wait      : {ai_avg:>8.2f} s/step")
        print(f"    Baseline avg wait: {bl['avg_wait']:>8.2f} s/step")
        print(f"    Improvement      : {improvement:>+7.1f} %")

    # ── Summary ───────────────────────────────────────────────────────────
    print(f"\n{'-'*65}")
    print(f"  SUMMARY over {n_tests} scenarios:")
    print(f"    AI       mean wait: {np.mean(ai_waits):.2f} s  "
          f"(std {np.std(ai_waits):.2f})")
    print(f"    Baseline mean wait: {np.mean(baseline_waits):.2f} s  "
          f"(std {np.std(baseline_waits):.2f})")
    overall = 0.0
    if np.mean(baseline_waits) > 0:
        overall = (
            (np.mean(baseline_waits) - np.mean(ai_waits))
            / np.mean(baseline_waits) * 100
        )
    print(f"    Overall improvement: {overall:+.1f} %")
    print(f"{'='*65}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train / validate the adaptive 4-way restriction DQN model"
    )
    parser.add_argument(
        "--timesteps", type=int, default=1_000_000,
        help="Total training timesteps (default: 1000000)",
    )
    parser.add_argument(
        "--traffic-mode", type=str, default="normal",
        choices=["normal", "medium", "heavy"],
        help="Traffic intensity used during training (default: normal)",
    )
    parser.add_argument(
        "--gui", action="store_true",
        help="Show SUMO GUI during training/validation (very slow)",
    )
    parser.add_argument(
        "--validate-only", action="store_true",
        help="Skip training — load existing model and run validation only",
    )
    parser.add_argument(
        "--n-tests", type=int, default=10,
        help="Number of random scenarios for validation (default: 10)",
    )
    args = parser.parse_args()

    if args.validate_only:
        if not os.path.exists(MODEL_PATH + ".zip"):
            print(f"No model found at {MODEL_PATH}.zip")
            print("Train first: python train_adaptive_4way.py")
            return
    else:
        train(
            total_timesteps = args.timesteps,
            gui             = args.gui,
            traffic_mode    = args.traffic_mode,
        )

    validate_model(MODEL_PATH, n_tests=args.n_tests, gui=args.gui)


if __name__ == "__main__":
    main()
