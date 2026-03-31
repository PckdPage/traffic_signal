"""
Adaptive Restriction Environment for Traffic Signal Control
===========================================================

Provides ONE Gym environment that can train a single DQN model to handle
ANY turn-restriction combination for 3-way or 4-way intersections.

At the start of every training episode a new random set of turn restrictions
is drawn.  The restriction flags are appended to the observation so the agent
can condition its phase-selection policy on which movements are currently open.

State vector
------------
3-way  shape (15,):  [6 traffic metrics  |  9 restriction flags]
4-way  shape (20,):  [8 traffic metrics  | 12 restriction flags]

Traffic metrics (per incoming edge, normalised to [0, 1]):
    density   = vehicles_on_edge / 20
    wait_norm = avg_waiting_time  / 100

Restriction flags (same order used in app.py and restriction_configs.py):
    0.0 = turn blocked  |  1.0 = turn allowed

3-way flags (9):
    north_straight*, north_left, north_right,
    east_straight,  east_left*, east_right,
    west_straight,  west_left,  west_right*
    (* always 0.0 — physically impossible in a T-junction)

4-way flags (12):
    north_straight, north_left,  north_right,
    east_straight,  east_left,   east_right,
    south_straight, south_left,  south_right,
    west_straight,  west_left,   west_right

Action space
------------
Discrete(3) for 3-way  /  Discrete(4) for 4-way
Each integer maps to a green phase in the loaded SUMO TLS program.

Usage
-----
    from src.stage2.restrictions.adaptive.adaptive_environment import (
        AdaptiveRestrictionEnv, generate_random_restrictions,
        encode_restriction_flags, write_adaptive_route_file,
    )

    env = AdaptiveRestrictionEnv('3way')
    obs, info = env.reset()
    obs, reward, done, truncated, info = env.step(env.action_space.sample())
    env.close()
"""

import os
import sys
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import gymnasium as gym
import traci

# ── Project root (5 levels up from this file) ────────────────────────────────
# adaptive_environment.py lives at:
#   traffic_signal/src/stage2/restrictions/adaptive/adaptive_environment.py
project_root: str = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
)
sys.path.append(project_root)


# ── Route maps ────────────────────────────────────────────────────────────────
# Tuples: (route_id, from_edge, to_edge, restriction_flag_key)
# Mirrors app.py's generate_custom_route_file() exactly.

ROUTE_MAP_3WAY: List[Tuple[str, str, str, str]] = [
    ("route_n_e", "north_in", "east_out",  "north_left"),
    ("route_n_w", "north_in", "west_out",  "north_right"),
    ("route_e_n", "east_in",  "north_out", "east_right"),
    ("route_e_w", "east_in",  "west_out",  "east_straight"),
    ("route_w_n", "west_in",  "north_out", "west_left"),
    ("route_w_e", "west_in",  "east_out",  "west_straight"),
]

ROUTE_MAP_4WAY: List[Tuple[str, str, str, str]] = [
    ("route_n_s", "north_in", "south_out", "north_straight"),
    ("route_n_e", "north_in", "east_out",  "north_left"),
    ("route_n_w", "north_in", "west_out",  "north_right"),
    ("route_e_w", "east_in",  "west_out",  "east_straight"),
    ("route_e_s", "east_in",  "south_out", "east_left"),
    ("route_e_n", "east_in",  "north_out", "east_right"),
    ("route_s_n", "south_in", "north_out", "south_straight"),
    ("route_s_w", "south_in", "west_out",  "south_left"),
    ("route_s_e", "south_in", "east_out",  "south_right"),
    ("route_w_e", "west_in",  "east_out",  "west_straight"),
    ("route_w_n", "west_in",  "north_out", "west_left"),
    ("route_w_s", "west_in",  "south_out", "west_right"),
]

# Ordered flag names — this order defines both the state encoding and the
# restriction dict keys used throughout the project.
FLAGS_ORDER_3WAY: List[str] = [
    "north_straight", "north_left",   "north_right",
    "east_straight",  "east_left",    "east_right",
    "west_straight",  "west_left",    "west_right",
]

FLAGS_ORDER_4WAY: List[str] = [
    "north_straight", "north_left",   "north_right",
    "east_straight",  "east_left",    "east_right",
    "south_straight", "south_left",   "south_right",
    "west_straight",  "west_left",    "west_right",
]

# Flags that correspond to PHYSICALLY POSSIBLE routes in a 3-way T-junction.
# The remaining flags (north_straight, east_left, west_right) always stay
# False because no such route exists in the SUMO 3-way network.
RANDOMIZABLE_FLAGS_3WAY: set = {
    "north_left", "north_right",
    "east_straight", "east_right",
    "west_left", "west_straight",
}

# Vehicle emission probabilities per traffic mode
VEHICLE_PROBS: Dict[str, Dict[str, float]] = {
    "normal": {"car": 0.075,  "motorcycle": 0.0525, "bus": 0.015,  "truck": 0.0075},
    "medium": {"car": 0.15,   "motorcycle": 0.105,  "bus": 0.03,   "truck": 0.015},
    "heavy":  {"car": 0.2,    "motorcycle": 0.14,   "bus": 0.04,   "truck": 0.02},
}

_VTYPES_XML = (
    '    <vType id="car"        length="4.5"  maxSpeed="13.888" accel="2.6" decel="4.5" sigma="0.5"/>\n'
    '    <vType id="motorcycle" length="2.0"  maxSpeed="16.666" accel="3.0" decel="5.0" sigma="0.5"/>\n'
    '    <vType id="bus"        length="12.0" maxSpeed="11.111" accel="1.2" decel="4.0" sigma="0.5"/>\n'
    '    <vType id="truck"      length="10.0" maxSpeed="9.722"  accel="1.0" decel="4.0" sigma="0.5"/>'
)


# ── Public helper functions ───────────────────────────────────────────────────

def generate_random_restrictions(intersection_type: str) -> Dict[str, bool]:
    """Return a random restriction dict guaranteed to have at least one open route.

    For a 3-way intersection the physically impossible turns
    (north_straight, east_left, west_right) are always False.
    Each physically possible flag is independently set to True with 70 %
    probability, and the loop repeats until at least one flag is True.

    Args:
        intersection_type: ``'3way'`` or ``'4way'``

    Returns:
        Dict mapping every flag name to True (allowed) or False (blocked).
    """
    if intersection_type == "3way":
        randomizable = list(RANDOMIZABLE_FLAGS_3WAY)
        while True:
            flags: Dict[str, bool] = {f: False for f in FLAGS_ORDER_3WAY}
            for f in randomizable:
                flags[f] = random.random() < 0.70   # 70 % open
            if any(flags[f] for f in randomizable):
                return flags
    else:  # 4way
        while True:
            flags = {f: (random.random() < 0.70) for f in FLAGS_ORDER_4WAY}
            if any(flags.values()):
                return flags


def encode_restriction_flags(
    restrictions: Dict[str, bool],
    intersection_type: str,
) -> np.ndarray:
    """Convert a restriction dict to an ordered float32 array (0.0 / 1.0).

    The ordering matches FLAGS_ORDER_3WAY / FLAGS_ORDER_4WAY so that the
    same slice of the state vector always corresponds to the same flag.

    Args:
        restrictions:      Mapping flag_name → allowed (True/False).
        intersection_type: ``'3way'`` or ``'4way'``.

    Returns:
        np.ndarray of shape (9,) for 3-way or (12,) for 4-way.
    """
    order = FLAGS_ORDER_3WAY if intersection_type == "3way" else FLAGS_ORDER_4WAY
    return np.array(
        [1.0 if restrictions.get(f, False) else 0.0 for f in order],
        dtype=np.float32,
    )


def write_adaptive_route_file(
    intersection_type: str,
    restrictions: Dict[str, bool],
    slot: int = 0,
    traffic_mode: str = "normal",
) -> str:
    """Write a SUMO .rou.xml file for the given restriction combination.

    Uses a rotating pool of 10 file slots (slot % 10) to avoid disk bloat
    when training for many episodes.

    Args:
        intersection_type: ``'3way'`` or ``'4way'``.
        restrictions:      Mapping flag_name → allowed.
        slot:              Integer used to name the file (rotates mod 10).
        traffic_mode:      One of ``'normal'``, ``'medium'``, ``'heavy'``.

    Returns:
        Absolute path to the written .rou.xml file.
    """
    probs   = VEHICLE_PROBS.get(traffic_mode, VEHICLE_PROBS["normal"])
    rmap    = ROUTE_MAP_3WAY if intersection_type == "3way" else ROUTE_MAP_4WAY
    allowed = [
        (rid, fin, fout)
        for rid, fin, fout, flag in rmap
        if restrictions.get(flag, False)
    ]

    if not allowed:
        raise ValueError(
            f"[write_adaptive_route_file] All routes are blocked for "
            f"{intersection_type} — ensure generate_random_restrictions() "
            "guarantees at least one open route."
        )

    lines = [
        "<?xml version='1.0' encoding='UTF-8'?>",
        (
            '<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
            'xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">'
        ),
        _VTYPES_XML,
    ]
    for rid, fin, fout in allowed:
        lines.append(f'    <route id="{rid}" edges="{fin} {fout}"/>')

    fid = 0
    for rid, _, _ in allowed:
        for vt in ("car", "motorcycle", "bus", "truck"):
            lines.append(
                f'    <flow id="flow_{fid}" type="{vt}" route="{rid}" '
                f'begin="0" end="3600" probability="{probs[vt]}" '
                f'departLane="best" departSpeed="max"/>'
            )
            fid += 1
    lines.append("</routes>")

    routes_dir = os.path.join(project_root, "sumo", "routes")
    os.makedirs(routes_dir, exist_ok=True)
    path = os.path.join(
        routes_dir, f"{intersection_type}_adaptive_slot{slot % 10}.rou.xml"
    )
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


# ── Environment ───────────────────────────────────────────────────────────────

class AdaptiveRestrictionEnv(gym.Env):
    """Gym environment with randomised per-episode turn restrictions.

    The agent sees **both** live traffic metrics and the current restriction
    flags in every observation, enabling it to adapt its phase-selection
    policy without needing to be retrained for each restriction scenario.

    Attributes:
        intersection_type: ``'3way'`` or ``'4way'``.
        traffic_mode:      ``'normal'``, ``'medium'``, or ``'heavy'``.
        gui:               If True, launch ``sumo-gui`` instead of ``sumo``.
        restrictions:      Current episode's restriction dict (set in reset).
        restriction_flags: Float32 encoding of ``restrictions`` (set in reset).
        episode_count:     Number of episodes completed so far.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        intersection_type: str = "4way",
        traffic_mode: str = "normal",
        gui: bool = False,
    ) -> None:
        super().__init__()
        assert intersection_type in ("3way", "4way"), (
            f"intersection_type must be '3way' or '4way', got '{intersection_type}'"
        )

        self.intersection_type = intersection_type
        self.traffic_mode      = traffic_mode
        self.gui               = gui

        self.network_file = os.path.join(
            project_root, "sumo", "networks", f"{intersection_type}.net.xml"
        )

        # Dimension constants
        if intersection_type == "3way":
            self.edges       = ["north_in", "east_in", "west_in"]
            self.n_traffic   = 6    # 3 edges × 2 metrics
            self.n_flags     = 9
            self.n_actions   = 3
            self.flags_order = FLAGS_ORDER_3WAY
        else:
            self.edges       = ["north_in", "east_in", "south_in", "west_in"]
            self.n_traffic   = 8    # 4 edges × 2 metrics
            self.n_flags     = 12
            self.n_actions   = 4
            self.flags_order = FLAGS_ORDER_4WAY

        # Gym spaces
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0,
            shape=(self.n_traffic + self.n_flags,),
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Discrete(self.n_actions)

        # TLS state
        self.tls_id             = "center"
        self.green_phases: List[int] = []
        self.current_phase      = 0
        self.min_green_duration = 10
        self.time_since_change  = 0

        # Episode tracking
        self.episode_length = 600   # 10 simulated minutes — ~500 eps per 300k steps
        self.step_count     = 0
        self.episode_count  = 0

        # Current episode restrictions (populated in reset())
        self.restrictions:      Dict[str, bool] = {}
        self.restriction_flags: np.ndarray      = np.zeros(self.n_flags, dtype=np.float32)

    # ── SUMO management ───────────────────────────────────────────────────────

    def _close_sumo(self) -> None:
        """Safely close the TraCI connection if one is active."""
        try:
            if traci.isLoaded():
                traci.close()
        except Exception:
            pass

    def _start_sumo(self, route_file: str) -> None:
        """Start a fresh SUMO process attached to route_file."""
        self._close_sumo()
        binary = "sumo-gui" if self.gui else "sumo"
        traci.start([
            binary,
            "-n", self.network_file,
            "-r", route_file,
            "--no-step-log",
            "--waiting-time-memory", "100",
            "--time-to-teleport", "-1",
            "--no-warnings",
            "--start",
        ])
        # Discover which phases are green in the loaded TLS program
        try:
            logic = traci.trafficlight.getAllProgramLogics(self.tls_id)[0]
            self.green_phases = [
                i for i, p in enumerate(logic.phases)
                if "G" in p.state or "g" in p.state
            ]
        except Exception:
            self.green_phases = []
        if not self.green_phases:
            self.green_phases = [0]

    # ── Observation / reward ─────────────────────────────────────────────────

    def _traffic_metrics(self) -> np.ndarray:
        """Return [density, wait_norm] per edge — shape (n_traffic,)."""
        metrics: List[float] = []
        for edge in self.edges:
            try:
                vehs    = traci.edge.getLastStepVehicleIDs(edge)
                density = min(len(vehs) / 20.0, 1.0)
                wait    = (
                    float(np.mean([traci.vehicle.getWaitingTime(v) for v in vehs]))
                    if vehs else 0.0
                )
                wait_n  = min(wait / 100.0, 1.0)
            except Exception:
                density, wait_n = 0.0, 0.0
            metrics.extend([density, wait_n])
        return np.array(metrics, dtype=np.float32)

    def _reward(self) -> float:
        """Reward = –(total_waiting / 100 + total_queued_vehicles)."""
        total_wait  = 0.0
        total_queue = 0
        for edge in self.edges:
            try:
                vehs        = traci.edge.getLastStepVehicleIDs(edge)
                total_wait += sum(traci.vehicle.getWaitingTime(v) for v in vehs)
                total_queue += traci.edge.getLastStepHaltingNumber(edge)
            except Exception:
                pass
        return -(total_wait / 100.0 + total_queue)

    # ── Gym API ───────────────────────────────────────────────────────────────

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self.episode_count += 1

        # ── Draw new random restrictions ──────────────────────────────────
        self.restrictions      = generate_random_restrictions(self.intersection_type)
        self.restriction_flags = encode_restriction_flags(
            self.restrictions, self.intersection_type
        )

        active  = [k for k, v in self.restrictions.items() if v]
        blocked = [k for k, v in self.restrictions.items() if not v]
        print(
            f"\n  Ep {self.episode_count:>4d} | "
            f"open {len(active):>2d}/{len(self.restrictions)} | "
            f"blocked: {', '.join(blocked) if blocked else 'none'}"
        )

        # ── Write restriction-specific route file ─────────────────────────
        route_file = write_adaptive_route_file(
            self.intersection_type,
            self.restrictions,
            slot=self.episode_count,
            traffic_mode=self.traffic_mode,
        )
        self._start_sumo(route_file)

        self.step_count        = 0
        self.current_phase     = self.green_phases[0]
        self.time_since_change = 0

        try:
            traci.trafficlight.setPhase(self.tls_id, self.current_phase)
        except Exception:
            pass

        for _ in range(10):   # short warm-up
            traci.simulationStep()

        obs = np.concatenate([self._traffic_metrics(), self.restriction_flags])
        return obs, {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        n      = len(self.green_phases)
        target = self.green_phases[int(action) % n]

        if (
            target != self.current_phase
            and self.time_since_change >= self.min_green_duration
        ):
            try:
                traci.trafficlight.setPhase(self.tls_id, target)
            except Exception:
                pass
            self.current_phase     = target
            self.time_since_change = 0

        traci.simulationStep()
        self.step_count        += 1
        self.time_since_change += 1

        obs    = np.concatenate([self._traffic_metrics(), self.restriction_flags])
        reward = self._reward()
        done   = self.step_count >= self.episode_length
        return obs, reward, done, False, {}

    def close(self) -> None:
        self._close_sumo()
