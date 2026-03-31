# Adaptive Restriction Models

Train **one** DQN model per intersection type that handles **any** turn-restriction
combination at runtime — no per-scenario retraining needed.

## How it works

| Aspect | Generic model | Adaptive model |
|---|---|---|
| Trained on | Fixed routes (all open) | Random restrictions every episode |
| State | 6 traffic values (3-way) | 15 values: 6 traffic + 9 restriction flags |
| State | 8 traffic values (4-way) | 20 values: 8 traffic + 12 restriction flags |
| When to use | No restrictions selected | Any restriction checkbox checked |

The restriction flags (0 = blocked, 1 = allowed) are appended to the
observation so the agent knows **which movements have traffic** and can avoid
holding green time for empty directions.

## Files

```
adaptive/
├── adaptive_environment.py   # AdaptiveRestrictionEnv + helpers
├── train_adaptive_3way.py    # Train & validate 3-way adaptive model
├── train_adaptive_4way.py    # Train & validate 4-way adaptive model
└── README.md                 # This file
```

## State representation

### 3-way  →  shape (15,)
```
Index  0: north_in density         (vehicles / 20, capped at 1)
Index  1: north_in avg_wait_norm   (seconds / 100, capped at 1)
Index  2: east_in  density
Index  3: east_in  avg_wait_norm
Index  4: west_in  density
Index  5: west_in  avg_wait_norm
Index  6: flag: north_straight     (always 0 — not physical in T-junction)
Index  7: flag: north_left
Index  8: flag: north_right
Index  9: flag: east_straight
Index 10: flag: east_left          (always 0 — not physical in T-junction)
Index 11: flag: east_right
Index 12: flag: west_straight
Index 13: flag: west_left
Index 14: flag: west_right         (always 0 — not physical in T-junction)
```

### 4-way  →  shape (20,)
```
Index  0–7:  traffic metrics (north/east/south/west × density, wait_norm)
Index  8:    flag: north_straight
Index  9:    flag: north_left
Index 10:    flag: north_right
Index 11:    flag: east_straight
Index 12:    flag: east_left
Index 13:    flag: east_right
Index 14:    flag: south_straight
Index 15:    flag: south_left
Index 16:    flag: south_right
Index 17:    flag: west_straight
Index 18:    flag: west_left
Index 19:    flag: west_right
```

## Training

```bash
# From the project root (traffic_signal/)

# 3-way adaptive model  (~30–60 min on CPU)
python src/stage2/restrictions/adaptive/train_adaptive_3way.py

# 4-way adaptive model  (~30–60 min on CPU)
python src/stage2/restrictions/adaptive/train_adaptive_4way.py

# Faster test run (fewer timesteps):
python src/stage2/restrictions/adaptive/train_adaptive_3way.py --timesteps 10000

# With SUMO GUI (very slow, for debugging only):
python src/stage2/restrictions/adaptive/train_adaptive_3way.py --gui
```

Trained models are saved to:
```
data/models/adaptive/dqn_3way_adaptive.zip
data/models/adaptive/dqn_4way_adaptive.zip
```

## Validation

Run automatically after training, or separately:

```bash
python src/stage2/restrictions/adaptive/train_adaptive_3way.py --validate-only
python src/stage2/restrictions/adaptive/train_adaptive_4way.py --validate-only --n-tests 20
```

Each test runs the AI model and a fixed-time baseline on the same random
restriction combination for 600 steps (10 simulated minutes) and prints
the improvement in average waiting time.

## Model selection logic in app.py

```
User selects restrictions in UI
        │
        ├── ALL turns allowed  →  data/models/dqn_{type}_normal.zip  (generic)
        │
        └── ANY turn blocked
                │
                ├── adaptive model exists?  →  data/models/adaptive/dqn_{type}_adaptive.zip
                │
                ├── scenario-specific model?  →  data/models/restrictions/{type}/dqn_...zip
                │
                └── fallback  →  data/models/dqn_{type}_normal.zip  (generic)
```

## Training parameters

| Parameter | Value |
|---|---|
| Algorithm | DQN (stable-baselines3) |
| Policy | MlpPolicy |
| Learning rate | 0.0001 |
| Buffer size | 100,000 |
| Batch size | 64 |
| Gamma | 0.99 |
| Exploration | ε 1.0 → 0.05 over 10 % of steps |
| Episode length | 3,600 steps (1 simulated hour) |
| Restriction draw | New random set each episode |
| Open probability | 70 % per flag |
