# COMPASS 4v8-9 trajectory dataset and recording code

This directory contains:

- `COMPASS_4v8-9_2M_steps.npy`: the MATE 4v8-9 environment trajectory dataset recorded during the completed 2M-step COMPASS run (stored via Git LFS).
- [`trajectory_recorder.py`](trajectory_recorder.py): the exact streaming structured-NumPy shard writer and merger (`trajectory_dtype`, `TrajectoryRecorder`, `merge_trajectory_shards`) used during training.
- [`record_mate_trajectories.py`](record_mate_trajectories.py): a standalone script and helper functions (`extract_visible_mask`, `record_transition`) that run MATE without COMPASS model logic and write `.npy` files matching the exact schema below.

This repository publishes the environment data and recording pipeline only; it does not include COMPASS model logic, coach features, reward shaping, or weights.

## Published dataset

`COMPASS_4v8-9_2M_steps.npy` records the MATE 4v8-9 environment after each action transition. Each row stores the camera state and action, target coordinates, obstacle centers and radii, visibility mask, coverage rate, episode/worker identifiers, and evaluation flag.

The structured NumPy array contains 2,161,152 transitions: 2,000,352 training transitions and 160,800 periodic evaluation transitions. The file is 752,081,344 bytes. Git stores it through Git LFS.

## Generate compatible trajectory data

Run from the repository root using the environment with `MATE-main/` dependencies installed (see [`../MATE-main/README.md`](../MATE-main/README.md)). You can use either the built-in `greedy` or `random` camera policy:

```shell
# 4v8-9 (example sample: 2 episodes, 200 steps each)
python data/record_mate_trajectories.py \
  --config MATE-main/mate/assets/MATE-4v8-9.yaml \
  --output data/sample_4v8-9_greedy.npy \
  --episodes 2 --episode-limit 200 --policy greedy --is-evaluation

# 8v8-9 (example sample: 1 episode, 900 steps)
python data/record_mate_trajectories.py \
  --config MATE-main/mate/assets/MATE-8v8-9.yaml \
  --output data/sample_8v8-9_greedy.npy \
  --episodes 1 --episode-limit 900 --policy greedy --is-evaluation

# 16v20-9 (example sample: 1 episode, 900 steps)
python data/record_mate_trajectories.py \
  --config MATE-main/mate/assets/MATE-16v20-9.yaml \
  --output data/sample_16v20-9_greedy.npy \
  --episodes 1 --episode-limit 900 --policy greedy --is-evaluation
```

To record during your own training loop (single- or multi-worker), create one `TrajectoryRecorder` per worker, call `record_transition(...)` after every `env.step(...)`, close each worker's recorder, and merge shards at shutdown:

```python
from data.trajectory_recorder import TrajectoryRecorder, merge_trajectory_shards
from data.record_mate_trajectories import record_transition

# Per worker initialization:
recorder = TrajectoryRecorder(output_path, worker_id, n_cameras, n_targets, n_obstacles)

# After each env.step(camera_action):
record_transition(
    recorder=recorder,
    env=env,
    episode_id=episode_id,
    step=step,
    is_evaluation=is_evaluation,
    camera_action=camera_action,
    obs=obs,
    episode_done=done,
)

# At normal shutdown:
shard_path = recorder.close()
merge_trajectory_shards(output_path, shard_paths)
```

For multi-worker runs, collect the shard path returned by each worker's `close()` and pass all of them to `merge_trajectory_shards(output_path, shard_paths)`. Both `trajectory_recorder.py` and `record_mate_trajectories.py` read `(n_cameras, n_targets, n_obstacles)` dynamically, so they support `4v8-9`, `8v8-9`, and `16v20-9` with the same schema.

## Fields

| Field | Shape per row | Meaning |
| --- | --- | --- |
| `worker_id` | scalar | Parallel environment worker index. |
| `episode_id` | scalar | Episode counter local to the worker. |
| `step` | scalar | One-based transition index in the episode. |
| `is_evaluation` | scalar | Whether the row comes from a periodic evaluation episode. |
| `camera_action` | `(4, 2)` | Camera rotation and zoom deltas in degrees. |
| `camera_state` | `(4, 6)` | Per camera: x, y, radius, view-vector x, view-vector y, and viewing angle in degrees. |
| `target_xy` | `(8, 2)` | Current x/y coordinates of the eight targets. |
| `obstacle_state` | `(9, 3)` | x/y center and radius for each circular obstacle. |
| `visible_mask` | `(4, 8)` | Whether each camera tracks each target after the transition, including MATE occlusion. |
| `coverage_rate` | scalar | Fraction of targets tracked by at least one camera at this step. |
| `episode_done` | scalar | Whether the transition ended its episode. |

Coordinates and radii use MATE world units. Floating-point fields use `float32`; masks and flags use booleans. The structured array can be loaded with `allow_pickle=False`. Camera, target, and obstacle order can be shuffled at reset, so entity indices are local to each episode. Use `(worker_id, episode_id)` to group an episode.

## Recompute coverage

```python
import numpy as np

data = np.load(
    "data/COMPASS_4v8-9_2M_steps.npy",
    mmap_mode="r",
    allow_pickle=False,
)

# Union the four camera masks, then average over the eight targets.
coverage_from_mask = data["visible_mask"].any(axis=1).mean(axis=1)
assert np.allclose(coverage_from_mask, data["coverage_rate"], atol=1e-6)

# Use evaluation transitions for an evaluation-only score.
evaluation = data["is_evaluation"]
evaluation_coverage = data["coverage_rate"][evaluation]
```

For an episode-level score, average `coverage_rate` within each `(worker_id, episode_id)` group. State whether evaluation rows or training rows were used and how episode means were aggregated.

**SHA-256:** `6672ba2575908d2d0f737bdcba4adc51ad1ebd731eeb7004a4f8512c4d6ac076`
