# COMPASS 4v8-9 trajectory dataset

`COMPASS_4v8-9_2M_steps.npy` records the MATE 4v8-9 environment after each action transition from the completed COMPASS run. Each row stores the camera state and action, target coordinates, obstacle centers and radii, visibility mask, coverage rate, episode/worker identifiers, and evaluation flag. This repository publishes the environment data only; it does not include COMPASS model logic or weights.

The structured NumPy array contains 2,161,152 transitions: 2,000,352 training transitions and 160,800 periodic evaluation transitions. The file is 752,081,344 bytes. Git stores it through Git LFS.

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
