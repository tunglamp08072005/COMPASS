# HiT-MAC coordinator for MATE

A from-scratch rewrite of the **HiT-MAC** high-level *coordinator*
([Xu et al., NeurIPS 2020](https://arxiv.org/abs/2010.13110)) on top of the MATE
camera environment, built so it can be **benchmarked fairly** against the other
MATE camera algorithms (`examples/hrl/*/camera`, `examples/ippo/camera`, …).

The original HiT-MAC code (`mate/HiT-MAC`) hard-codes its I/O to the DSN
environment: a `[N_cam, N_tgt, 4]` ground-truth tensor in, a 1-DOF rotation
executor out, a coverage-rate reward. This package keeps the *algorithm*
(attention encoder + per-(camera, target) binary selection + Shapley-value
critic + n-step actor-critic) and swaps only the environment interface.

## Design: coordinator replaces the learner, nothing else changes

The other HRL camera baselines are `HierarchicalCamera` (the task abstraction) +
an RLlib policy (IPPO/QMIX/…) that learns which targets to select. HiT-MAC's
coordinator is *also* a learner over that exact abstraction, so the fairest
comparison keeps everything identical except the policy/critic:

```
mate.make('MATE-4v8-9', reward_type='dense')
  └─ MultiCamera(GreedyTargetAgent(seed=0))          # fixed opponent
       └─ RepeatedRewardIndividualDone
            └─ AuxiliaryCameraRewards({coverage_rate: 1.0}, reduction='mean')
                 └─ MATECoordinatorEnv                # folds in frame_skip=5 +
                      ⇅                                # the vendored geometric executor
                 HitMACCoordinator (attention + per-pair Discrete(2) + ShapleyCritic)
                      ⇅
                 A2C + GAE trainer
```

`MATECoordinatorEnv` reproduces `HierarchicalCamera`'s macro-step in one ray-free
wrapper: each coordinator decision drives `frame_skip` low-level frames through
the vendored geometric executor (`executor.py`, copied verbatim from
`examples/hrl/wrappers.py`).

### What is held identical (for fairness)
| | value |
|---|---|
| Env config | `MATE-4v8-9.yaml`, `reward_type='dense'` |
| Opponent | `GreedyTargetAgent(seed=0)` |
| Reward | `coverage_rate`, shared (mean) |
| Temporal abstraction | `frame_skip=5`, `horizon=500` (→ 100 coordinator steps/episode) |
| Low-level executor | the geometric `track()` from `HierarchicalCamera`, vendored verbatim (2-DOF) |
| Selection action | `MultiDiscrete((2,)*N_T)` per camera |
| Budget | ~10M environment steps |

### Intentional, disclosed differences (HiT-MAC's identity)
- **Centralized execution**: the coordinator attends over all camera-target
  pairs and emits the joint selection matrix; the other baselines use CTDE with a
  shared decentralized policy. This is HiT-MAC's design — report it in the table.
- **Own observation encoding**: `RelativeCoordinates`/`RescaledObservation` are
  omitted; the coordinator builds & normalizes its own target-centric tensor
  (faithful to `preprocess_pose`). Same information content.
- **Shapley critic** instead of a plain value head — the reason to use HiT-MAC
  over the existing HRL baselines.

### Fairness guardrail
The coordinator observation is built **only from each camera's own observation**
with MATE's visibility masks (`observations.py`). It never reads ground-truth
state — unlike the original DSN `preprocess_pose`, which would be cheating under
MATE's partial observability.

## Files
| file | role |
|---|---|
| `observations.py` | camera joint obs → `[N_cam, N_tgt, F]` masked tensor |
| `executor.py` | vendored geometric `track()` low-level executor (ray-free copy) |
| `envs.py` | `MATECoordinatorEnv`: macro-step wrapper (executor + frame_skip) |
| `models.py` | `HitMACCoordinator` (rewrite of `multi-att-shap`) |
| `trainer.py` | A2C + GAE loop + W&B tracing |
| `evaluate.py` | deterministic coverage-rate evaluation |
| `config.py` | `HitMACConfig` + env factory |
| `__main__.py` | CLI |

## Run

Smoke test (seconds, no W&B):
```bash
python -m hit_mac \
    --total-env-steps 5000 --rollout-length 8 \
    --log-interval 1 --eval-interval 5 --eval-episodes 2 \
    --wandb-mode disabled --run-name smoke
```

Full benchmark run with W&B:
```bash
python -m hit_mac \
    --env-config MATE-4v8-9.yaml --seed 0 --total-env-steps 10000000 \
    --wandb-project mate-hit-mac --wandb-group benchmark-4v8-9 \
    --run-name hitmac-seed0 --eval-interval 50 --eval-episodes 5
```

Evaluate a checkpoint:
```bash
python -m hit_mac --eval-only --load hit_mac/runs/hitmac-seed0/best.pt
```

## Notes / future work (kept out of the fair-benchmark core)
- Single-process trainer (original used async A3C workers); scale with more
  workers if wall-clock matters — env-steps budget is what's held fair.
- A learned 2-DOF executor (the paper's separately-trained executor) is *not*
  used; the shared geometric executor keeps the low-level controller identical
  to the other HRL baselines.
