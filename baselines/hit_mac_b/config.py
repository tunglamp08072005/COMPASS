"""Configuration and environment factory for HiT-MAC on MATE.

The factory builds the *same* wrapper stack the HRL camera baselines use
(``examples/hrl/*/camera/config.py``) -- ``MultiCamera`` ->
``RepeatedRewardIndividualDone`` -> ``AuxiliaryCameraRewards`` -- then hands it to
:class:`MATECoordinatorEnv`, which folds in the (vendored) ``HierarchicalCamera``
frame-skip + geometric executor. This keeps the task (env config, opponent,
reward, frame-skip, executor, horizon) identical across algorithms; only the
learner differs.

Intentional difference vs the HRL baselines: ``RelativeCoordinates`` and
``RescaledObservation`` are *omitted*. The coordinator builds and normalizes its
own target-centric tensor (faithful to HiT-MAC's ``preprocess_pose``); the
information content is identical, only the normalization is internal.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import mate

from hit_mac_b.envs import MATECoordinatorEnv
from hit_mac_b.observations import ObservationFeatureConfig


__all__ = ['HitMACConfig', 'make_env', 'make_base_env', 'make_output_dir']


@dataclass
class HitMACConfig:
    # --- environment (kept identical to the HRL camera benchmark) -------------
    env_id: str = 'MultiAgentTracking-v0'
    env_config: str = 'MATE-4v8-9.yaml'
    reward_type: str = 'dense'
    opponent: str = 'greedy'
    frame_skip: int = 5
    horizon: int = 500
    coverage_coefficient: float = 1.0  # AuxiliaryCameraRewards coefficient on coverage_rate
    seed: int = 0

    # --- coordinator network --------------------------------------------------
    hidden_dim: int = 128
    observation_include_target_loaded: bool = True
    observation_include_visibility: bool = True
    observation_include_obstacle_features: bool = True

    # --- A2C / GAE training ---------------------------------------------------
    total_env_steps: int = 10_000_000
    num_envs: int = 1                 # MUST stay 1 for HiT-MAC: the Shapley critic makes
                                      # grad_norm ~1e3 so the clip always binds (normalized-
                                      # gradient regime) -> learning progress tracks the NUMBER
                                      # OF UPDATES, not env-steps. Parallel envs cut updates per
                                      # env-step (640 vs 100) -> measured ~6.4x slower learning
                                      # vs env-steps -> REGRESSES. Keep 1 to match the proven
                                      # update density. (>1 only helps normal-gradient learners.)
    rollout_length: int = 20          # coordinator steps per update (original value)
    gamma: float = 0.99
    gae_lambda: float = 0.95          # <1 trades a little bias for much lower variance
    learning_rate: float = 5e-4
    anneal_lr: bool = True            # linearly decay LR to 0 over training (tames the late drop)
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 50.0       # The Shapley critic's value is a SUM over 32 (cam,tgt) pairs,
                                      # so |grad| ~ 1e3, dominated by the critic. This clip always
                                      # binds -> the update is effectively normalized-gradient with
                                      # step ~ max_grad_norm*lr. Keep it at the original 50 to
                                      # preserve the proven policy step scale; do NOT shrink it
                                      # (that would scale the whole vector down and starve the
                                      # policy). The late-drop is handled by anneal_lr instead.
    normalize_advantage: bool = True
    device: str = 'cpu'

    # --- Option B (Adam-correct): separate, higher LEARNING RATE for the policy ----------
    # We first tried separate gradient *clipping*, but MEASURED it to be a no-op: Adam is
    # ~per-parameter scale-invariant (step ~ lr*m/sqrt(v)), so scaling the actor's gradient
    # up/down leaves its Adam step unchanged -- the actor-head update was identical (0.00803)
    # with and without separate clipping. The Adam-meaningful lever is the LEARNING RATE.
    # So the actor params get their own param-group at `actor_lr` (>= base lr); the critic
    # (and, unless scope='trunk', the shared encoder/attention) stay at `learning_rate`.
    actor_lr: Optional[float] = 2.5e-3   # policy LR (default 5x base 5e-4). None -> = learning_rate
    actor_lr_scope: str = 'head'         # 'head' = only the policy output layer (safe);
                                         # 'trunk' = policy head + shared encoder/attention too.

    # --- logging / checkpointing / evaluation ---------------------------------
    log_interval: int = 10            # in updates
    save_interval: int = 50           # in updates
    eval_interval: int = 50           # in updates
    eval_episodes: int = 5
    output_dir: str = 'hit_mac_b/runs'
    run_name: Optional[str] = None

    # --- Weights & Biases -----------------------------------------------------
    wandb_project: Optional[str] = None
    wandb_group: Optional[str] = None
    wandb_name: Optional[str] = None
    wandb_mode: str = 'online'        # online | offline | disabled
    wandb_tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def observation_feature_config(self) -> ObservationFeatureConfig:
        return ObservationFeatureConfig(
            include_target_loaded=self.observation_include_target_loaded,
            include_visibility=self.observation_include_visibility,
            include_obstacle_features=self.observation_include_obstacle_features,
        )


def make_target_agent(name: str):
    name = str(name).lower()
    if name == 'greedy':
        return mate.GreedyTargetAgent(seed=0)
    if name == 'heuristic':
        return mate.HeuristicTargetAgent(seed=0)
    if name == 'random':
        return mate.RandomTargetAgent(seed=0)
    raise ValueError(f'Unknown opponent {name!r} (expected greedy|heuristic|random).')


def make_base_env(config: HitMACConfig):
    """Build the camera-team stack up to AuxiliaryCameraRewards."""

    env = mate.make(config.env_id, config=config.env_config, reward_type=config.reward_type)
    env = mate.MultiCamera(env, target_agent=make_target_agent(config.opponent))
    env = mate.RepeatedRewardIndividualDone(env)
    env = mate.AuxiliaryCameraRewards(
        env,
        coefficients={'coverage_rate': float(config.coverage_coefficient)},
        reduction='mean',
    )
    env.seed(config.seed)
    return env


def make_env(config: HitMACConfig) -> MATECoordinatorEnv:
    env = make_base_env(config)
    return MATECoordinatorEnv(
        env,
        frame_skip=config.frame_skip,
        horizon=config.horizon,
        observation_feature_config=config.observation_feature_config(),
    )


def make_output_dir(config: HitMACConfig) -> Path:
    name = config.run_name or 'hitmac'
    path = (Path(config.output_dir).expanduser() / name).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path
