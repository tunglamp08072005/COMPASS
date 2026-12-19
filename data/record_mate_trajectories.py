"""Record MATE environment trajectories using the public structured NPY schema.

This script provides the standalone environment-recording pipeline without any
COMPASS algorithm or model logic. Use it directly with a built-in policy
(``random`` or ``greedy``) to generate compatible datasets, or import
``extract_visible_mask`` and ``record_transition`` into your own training loop.
"""

import argparse
import os
import sys

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MATE_MAIN_PATH = os.path.join(REPO_ROOT, "MATE-main")
if MATE_MAIN_PATH not in sys.path:
    sys.path.insert(0, MATE_MAIN_PATH)

import mate  # noqa: E402
from mate.agents import GreedyCameraAgent, GreedyTargetAgent, RandomCameraAgent  # noqa: E402
from mate.constants import TARGET_STATE_DIM_PUBLIC, camera_observation_slices_of  # noqa: E402
from mate.wrappers import MultiCamera  # noqa: E402

try:
    from .trajectory_recorder import TrajectoryRecorder, merge_trajectory_shards  # noqa: E402
except ImportError:
    from trajectory_recorder import TrajectoryRecorder, merge_trajectory_shards  # noqa: E402


def extract_visible_mask(obs, n_cameras, n_targets, n_obstacles, obs_slices=None):
    """Extract the (n_cameras, n_targets) boolean tracking mask from MATE camera obs."""
    camera_obs = np.asarray(obs, dtype=np.float32)
    if camera_obs.ndim != 2 or camera_obs.shape[0] != n_cameras:
        raise ValueError(
            f"Expected camera observation shape ({n_cameras}, obs_dim), got {camera_obs.shape}."
        )
    if obs_slices is None:
        obs_slices = camera_observation_slices_of(n_cameras, n_targets, n_obstacles)
    target_state = camera_obs[:, obs_slices["opponent_states_with_mask"]].reshape(
        n_cameras, n_targets, TARGET_STATE_DIM_PUBLIC + 1
    )
    return target_state[:, :, TARGET_STATE_DIM_PUBLIC] > 0.5


def record_transition(
    recorder,
    env,
    episode_id,
    step,
    is_evaluation,
    camera_action,
    obs,
    episode_done,
    obs_slices=None,
):
    """Capture the post-step MATE environment state and append one NPY row."""
    base_env = env.unwrapped
    n_cameras = base_env.num_cameras
    n_targets = base_env.num_targets
    n_obstacles = base_env.num_obstacles

    visible_mask = extract_visible_mask(
        obs, n_cameras, n_targets, n_obstacles, obs_slices=obs_slices
    )
    coverage_rate = float(visible_mask.any(axis=0).mean()) if n_targets > 0 else 0.0
    camera_state = np.stack([camera.state() for camera in base_env.cameras])
    target_xy = np.stack([target.location for target in base_env.targets])
    if base_env.obstacles:
        obstacle_state = np.stack([obstacle.state() for obstacle in base_env.obstacles])
    else:
        obstacle_state = np.zeros((0, 3), dtype=np.float64)

    recorder.append(
        episode_id=episode_id,
        step=step,
        is_evaluation=bool(is_evaluation),
        camera_action=np.asarray(camera_action, dtype=np.float32),
        camera_state=camera_state,
        target_xy=target_xy,
        obstacle_state=obstacle_state,
        visible_mask=visible_mask,
        coverage_rate=coverage_rate,
        episode_done=bool(episode_done),
    )
    return coverage_rate


def _build_camera_agents(policy, n_cameras, seed):
    if policy == "greedy":
        return [GreedyCameraAgent(seed=seed + i) for i in range(n_cameras)]
    if policy == "random":
        return [RandomCameraAgent(seed=seed + i) for i in range(n_cameras)]
    raise ValueError(f"Unsupported policy: {policy}")


def _unpack_reset(result):
    if isinstance(result, tuple) and len(result) == 2:
        return result[0], result[1]
    return result, None


def _unpack_step(result):
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
        return obs, reward, bool(terminated or truncated), info
    obs, reward, terminated, info = result
    return obs, reward, bool(terminated), info


def record_rollouts(
    config_path,
    output_path,
    episodes=1,
    episode_limit=None,
    policy="greedy",
    worker_id=0,
    is_evaluation=True,
    seed=0,
):
    """Run MATE episodes with a built-in camera policy and write one NPY file."""
    output_path = os.path.abspath(output_path)
    if os.path.exists(output_path):
        raise FileExistsError(
            f"Trajectory output already exists: {output_path}. "
            "Choose a new --output path or remove the existing file."
        )

    base_env = mate.make_environment(config=os.path.abspath(config_path))
    env = MultiCamera(base_env, target_agent=GreedyTargetAgent(seed=seed))
    unwrapped = env.unwrapped
    n_cameras = unwrapped.num_cameras
    n_targets = unwrapped.num_targets
    n_obstacles = unwrapped.num_obstacles
    obs_slices = camera_observation_slices_of(n_cameras, n_targets, n_obstacles)

    recorder = TrajectoryRecorder(
        output_path=output_path,
        worker_id=worker_id,
        n_cameras=n_cameras,
        n_targets=n_targets,
        n_obstacles=n_obstacles,
    )
    agents = _build_camera_agents(policy, n_cameras, seed)
    action_low = unwrapped.camera_action_space.low
    action_high = unwrapped.camera_action_space.high

    try:
        for episode_id in range(episodes):
            try:
                obs, info = _unpack_reset(env.reset(seed=seed + episode_id))
            except TypeError:
                obs, info = _unpack_reset(env.reset())
            for cam_idx, agent in enumerate(agents):
                agent.reset(obs[cam_idx])

            step = 0
            done = False
            while not done:
                actions = []
                for cam_idx, agent in enumerate(agents):
                    cam_info = info[cam_idx] if isinstance(info, (list, tuple)) else info
                    act = np.asarray(agent.act(obs[cam_idx], cam_info), dtype=np.float32)
                    actions.append(np.clip(act, action_low, action_high))
                camera_action = np.stack(actions, axis=0)

                obs, _, env_done, info = _unpack_step(env.step(camera_action))
                step += 1
                done = env_done or (episode_limit is not None and step >= episode_limit)

                record_transition(
                    recorder=recorder,
                    env=env,
                    episode_id=episode_id,
                    step=step,
                    is_evaluation=is_evaluation,
                    camera_action=camera_action,
                    obs=obs,
                    episode_done=done,
                    obs_slices=obs_slices,
                )
    finally:
        shard_path = recorder.close()
        env.close()

    total_rows = merge_trajectory_shards(output_path, [shard_path])
    return total_rows


def parse_args():
    parser = argparse.ArgumentParser(
        description="Record MATE environment transitions into the structured NPY schema."
    )
    parser.add_argument(
        "--config",
        default=os.path.join("MATE-main", "mate", "assets", "MATE-4v8-9.yaml"),
        help="Path to the MATE YAML scenario config.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output .npy path.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="Number of episodes to record.",
    )
    parser.add_argument(
        "--episode-limit",
        type=int,
        default=None,
        help="Optional per-episode step cap (e.g., 200 for 4v8-9, 900 for 8v8-9/16v20-9).",
    )
    parser.add_argument(
        "--policy",
        choices=("greedy", "random"),
        default="greedy",
        help="Built-in MATE camera policy used for standalone recording.",
    )
    parser.add_argument(
        "--worker-id",
        type=int,
        default=0,
        help="Worker index stored in the worker_id field.",
    )
    parser.add_argument(
        "--is-evaluation",
        action="store_true",
        help="Mark recorded rows with is_evaluation=True.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for the environment and target/camera agents.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    total_rows = record_rollouts(
        config_path=args.config,
        output_path=args.output,
        episodes=args.episodes,
        episode_limit=args.episode_limit,
        policy=args.policy,
        worker_id=args.worker_id,
        is_evaluation=args.is_evaluation,
        seed=args.seed,
    )
    print(f"Saved {total_rows:,} MATE trajectory rows to {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
