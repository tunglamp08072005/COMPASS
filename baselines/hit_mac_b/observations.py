"""Target-centric coordinator observation for HiT-MAC on MATE.

The original HiT-MAC coordinator consumes a relational tensor ``[N_cam, N_tgt, 4]``
built in DSN's ``preprocess_pose`` *from ground-truth target positions* (full
observability). For a fair comparison against MATE's partially-observable camera
algorithms, this builder reconstructs an analogous (but richer) tensor **only
from each camera's own observation**, honoring MATE's visibility masks. It never
reads the unwrapped environment state.

Per (camera ``c``, target ``t``) feature row (``feature_dim`` columns):

    [0] camera index   (positional encoding, in [0, 1])
    [1] target index   (positional encoding, in [0, 1])
    [2] rel. dx        (target - camera) / TERRAIN_SIZE
    [3] rel. dy        (target - camera) / TERRAIN_SIZE
    [4] distance       / camera.max_sight_range          (>= 0)
    [5] bearing        normalize(atan2(dy,dx) - orient)/180  (in [-1, 1])
    [6] is_loaded      target carrying cargo (optional)
    [7] visible        1 if camera currently senses target (optional)
    [8..11] obstacle   nearest-obstacle + occlusion features (optional)

Rows for targets the camera cannot see have their geometric features zeroed and
``visible = 0`` so the network can mask them out (mirrors HiT-MAC's zero-fill).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

import mate
from mate.agents import utils as agent_utils


__all__ = ['ObservationFeatureConfig', 'CoordinatorObservationBuilder']


@dataclass
class ObservationFeatureConfig:
    """Toggles for the optional, MATE-specific feature blocks."""

    include_target_loaded: bool = True
    include_visibility: bool = True
    include_obstacle_features: bool = True


class CoordinatorObservationBuilder:
    """Build a ``[N_cam, N_tgt, feature_dim]`` tensor from the camera joint obs."""

    BASE_FEATURE_DIM = 6
    TARGET_LOADED_DIM = 1
    VISIBILITY_DIM = 1
    OBSTACLE_FEATURE_DIM = 4

    def __init__(
        self,
        num_cameras: int,
        num_targets: int,
        num_obstacles: int,
        feature_config: Optional[ObservationFeatureConfig] = None,
    ) -> None:
        self.num_cameras = int(num_cameras)
        self.num_targets = int(num_targets)
        self.num_obstacles = int(num_obstacles)
        self.feature_config = feature_config or ObservationFeatureConfig()
        self.slices = mate.camera_observation_slices_of(
            self.num_cameras, self.num_targets, self.num_obstacles
        )
        self.terrain_scale = float(mate.TERRAIN_SIZE)

    @property
    def feature_dim(self) -> int:
        dim = self.BASE_FEATURE_DIM
        if self.feature_config.include_target_loaded:
            dim += self.TARGET_LOADED_DIM
        if self.feature_config.include_visibility:
            dim += self.VISIBILITY_DIM
        if self.feature_config.include_obstacle_features:
            dim += self.OBSTACLE_FEATURE_DIM
        return dim

    def observation_space(self) -> Tuple[np.ndarray, np.ndarray]:
        """Conservative per-feature bounds (mostly [-1, 1], distances >= 0)."""

        shape = (self.num_cameras, self.num_targets, self.feature_dim)
        low = -np.ones(shape, dtype=np.float32)
        high = np.ones(shape, dtype=np.float32)
        # camera/target positional indices in [0, 1]
        low[..., 0] = 0.0
        low[..., 1] = 0.0
        # distance feature is non-negative (can exceed 1 when out of sight range)
        low[..., 4] = 0.0
        high[..., 4] = 4.0
        cursor = self.BASE_FEATURE_DIM
        if self.feature_config.include_target_loaded:
            low[..., cursor] = 0.0
            high[..., cursor] = 1.0
            cursor += 1
        if self.feature_config.include_visibility:
            low[..., cursor] = 0.0
            high[..., cursor] = 1.0
            cursor += 1
        if self.feature_config.include_obstacle_features:
            # [nearest dist, nearest bearing, nearest dist / range, occlusion clearance]
            low[..., cursor + 0] = 0.0
            low[..., cursor + 2] = 0.0
            high[..., cursor + 0] = 1.0
            high[..., cursor + 2] = 1.0
        return low, high

    def build(self, joint_observation: np.ndarray) -> np.ndarray:
        """Map the camera joint observation ``[N_cam, obs_dim]`` to the tensor."""

        joint_observation = np.asarray(joint_observation, dtype=np.float64)
        rows = [self._build_camera_rows(c, obs) for c, obs in enumerate(joint_observation)]
        return np.stack(rows).astype(np.float32)

    def _extract(self, observation: np.ndarray):
        camera_state = agent_utils.CameraStatePrivate(
            observation[self.slices['self_state']], index=0
        )
        opponents = observation[self.slices['opponent_states_with_mask']].reshape(
            self.num_targets, agent_utils.TargetStatePublic.DIM + 1
        )
        target_states = tuple(
            agent_utils.TargetStatePublic(state=row[:-1], index=t)
            for t, row in enumerate(opponents)
        )
        target_mask = opponents[:, -1].astype(np.bool8)

        if self.num_obstacles > 0:
            obstacles = observation[self.slices['obstacle_states_with_mask']].reshape(
                self.num_obstacles, agent_utils.ObstacleState.DIM + 1
            )
            obstacle_states = tuple(
                agent_utils.ObstacleState(state=row[:-1], index=o)
                for o, row in enumerate(obstacles)
            )
            obstacle_mask = obstacles[:, -1].astype(np.bool8)
        else:
            obstacle_states, obstacle_mask = (), np.zeros((0,), dtype=np.bool8)

        return camera_state, target_states, target_mask, obstacle_states, obstacle_mask

    def _build_camera_rows(self, camera_index: int, observation: np.ndarray) -> np.ndarray:
        camera_state, target_states, target_mask, obstacle_states, obstacle_mask = self._extract(
            observation
        )

        camera_denom = max(1, self.num_cameras - 1)
        target_denom = max(1, self.num_targets - 1)
        max_range = max(float(camera_state.max_sight_range), 1.0)

        rows = np.zeros((self.num_targets, self.feature_dim), dtype=np.float32)
        for t, target_state in enumerate(target_states):
            visible = bool(target_mask[t])
            rows[t, 0] = camera_index / camera_denom if self.num_cameras > 1 else 0.0
            rows[t, 1] = t / target_denom if self.num_targets > 1 else 0.0

            if visible:
                offset = np.asarray(target_state.location, dtype=np.float64) - np.asarray(
                    camera_state.location, dtype=np.float64
                )
                distance = float(np.linalg.norm(offset))
                bearing = mate.normalize_angle(
                    mate.arctan2_deg(offset[-1], offset[0]) - camera_state.orientation
                )
                rows[t, 2] = offset[0] / self.terrain_scale
                rows[t, 3] = offset[1] / self.terrain_scale
                rows[t, 4] = np.clip(distance / max_range, 0.0, 4.0)
                rows[t, 5] = bearing / 180.0

            cursor = self.BASE_FEATURE_DIM
            if self.feature_config.include_target_loaded:
                rows[t, cursor] = float(bool(target_state.is_loaded)) if visible else 0.0
                cursor += 1
            if self.feature_config.include_visibility:
                rows[t, cursor] = float(visible)
                cursor += 1
            if self.feature_config.include_obstacle_features:
                if visible:
                    rows[t, cursor : cursor + self.OBSTACLE_FEATURE_DIM] = self._obstacle_features(
                        camera_state, target_state, obstacle_states, obstacle_mask, max_range
                    )

        return rows

    def _obstacle_features(
        self, camera_state, target_state, obstacle_states, obstacle_mask, max_range: float
    ) -> np.ndarray:
        if self.num_obstacles == 0 or not np.any(obstacle_mask):
            return np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float32)

        camera_loc = np.asarray(camera_state.location, dtype=np.float64)
        target_offset = np.asarray(target_state.location, dtype=np.float64) - camera_loc
        target_distance = max(float(np.linalg.norm(target_offset)), 1e-8)
        ray_dir = target_offset / target_distance

        nearest_distance = np.inf
        nearest_bearing = 0.0
        min_clearance = np.inf
        for obstacle_state, is_visible in zip(obstacle_states, obstacle_mask):
            if not is_visible:
                continue
            obstacle_offset = np.asarray(obstacle_state.location, dtype=np.float64) - camera_loc
            obstacle_distance = float(np.linalg.norm(obstacle_offset))
            if obstacle_distance < nearest_distance:
                nearest_distance = obstacle_distance
                nearest_bearing = mate.normalize_angle(
                    mate.arctan2_deg(obstacle_offset[-1], obstacle_offset[0])
                    - camera_state.orientation
                )
            # occlusion: radial distance of obstacle centre to the camera->target ray
            projection = float(np.dot(obstacle_offset, ray_dir))
            if 0.0 <= projection <= target_distance:
                closest_point = projection * ray_dir
                radial = float(np.linalg.norm(obstacle_offset - closest_point))
                min_clearance = min(min_clearance, radial - float(obstacle_state.radius))

        if not np.isfinite(nearest_distance):
            nearest_distance = self.terrain_scale
        if not np.isfinite(min_clearance):
            min_clearance = self.terrain_scale

        return np.array(
            [
                np.clip(nearest_distance / self.terrain_scale, 0.0, 1.0),
                nearest_bearing / 180.0,
                np.clip(nearest_distance / max_range, 0.0, 1.0),
                np.clip(min_clearance / self.terrain_scale, -1.0, 1.0),
            ],
            dtype=np.float32,
        )
