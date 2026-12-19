"""Streaming recorder and merger for MATE environment trajectories."""

import os
import shutil

import numpy as np


def trajectory_dtype(n_cameras, n_targets, n_obstacles):
    """Return the non-object structured dtype used by the saved NPY dataset."""
    return np.dtype(
        [
            ("worker_id", "<i2"),
            ("episode_id", "<i4"),
            ("step", "<i4"),
            ("is_evaluation", "|b1"),
            ("camera_action", "<f4", (n_cameras, 2)),
            ("camera_state", "<f4", (n_cameras, 6)),
            ("target_xy", "<f4", (n_targets, 2)),
            ("obstacle_state", "<f4", (n_obstacles, 3)),
            ("visible_mask", "|b1", (n_cameras, n_targets)),
            ("coverage_rate", "<f4"),
            ("episode_done", "|b1"),
        ]
    )


class TrajectoryRecorder:
    """Write rows to a temporary raw shard without keeping a run in RAM."""

    def __init__(self, output_path, worker_id, n_cameras, n_targets, n_obstacles):
        self.output_path = os.path.abspath(output_path)
        self.worker_id = int(worker_id)
        self.dtype = trajectory_dtype(n_cameras, n_targets, n_obstacles)
        self.shard_path = f"{self.output_path}.worker-{self.worker_id}.npy"
        self.raw_path = f"{self.shard_path}.raw"
        self.count = 0

        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        if os.path.exists(self.shard_path) or os.path.exists(self.raw_path):
            raise FileExistsError(
                f"Trajectory shard already exists: {self.shard_path}. "
                "Choose a new trajectory_path or move the previous run's files."
            )
        self._stream = open(self.raw_path, "wb")

    def append(
        self,
        episode_id,
        step,
        is_evaluation,
        camera_action,
        camera_state,
        target_xy,
        obstacle_state,
        visible_mask,
        coverage_rate,
        episode_done,
    ):
        row = np.zeros((), dtype=self.dtype)
        row["worker_id"] = self.worker_id
        row["episode_id"] = episode_id
        row["step"] = step
        row["is_evaluation"] = is_evaluation
        row["camera_action"] = camera_action
        row["camera_state"] = camera_state
        row["target_xy"] = target_xy
        row["obstacle_state"] = obstacle_state
        row["visible_mask"] = visible_mask
        row["coverage_rate"] = coverage_rate
        row["episode_done"] = episode_done
        self._stream.write(row.tobytes())
        self.count += 1

    def close(self):
        if self._stream.closed:
            return self.shard_path

        self._stream.flush()
        self._stream.close()
        header = {
            "descr": np.lib.format.dtype_to_descr(self.dtype),
            "fortran_order": False,
            "shape": (self.count,),
        }
        with open(self.shard_path, "wb") as output_stream:
            np.lib.format.write_array_header_1_0(output_stream, header)
            with open(self.raw_path, "rb") as raw_stream:
                shutil.copyfileobj(raw_stream, output_stream, length=1024 * 1024)
        os.remove(self.raw_path)
        return self.shard_path


def merge_trajectory_shards(output_path, shard_paths):
    """Merge per-worker NPY shards into one memory-mapped NPY dataset."""
    output_path = os.path.abspath(output_path)
    shards = [np.load(path, mmap_mode="r", allow_pickle=False) for path in shard_paths]
    try:
        if not shards:
            raise ValueError("No trajectory shards were provided.")
        dtype = shards[0].dtype
        if any(shard.dtype != dtype for shard in shards[1:]):
            raise ValueError("Trajectory shard schemas do not match.")

        total_rows = sum(len(shard) for shard in shards)
        merged = np.lib.format.open_memmap(
            output_path, mode="w+", dtype=dtype, shape=(total_rows,)
        )
        offset = 0
        for shard in shards:
            stop = offset + len(shard)
            merged[offset:stop] = shard
            offset = stop
        merged.flush()
        del merged
    finally:
        for shard in shards:
            mmap = getattr(shard, "_mmap", None)
            if mmap is not None:
                mmap.close()

    for path in shard_paths:
        os.remove(path)
    return total_rows
