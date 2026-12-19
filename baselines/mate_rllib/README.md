# MATE RLlib baseline sources

Selected camera and target examples from the supplied MATE source are kept under `examples/`. The selected implementations are MAPPO, MADDPG/TD3, and QMIX. This subtree contains the classic Gym/RLlib version of MATE required by these examples in `vendor/mate_upstream/`; it is intentionally isolated from the newer Gymnasium-oriented `MATE-main/` at the repository root.

The upstream MATE source snapshot is `3e631c0c3b043990fc53ae5fc3a37b0f65f230c5`. See `vendor/mate_upstream/LICENSE` for its MIT terms. The Conda environment in `environment.yml` is based on MATE's upstream `full-cpu.yaml` recipe and pins the supported Ray RLlib range below 1.13.

From the repository root:

```shell
conda env create -f baselines/mate_rllib/environment.yml
conda activate mate
python -m pip install -e baselines/mate_rllib/vendor/mate_upstream
cd baselines/mate_rllib
python -m examples.mappo.camera.train --timesteps-total 2e6 --seed 0
python -m examples.maddpg.camera.train --timesteps-total 2e6 --seed 0
python -m examples.qmix.camera.train --timesteps-total 2e6 --seed 0
```

The provided camera configs target `MATE-4v8-9.yaml`, use a greedy target opponent and coverage reward, and apply `frame_skip=5`. The vendored 4v8-9 episode limit and MADDPG entity shuffle setting were aligned with COMPASS; see [`PATCHES.md`](PATCHES.md). The MADDPG example's trainer uses RLlib's TD3 algorithm configuration; report that variant accurately rather than calling it vanilla DDPG.
