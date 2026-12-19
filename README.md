# COMPASS benchmark resources

This public repository contains the baseline implementations and the recorded 4v8-9 environment trajectory dataset used with COMPASS.

The COMPASS algorithm implementation and model logic are intentionally not included. Training checkpoints and model weights are also excluded.

## Contents

- [`baselines/`](baselines/README.md): original GoMARL, MAPPO, MADDPG/TD3, QMIX, and HiT-MAC baseline sources with setup notes.
- [`MATE-main/`](MATE-main/README.md): the MATE environment source used by the GoMARL baseline.
- [`data/`](data/README.md): the trajectory recording code (`trajectory_recorder.py`, `record_mate_trajectories.py`) and the 4-camera, 8-target, 9-obstacle dataset stored with Git LFS.

## Get the dataset

Install Git LFS, then clone this repository and fetch the large-file object:

```shell
git lfs install
git clone https://github.com/tunglamp08072005/COMPASS.git
cd COMPASS
git lfs pull
```

See [`data/README.md`](data/README.md) for the array schema, checksum, and coverage calculation example. See [`baselines/README.md`](baselines/README.md) for baseline-specific environment setup and commands.

## Baseline and source notes

Baseline code is kept separate from the COMPASS implementation. Source provenance and the licenses included with each supplied project are documented in [`baselines/README.md`](baselines/README.md). Some user-supplied source archives did not include a license file; no license is asserted for those files here.
