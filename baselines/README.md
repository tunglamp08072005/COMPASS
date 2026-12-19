# Baseline implementations

This directory keeps the comparison algorithms separate from the COMPASS implementation. The public repository contains baseline code and COMPASS trajectory data; COMPASS model logic and checkpoints are excluded.

| Baseline | Included source | Use for MATE 4v8-9 |
| --- | --- | --- |
| GoMARL | Original GoMARL source supplied in `GoMARL-MATE.zip`, under [`GoMARL-original/`](GoMARL-original/README.md). | Its `group_mate_4v8_9_5m` preset uses MATE 4v8-9. |
| MAPPO | MATE camera-team RLlib example from the supplied `MATE-main.zip`. | `mate_rllib/examples/mappo/camera` |
| DDPG family | MATE `maddpg` camera example from `MATE-main.zip`. Its trainer selects RLlib `TD3`; describe it as MADDPG/TD3 rather than vanilla DDPG. | `mate_rllib/examples/maddpg/camera` |
| QMIX | MATE camera-team RLlib example and original PyMARL source from `pymarl.zip`. Stock PyMARL is configured for SMAC and has no MATE adapter. | `mate_rllib/examples/qmix/camera` |
| HiT-MAC | User-supplied `hit_mac_b.zip` package. | `hit_mac_b/`; its included guide describes a MATE 4v8-9 coordinator run. |

## MATE RLlib examples

These examples use the classic Gym and Ray RLlib APIs from the supplied MATE source, not the newer Gymnasium API in the top-level `MATE-main/`. Their matching MATE source is vendored at `mate_rllib/vendor/mate_upstream/`, with its MIT license. The Conda environment follows the upstream full-CPU recipe (Python below 3.10 and Ray RLlib 1.12.x).

Create and activate the environment from the repository root:

```shell
conda env create -f baselines/mate_rllib/environment.yml
conda activate mate
python -m pip install -e baselines/mate_rllib/vendor/mate_upstream
```

Then run from `baselines/mate_rllib/`:

```shell
python -m examples.mappo.camera.train --timesteps-total 2e6 --seed 0
python -m examples.maddpg.camera.train --timesteps-total 2e6 --seed 0
python -m examples.qmix.camera.train --timesteps-total 2e6 --seed 0
```

The included MATE configs use the 4-camera, 8-target, 9-obstacle scenario, a greedy target opponent, coverage reward, and a 5-frame skip. The vendored 4v8-9 episode limit and MADDPG entity shuffle setting are aligned with the COMPASS experiment; see [`mate_rllib/PATCHES.md`](mate_rllib/PATCHES.md). RLlib's `timesteps_total` is the trainer's own counter; account for wrapper/frame-skip semantics when matching a budget reported by another runner.

## HiT-MAC

The supplied package pins Gym 0.23.1 and is intended for Python 3.9. Install its dependencies and the vendored MATE package in an isolated environment. From the repository root in PowerShell:

```powershell
python -m pip install -r baselines/hit_mac_b/requirements.txt
python -m pip install -e baselines/mate_rllib/vendor/mate_upstream --no-deps
$env:PYTHONPATH = (Join-Path (Get-Location) 'baselines')
python -m hit_mac_b --env-config MATE-4v8-9.yaml --seed 0 --total-env-steps 2000000 --wandb-mode disabled --run-name hitmac-4v8-9-seed0
```

The supplied archive has no `LICENSE` file. Its README is retained as `hit_mac_b/SOURCE_README.md`; `hit_mac_b/README.md` records the package path and setup used here. No license is asserted for that source.

## Original PyMARL QMIX

`pymarl_qmix/` contains the supplied PyMARL source and its Apache-2.0 license. Its upstream runner targets SMAC, for example:

```shell
cd baselines/pymarl_qmix
python src/main.py --config=qmix --env-config=sc2 with env_args.map_name=2s3z
```

That command is not the MATE 4v8-9 comparison. Use the MATE QMIX example above for that environment.

## Source provenance and licenses

- Original GoMARL source: supplied by the user as `GoMARL-MATE.zip`; the included Apache-2.0 license is retained.
- MATE environment and RLlib examples: source snapshot `3e631c0c3b043990fc53ae5fc3a37b0f65f230c5`, MIT license retained with the RLlib vendored source.
- PyMARL: source snapshot `c971afdceb34635d31b778021b0ef90d7af51e86`, Apache License 2.0.
- HiT-MAC: supplied by the user in `hit_mac_b.zip`; no upstream repository or license was included in the archive.
- The top-level `MATE-main/` source was supplied separately and had no license file in the archive.

These source archives contain implementations and run instructions, not training logs, checkpoints, or measured baseline results. Retain each project's notices when redistributing its files.
