# GoMARL baseline

This directory contains the original GoMARL source supplied for baseline comparisons. It is separate from the COMPASS implementation, which is not included in this public repository.

## Setup

The supplied project guide recommends Python 3.11.2. From this directory, create an isolated environment and install the dependencies:

```bash
conda create -n gomarl python=3.11.2 -y
conda activate gomarl
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install PyTorch separately with a build that matches your CUDA setup. For StarCraft II experiments on Linux, install the game and SMAC maps with:

```bash
bash install_sc2.sh
```

## Run an experiment

Run commands from this directory so the relative config paths resolve. For example, to run the group learner on StarCraft II:

```bash
python src/main.py --config=group --env-config=sc2 with env_args.map_name=3m
```

For MATE, this baseline uses the `MATE-main/` environment at the repository root:

```bash
python src/main.py --config=group --env-config=mate
```

The supplied archive also included a 4v8-9 MATE preset:

```bash
python src/main.py --config=group_mate_4v8_9_5m --env-config=mate
```

See the config files under `src/config/` and `run.sh` for more options. Run outputs and checkpoints are ignored by Git.
