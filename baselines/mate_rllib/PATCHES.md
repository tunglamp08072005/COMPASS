# Local adjustments to the supplied MATE snapshot

The vendored environment and examples originate from MATE source snapshot `3e631c0c3b043990fc53ae5fc3a37b0f65f230c5`. These local edits are isolated to benchmark configuration and packaging:

- `vendor/mate_upstream/mate/assets/MATE-4v8-9.yaml`: set `max_episode_steps` from 10,000 to 200 to match `MATE-main/mate/assets/MATE-4v8-9.yaml` used by COMPASS.
- `examples/maddpg/camera/config.py` and `examples/maddpg/target/config.py`: enable `shuffle_entities`, matching the MATE 4v8-9 config used by the other baselines.
- `examples/__init__.py`: use a small package initializer so the selected examples do not import unvendored optional examples.

The remaining baseline implementation files are retained from the supplied MATE archive. See `vendor/mate_upstream/LICENSE` for the upstream MIT license.
