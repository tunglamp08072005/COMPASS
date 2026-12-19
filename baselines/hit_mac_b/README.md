# HiT-MAC coordinator on MATE

This is the HiT-MAC-on-MATE source package supplied in `hit_mac_b.zip`. The source is kept separate from the COMPASS implementation, which is not included in this public repository. The original archive README is preserved in [`SOURCE_README.md`](SOURCE_README.md).

The package expects Python 3.9, Gym 0.23.1, PyTorch, and the classic Gym MATE API. Use the vendored MATE source under [`../mate_rllib/vendor/mate_upstream/`](../mate_rllib/vendor/mate_upstream/), not the newer Gymnasium package in the root `MATE-main/` directory.

From the repository root in PowerShell, after creating a Python 3.9 virtual environment:

```powershell
python -m pip install -r baselines/hit_mac_b/requirements.txt
python -m pip install -e baselines/mate_rllib/vendor/mate_upstream --no-deps
$env:PYTHONPATH = (Join-Path (Get-Location) 'baselines')
python -m hit_mac_b --env-config MATE-4v8-9.yaml --seed 0 --total-env-steps 2000000 --wandb-mode disabled --run-name hitmac-4v8-9-seed0
```

`--total-env-steps` counts the low-level environment steps; `frame_skip=5` controls the number of frames per coordinator action. Add `--output-dir` if you want to choose a checkpoint/log directory explicitly.

## License status

No `LICENSE` file or upstream repository was present in the supplied archive. No license is asserted for these files; confirm the applicable license and attribution with the original authors before reusing or redistributing them further.
